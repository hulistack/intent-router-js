/** Configuration-driven hybrid SQLite RAG intent router. */

import { extractToolName } from "./adapters.js";
import {
  RetrievalMode,
  type RouterConfig,
  loadConfig,
  loadConfigDict,
} from "./config.js";
import { EMBEDDING_REVISION, type Embedder, createEmbedder } from "./embedders/index.js";
import { ConfigError, EmbedderError, RouterNotReadyError } from "./errors.js";
import { type MatchedAnchor, RoutingResult, type ToolScore } from "./models.js";
import { type IndexedAnchor, SQLiteToolStore, type StoredTool } from "./storage.js";
import { unitVector } from "./vectors.js";

export interface IntentRouterOptions {
  embedder?: Embedder | null;
  store?: SQLiteToolStore | null;
}

export interface FromConfigOptions {
  embedder?: Embedder | null;
  store?: SQLiteToolStore | null;
  warm?: boolean;
}

export interface RouteOptions {
  topK?: number;
  threshold?: number;
  mode?: RetrievalMode | string;
  tags?: readonly string[];
  allowedTools?: readonly string[];
  locale?: string;
}

export interface FilterToolsOptions<T> extends RouteOptions {
  key?: (tool: T) => string;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type ToolCallable = (...args: any[]) => any;

function parseRetrievalMode(value: RetrievalMode | string): RetrievalMode {
  if (
    value === RetrievalMode.HYBRID ||
    value === RetrievalMode.SEMANTIC ||
    value === RetrievalMode.LEXICAL
  ) {
    return value;
  }
  throw new ConfigError(
    `Invalid retrieval mode '${String(value)}'. Expected 'hybrid', 'semantic', or 'lexical'.`,
  );
}

/** Routes user queries to relevant tools using hybrid SQLite RAG. */
export class IntentRouter {
  private readonly _config: RouterConfig;
  private readonly _ownsEmbedder: boolean;
  private _embedder: Embedder | null;
  private _embedderInitialized: boolean;
  private readonly _ownsStore: boolean;
  private readonly _store: SQLiteToolStore;
  private _warmed = false;
  private readonly callables = new Map<string, ToolCallable>();

  constructor(config: RouterConfig, options: IntentRouterOptions = {}) {
    this._config = config;
    this._ownsEmbedder = options.embedder === undefined;
    this._embedder = options.embedder ?? null;
    this._embedderInitialized = options.embedder !== undefined;
    this._ownsStore = options.store === undefined;
    this._store =
      options.store ??
      new SQLiteToolStore(config.storage.path, { walMode: config.storage.wal_mode });
  }

  /** Create a router from a YAML, JSON, or TOML configuration file. */
  static async fromConfig(
    configPath: string,
    options: FromConfigOptions = {},
  ): Promise<IntentRouter> {
    const config = loadConfig(configPath);
    const router = new IntentRouter(config, {
      embedder: options.embedder,
      store: options.store,
    });
    if (options.warm) {
      await router.warm();
    }
    return router;
  }

  /** Create a router from an in-memory configuration object. */
  static async fromDict(
    data: Record<string, unknown>,
    options: FromConfigOptions = {},
  ): Promise<IntentRouter> {
    const config = loadConfigDict(data);
    const router = new IntentRouter(config, {
      embedder: options.embedder,
      store: options.store,
    });
    if (options.warm) {
      await router.warm();
    }
    return router;
  }

  /** Return the validated router configuration. */
  get config(): RouterConfig {
    return this._config;
  }

  /** Return the underlying SQLite RAG store. */
  get store(): SQLiteToolStore {
    return this._store;
  }

  private resolveModelIdSync(): string | null {
    if (this._embedderInitialized) {
      return this._embedder !== null ? this._embedder.modelId : null;
    }
    const cfg = this._config.embedder;
    if (cfg.provider === "none" || cfg.provider === "custom") {
      return null;
    }
    if (cfg.provider === "onnx") {
      return `onnx:Xenova/multilingual-e5-small@${EMBEDDING_REVISION}`;
    }
    if (cfg.provider === "openai" && cfg.model) {
      return `openai:${cfg.model}`;
    }
    if (cfg.provider === "ollama" && cfg.model) {
      return `ollama:${cfg.model}`;
    }
    return null;
  }

  /** Return the deterministic fingerprint for the current config and embedder. */
  get cacheKey(): string {
    return this._config.fingerprint(this.resolveModelIdSync());
  }

  /** Return true when the router index is warmed and ready to route. */
  ready(): boolean {
    return this._warmed;
  }

  private async ensureEmbedder(): Promise<Embedder | null> {
    if (!this._embedderInitialized) {
      this._embedder = await createEmbedder(this._config.embedder);
      this._embedderInitialized = true;
    }
    return this._embedder;
  }

  /**
   * Sync enabled tools and anchor embeddings into SQLite.
   * Returns true if the store was re-indexed, or false on a cache hit.
   */
  async warm(options: { force?: boolean } = {}): Promise<boolean> {
    const force = options.force ?? false;
    const embedder = await this.ensureEmbedder();
    const mode = this._config.routing.mode;

    if (
      (mode === RetrievalMode.HYBRID || mode === RetrievalMode.SEMANTIC) &&
      embedder === null
    ) {
      throw new ConfigError(
        "Semantic or hybrid mode requires an embedder " +
          "(configure embedder.provider, pass embedder, or set routing.mode='lexical').",
      );
    }

    const fingerprint = this.cacheKey;
    if (!force && this._store.isSynced(fingerprint)) {
      this._warmed = true;
      return false;
    }

    const enabledTools = this._config.enabledTools();
    if (enabledTools.length === 0) {
      throw new ConfigError("At least one tool must have enabled=true.");
    }

    const rawAnchors: Array<[string, string, string, string]> = [];
    const includeDesc = this._config.routing.include_description_as_anchor;
    for (const tool of enabledTools) {
      for (const [locale, kind, text] of tool.iterAnchors({ includeDescription: includeDesc })) {
        rawAnchors.push([tool.id, locale, kind, text]);
      }
    }

    const indexedAnchors: IndexedAnchor[] = [];
    let dimension: number | null = embedder !== null ? embedder.dimension : null;

    if (embedder !== null && rawAnchors.length > 0) {
      const prefix = this._config.routing.anchor_prefix;
      const texts = rawAnchors.map(([, , , text]) => `${prefix}${text}`);
      const rawVectors = await embedder.embed(texts);
      if (rawVectors.length !== rawAnchors.length) {
        throw new EmbedderError(
          "ROUTER_VECTOR",
          `Anchor embedding count mismatch: expected ${rawAnchors.length}, got ${rawVectors.length}.`,
        );
      }

      let expectedDim = embedder.dimension;
      for (let i = 0; i < rawAnchors.length; i++) {
        const [toolId, locale, kind, text] = rawAnchors[i]!;
        const rawVec = rawVectors[i]!;
        const normVec = unitVector(rawVec, expectedDim);
        if (expectedDim === null) {
          expectedDim = normVec.length;
        }
        dimension = expectedDim;
        indexedAnchors.push({
          tool_id: toolId,
          locale,
          kind,
          text,
          embedding: normVec,
        });
      }
    } else {
      for (const [toolId, locale, kind, text] of rawAnchors) {
        indexedAnchors.push({
          tool_id: toolId,
          locale,
          kind,
          text,
          embedding: null,
        });
      }
    }

    this._store.sync(enabledTools, indexedAnchors, {
      fingerprint,
      embedderId: embedder !== null ? embedder.modelId : null,
      dimension,
    });
    this._warmed = true;
    return true;
  }

  /** Select and rank tools for query using the configured SQLite RAG strategy. */
  async route(query: string, options: RouteOptions = {}): Promise<RoutingResult> {
    if (!this._warmed) {
      throw new RouterNotReadyError();
    }

    const started = performance.now();
    const effectiveMode =
      options.mode !== undefined
        ? parseRetrievalMode(options.mode)
        : this._config.routing.mode;
    const effectiveThreshold =
      options.threshold !== undefined
        ? Number(options.threshold)
        : this._config.routing.threshold;
    const effectiveTopK =
      options.topK !== undefined
        ? Math.trunc(options.topK)
        : this._config.routing.max_tools;

    if (!(effectiveThreshold >= 0.0 && effectiveThreshold < 1.0)) {
      throw new ConfigError("threshold must be in [0.0, 1.0).");
    }
    if (!Number.isFinite(effectiveTopK) || effectiveTopK < 1) {
      throw new ConfigError("top_k must be >= 1.");
    }

    const cacheKey = this.cacheKey;
    const candidates = this._store.loadTools({
      tags: options.tags,
      allowedTools: options.allowedTools,
    });
    if (candidates.length === 0) {
      return new RoutingResult({
        query,
        mode: effectiveMode,
        tools: [],
        scores: [],
        cache_key: cacheKey,
        latency_ms: performance.now() - started,
      });
    }

    const candidateIds = new Set(candidates.map((tool) => tool.id));
    const cleanedQuery = query.trim();

    if (!cleanedQuery) {
      const sortedCandidates = [...candidates].sort((a, b) =>
        a.id < b.id ? -1 : a.id > b.id ? 1 : 0,
      );
      const emptyScores = sortedCandidates.map((tool) =>
        IntentRouter.buildScore(tool, 0.0, null, null, null, {
          selected: tool.always_include,
          alwaysIncluded: tool.always_include,
        }),
      );
      const selected = emptyScores.filter((item) => item.selected);
      return new RoutingResult({
        query,
        mode: effectiveMode,
        tools: selected,
        scores: emptyScores,
        cache_key: cacheKey,
        latency_ms: performance.now() - started,
      });
    }

    let semanticHits = new Map<string, [number, MatchedAnchor]>();
    let lexicalHits = new Map<string, [number, MatchedAnchor]>();

    if (effectiveMode === RetrievalMode.HYBRID || effectiveMode === RetrievalMode.SEMANTIC) {
      const embedder = await this.ensureEmbedder();
      if (embedder === null) {
        throw new EmbedderError(
          "EMBEDDER_UNAVAILABLE",
          "Semantic or hybrid routing requires an embedder.",
        );
      }
      const prefixed = `${this._config.routing.query_prefix}${cleanedQuery}`;
      const vectors = await embedder.embed([prefixed]);
      if (vectors.length !== 1) {
        throw new EmbedderError(
          "ROUTER_VECTOR",
          `Query embedding count mismatch: expected 1, got ${vectors.length}.`,
        );
      }
      const queryVector = unitVector(vectors[0]!, embedder.dimension);
      semanticHits = this._store.searchSemantic(queryVector, {
        candidateToolIds: candidateIds,
        locale: options.locale,
      });
    }

    if (effectiveMode === RetrievalMode.HYBRID || effectiveMode === RetrievalMode.LEXICAL) {
      lexicalHits = this._store.searchLexical(cleanedQuery, {
        candidateToolIds: candidateIds,
        locale: options.locale,
      });
    }

    const wSem = this._config.routing.semantic_weight;
    const wLex = this._config.routing.lexical_weight;

    type ScoredEntry = {
      tool: StoredTool;
      combined: number;
      semScore: number | null;
      lexScore: number | null;
      anchor: MatchedAnchor | null;
    };

    const scoredEntries: ScoredEntry[] = [];
    for (const tool of candidates) {
      const semEntry = semanticHits.get(tool.id);
      const lexEntry = lexicalHits.get(tool.id);
      const semScore = semEntry !== undefined ? semEntry[0] : null;
      const lexScore = lexEntry !== undefined ? lexEntry[0] : null;

      let combined: number;
      let anchor: MatchedAnchor | null;

      if (effectiveMode === RetrievalMode.SEMANTIC) {
        combined = semScore !== null ? semScore : 0.0;
        anchor = semEntry !== undefined ? semEntry[1] : null;
      } else if (effectiveMode === RetrievalMode.LEXICAL) {
        combined = lexScore !== null ? lexScore : 0.0;
        anchor = lexEntry !== undefined ? lexEntry[1] : null;
      } else {
        const semClamped = semScore !== null ? Math.max(0.0, semScore) : 0.0;
        const lexVal = lexScore !== null ? lexScore : 0.0;
        combined = (wSem * semClamped + wLex * lexVal) / (wSem + wLex);
        if (semEntry !== undefined && lexEntry !== undefined) {
          anchor = wSem * semClamped >= wLex * lexVal ? semEntry[1] : lexEntry[1];
        } else {
          anchor =
            semEntry !== undefined
              ? semEntry[1]
              : lexEntry !== undefined
                ? lexEntry[1]
                : null;
        }
      }

      scoredEntries.push({ tool, combined, semScore, lexScore, anchor });
    }

    scoredEntries.sort((a, b) => {
      if (b.combined !== a.combined) {
        return b.combined - a.combined;
      }
      const semA = a.semScore !== null ? a.semScore : -1.0;
      const semB = b.semScore !== null ? b.semScore : -1.0;
      if (semB !== semA) {
        return semB - semA;
      }
      const lexA = a.lexScore !== null ? a.lexScore : 0.0;
      const lexB = b.lexScore !== null ? b.lexScore : 0.0;
      if (lexB !== lexA) {
        return lexB - lexA;
      }
      return a.tool.id < b.tool.id ? -1 : a.tool.id > b.tool.id ? 1 : 0;
    });

    const selectedIds: string[] = [];
    const selectedSet = new Set<string>();

    for (const entry of scoredEntries) {
      if (selectedIds.length >= effectiveTopK) {
        break;
      }
      if (entry.combined >= effectiveThreshold) {
        selectedIds.push(entry.tool.id);
        selectedSet.add(entry.tool.id);
      }
    }

    const minTools = Math.min(this._config.routing.min_tools, effectiveTopK);
    if (selectedIds.length < minTools) {
      for (const entry of scoredEntries) {
        if (selectedIds.length >= minTools) {
          break;
        }
        if (!selectedSet.has(entry.tool.id)) {
          selectedIds.push(entry.tool.id);
          selectedSet.add(entry.tool.id);
        }
      }
    }

    const alwaysIncludedIds = new Set<string>();
    for (const entry of scoredEntries) {
      if (entry.tool.always_include && !selectedSet.has(entry.tool.id)) {
        selectedIds.push(entry.tool.id);
        selectedSet.add(entry.tool.id);
        alwaysIncludedIds.add(entry.tool.id);
      }
    }

    const scoreById = new Map<string, ToolScore>();
    const allScores: ToolScore[] = [];
    for (const entry of scoredEntries) {
      const item = IntentRouter.buildScore(
        entry.tool,
        entry.combined,
        entry.semScore,
        entry.lexScore,
        entry.anchor,
        {
          selected: selectedSet.has(entry.tool.id),
          alwaysIncluded: alwaysIncludedIds.has(entry.tool.id),
        },
      );
      scoreById.set(entry.tool.id, item);
      allScores.push(item);
    }

    const selectedTools = selectedIds.map((toolId) => scoreById.get(toolId)!);

    return new RoutingResult({
      query,
      mode: effectiveMode,
      tools: selectedTools,
      scores: allScores,
      cache_key: cacheKey,
      latency_ms: performance.now() - started,
    });
  }

  /** Bind a callable function to a configured toolId. */
  registerTool<F extends ToolCallable>(toolId: string, func: F): F {
    const knownIds = new Set(this._config.tools.map((t) => t.id));
    if (!knownIds.has(toolId)) {
      throw new ConfigError(`Cannot register callable for unknown tool_id '${toolId}'.`);
    }
    this.callables.set(toolId, func);
    return func;
  }

  /** Bind a function to a configured tool id (explicit toolId or function.name). */
  tool<F extends ToolCallable>(func: F): F;
  tool<F extends ToolCallable>(toolId: string, func: F): F;
  tool<F extends ToolCallable>(target: string | F, maybeFunc?: F): F {
    if (typeof target === "function") {
      if (!target.name) {
        throw new ConfigError("Callable passed to router.tool() must have a function name.");
      }
      return this.registerTool(target.name, target);
    }
    if (typeof maybeFunc !== "function") {
      throw new ConfigError("router.tool(toolId, func) requires a function argument.");
    }
    return this.registerTool(target, maybeFunc);
  }

  /** Route query and return bound callables in rank order. */
  async selectCallables(query: string, options: RouteOptions = {}): Promise<ToolCallable[]> {
    const result = await this.route(query, options);
    const selected: ToolCallable[] = [];
    for (const toolId of result.tool_ids) {
      const fn = this.callables.get(toolId);
      if (fn !== undefined) {
        selected.push(fn);
      }
    }
    return selected;
  }

  /** Filter and rank arbitrary tool objects (callables, OpenAI/Anthropic objects, MCP tools). */
  async filterTools<T>(
    query: string,
    tools: readonly T[],
    options: FilterToolsOptions<T> = {},
  ): Promise<T[]> {
    const { key, ...routeOptions } = options;
    const byName = new Map<string, T[]>();
    for (const item of tools) {
      const name = key !== undefined ? key(item) : extractToolName(item);
      const bucket = byName.get(name);
      if (bucket !== undefined) {
        bucket.push(item);
      } else {
        byName.set(name, [item]);
      }
    }

    const result = await this.route(query, routeOptions);
    const selected: T[] = [];
    for (const toolScore of result.tools) {
      let matched = byName.get(toolScore.tool_id);
      if ((!matched || matched.length === 0) && toolScore.name !== toolScore.tool_id) {
        matched = byName.get(toolScore.name);
      }
      if (matched && matched.length > 0) {
        selected.push(...matched);
      }
    }
    return selected;
  }

  /** Filter and rank OpenAI/Anthropic/MCP tool schema objects. */
  async selectSchemas<T extends Record<string, unknown>>(
    query: string,
    schemas: readonly T[],
    options: FilterToolsOptions<T> = {},
  ): Promise<T[]> {
    return this.filterTools(query, schemas, options);
  }

  private static buildScore(
    tool: StoredTool,
    score: number,
    semanticScore: number | null,
    lexicalScore: number | null,
    matchedAnchor: MatchedAnchor | null,
    flags: { selected: boolean; alwaysIncluded: boolean },
  ): ToolScore {
    return {
      tool_id: tool.id,
      name: tool.name,
      description: tool.description,
      score,
      semantic_score: semanticScore,
      lexical_score: lexicalScore,
      selected: flags.selected,
      always_included: flags.alwaysIncluded,
      matched_anchor: matchedAnchor,
      tags: [...tool.tags],
      metadata: tool.metadata,
    };
  }

  /** Close owned store and embedder resources. */
  async close(): Promise<void> {
    this._warmed = false;
    if (this._ownsStore) {
      this._store.close();
    }
    if (this._ownsEmbedder && this._embedder !== null) {
      await this._embedder.close();
    }
  }

  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }
}
