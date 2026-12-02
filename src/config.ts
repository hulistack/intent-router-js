/** Configuration models and YAML/JSON/TOML loaders for intent-router-js. */

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { parse as parseToml } from "smol-toml";
import { parse as parseYaml } from "yaml";
import { z } from "zod";
import { ConfigError } from "./errors.js";

/** Supported retrieval strategies for tool routing. */
export const RetrievalMode = {
  HYBRID: "hybrid",
  SEMANTIC: "semantic",
  LEXICAL: "lexical",
} as const;

export type RetrievalMode = (typeof RetrievalMode)[keyof typeof RetrievalMode];

/** Expand a leading `~` or `~/` to the user's home directory. */
export function expandUserPath(inputPath: string): string {
  if (inputPath === "~") {
    return os.homedir();
  }
  if (inputPath.startsWith("~/") || inputPath.startsWith("~\\")) {
    return path.join(os.homedir(), inputPath.slice(2));
  }
  return inputPath;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => sortKeysDeep(item));
  }
  if (isPlainObject(value)) {
    const sorted: Record<string, unknown> = {};
    const keys = Object.keys(value).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    for (const key of keys) {
      const val = value[key];
      if (val !== undefined) {
        sorted[key] = sortKeysDeep(val);
      }
    }
    return sorted;
  }
  return value;
}

const nonEmptyTrimmedString = z
  .string()
  .refine((v) => v.trim().length > 0, { message: "Value must not be empty or whitespace." });

export const toolDefinitionSchema = z.strictObject({
  id: nonEmptyTrimmedString.describe("Unique identifier of the tool."),
  name: z
    .string()
    .nullable()
    .default(null)
    .describe("Optional display or callable name; defaults to id."),
  description: nonEmptyTrimmedString.describe("Human-readable tool description."),
  anchors: z
    .union([z.record(z.string(), z.array(z.string())), z.array(z.string())])
    .default({})
    .describe("Representative user utterances (flat list or locale-keyed mapping)."),
  tags: z.array(z.string()).default([]).describe("Optional tags for filtering."),
  always_include: z
    .boolean()
    .default(false)
    .describe("If true, include this tool even when its score is below threshold."),
  enabled: z.boolean().default(true).describe("Whether this tool participates in routing."),
  metadata: z
    .record(z.string(), z.unknown())
    .default({})
    .describe("Arbitrary metadata returned with routing results."),
});

export type ToolDefinitionInput = z.input<typeof toolDefinitionSchema>;

export const routingConfigSchema = z
  .strictObject({
    mode: z.enum(["hybrid", "semantic", "lexical"]).default("hybrid"),
    threshold: z.number().gte(0.0).lt(1.0).default(0.45),
    max_tools: z.number().int().gte(1).lte(100).default(5),
    min_tools: z.number().int().gte(0).lte(100).default(0),
    semantic_weight: z.number().gte(0.0).lte(1.0).default(0.7),
    lexical_weight: z.number().gte(0.0).lte(1.0).default(0.3),
    include_description_as_anchor: z.boolean().default(true),
    query_prefix: z.string().default("query: "),
    anchor_prefix: z.string().default("query: "),
  })
  .superRefine((val, ctx) => {
    if (val.min_tools > val.max_tools) {
      ctx.addIssue({
        code: "custom",
        message: "min_tools cannot be greater than max_tools.",
        path: ["min_tools"],
      });
    }
    if (val.mode === RetrievalMode.HYBRID && val.semantic_weight + val.lexical_weight <= 0.0) {
      ctx.addIssue({
        code: "custom",
        message: "Hybrid mode requires semantic_weight + lexical_weight > 0.",
        path: ["semantic_weight"],
      });
    }
  });

export type RoutingConfig = z.output<typeof routingConfigSchema>;
export type RoutingConfigInput = z.input<typeof routingConfigSchema>;

export const storageConfigSchema = z.strictObject({
  path: z.string().default(":memory:"),
  auto_sync: z.boolean().default(true),
  wal_mode: z.boolean().default(true),
});

export type StorageConfig = z.output<typeof storageConfigSchema>;
export type StorageConfigInput = z.input<typeof storageConfigSchema>;

export const embedderConfigSchema = z.strictObject({
  provider: z.enum(["onnx", "openai", "ollama", "none", "custom"]).default("none"),
  model: z.string().nullable().default(null),
  model_dir: z.string().nullable().default(null),
  base_url: z.string().nullable().default(null),
  api_key_env: z.string().nullable().default(null),
  dimension: z.number().int().gte(1).nullable().default(null),
  max_tokens: z.number().int().gte(1).default(512),
  timeout_seconds: z.number().gt(0.0).default(30.0),
  threads: z.number().int().gte(1).default(1),
  verify_checksums: z.boolean().default(true),
});

export type EmbedderConfig = z.output<typeof embedderConfigSchema>;
export type EmbedderConfigInput = z.input<typeof embedderConfigSchema>;

export const routerConfigSchema = z
  .strictObject({
    version: z.string().default("1"),
    routing: routingConfigSchema.default(() => routingConfigSchema.parse({})),
    storage: storageConfigSchema.default(() => storageConfigSchema.parse({})),
    embedder: embedderConfigSchema.default(() => embedderConfigSchema.parse({})),
    tools: z.array(toolDefinitionSchema).min(1),
  })
  .superRefine((val, ctx) => {
    const seen = new Set<string>();
    const duplicates = new Set<string>();
    for (const tool of val.tools) {
      const id = tool.id.trim();
      if (seen.has(id)) {
        duplicates.add(id);
      }
      seen.add(id);
    }
    if (duplicates.size > 0) {
      const sorted = Array.from(duplicates).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      ctx.addIssue({
        code: "custom",
        message: `Duplicate tool ids found: ${sorted.join(", ")}`,
        path: ["tools"],
      });
    }
  });

export type RouterConfigInput = z.input<typeof routerConfigSchema>;

function formatZodError(err: z.ZodError): string {
  return err.issues
    .map((issue) => {
      const loc = issue.path.length > 0 ? issue.path.join(".") : "<root>";
      return `${loc}: ${issue.message}`;
    })
    .join("; ");
}

function normalizeToolFields(parsed: z.output<typeof toolDefinitionSchema>): {
  id: string;
  name: string | null;
  description: string;
  anchors: Record<string, string[]> | string[];
  tags: string[];
  always_include: boolean;
  enabled: boolean;
  metadata: Record<string, unknown>;
} {
  const id = parsed.id.trim();
  const description = parsed.description.trim();
  const name = parsed.name === null ? null : parsed.name.trim() || null;

  const seenTags = new Set<string>();
  const tags: string[] = [];
  for (const item of parsed.tags) {
    const cleaned = item.trim();
    if (cleaned && !seenTags.has(cleaned)) {
      seenTags.add(cleaned);
      tags.push(cleaned);
    }
  }

  return {
    id,
    name,
    description,
    anchors: parsed.anchors,
    tags,
    always_include: parsed.always_include,
    enabled: parsed.enabled,
    metadata: parsed.metadata,
  };
}

/** Declarative definition of a routable tool and its intent anchors. */
export class ToolDefinition {
  readonly id: string;
  readonly name: string | null;
  readonly description: string;
  readonly anchors: Record<string, string[]> | string[];
  readonly tags: string[];
  readonly always_include: boolean;
  readonly enabled: boolean;
  readonly metadata: Record<string, unknown>;

  constructor(input: ToolDefinitionInput) {
    const result = toolDefinitionSchema.safeParse(input);
    if (!result.success) {
      throw new ConfigError(`Configuration validation failed: ${formatZodError(result.error)}`);
    }
    const normalized = normalizeToolFields(result.data);
    this.id = normalized.id;
    this.name = normalized.name;
    this.description = normalized.description;
    this.anchors = normalized.anchors;
    this.tags = normalized.tags;
    this.always_include = normalized.always_include;
    this.enabled = normalized.enabled;
    this.metadata = normalized.metadata;
  }

  /** Return the tool name, falling back to its id. */
  get displayName(): string {
    return this.name || this.id;
  }

  /** Return deduplicated [locale, kind, text] tuples for indexing. */
  iterAnchors(options: { includeDescription?: boolean } = {}): [string, string, string][] {
    const includeDescription = options.includeDescription ?? true;
    const collected: [string, string, string][] = [];
    const seen = new Set<string>();

    const add = (locale: string, kind: string, rawText: string): void => {
      const text = rawText.trim();
      if (!text) {
        return;
      }
      const key = `${locale}\0${kind}\0${text}`;
      if (!seen.has(key)) {
        seen.add(key);
        collected.push([locale, kind, text]);
      }
    };

    if (Array.isArray(this.anchors)) {
      for (const text of this.anchors) {
        add("default", "anchor", text);
      }
    } else {
      for (const [locale, texts] of Object.entries(this.anchors)) {
        const loc = locale.trim() || "default";
        for (const text of texts) {
          add(loc, "anchor", text);
        }
      }
    }

    if (includeDescription) {
      add("default", "description", `${this.displayName}: ${this.description}`);
    }

    return collected;
  }
}

/** Top-level configuration object defining tools, storage, embedder, and routing rules. */
export class RouterConfig {
  readonly version: string;
  readonly routing: RoutingConfig;
  readonly storage: StorageConfig;
  readonly embedder: EmbedderConfig;
  readonly tools: ToolDefinition[];

  constructor(input: RouterConfigInput) {
    const result = routerConfigSchema.safeParse(input);
    if (!result.success) {
      throw new ConfigError(`Configuration validation failed: ${formatZodError(result.error)}`);
    }
    this.version = result.data.version;
    this.routing = result.data.routing;
    this.storage = result.data.storage;
    this.embedder = result.data.embedder;
    this.tools = result.data.tools.map((t) => new ToolDefinition(t));
  }

  /** Return only enabled tool definitions in declaration order. */
  enabledTools(): ToolDefinition[] {
    return this.tools.filter((tool) => tool.enabled);
  }

  /** Compute a deterministic SHA-256 fingerprint for index cache validation. */
  fingerprint(embedderId: string | null = null): string {
    const sortedEnabled = [...this.enabledTools()].sort((a, b) =>
      a.id < b.id ? -1 : a.id > b.id ? 1 : 0,
    );

    const payload = {
      version: this.version,
      embedder_id: embedderId ?? null,
      anchor_prefix: this.routing.anchor_prefix,
      include_description_as_anchor: this.routing.include_description_as_anchor,
      tools: sortedEnabled.map((tool) => ({
        id: tool.id,
        name: tool.displayName,
        description: tool.description,
        tags: tool.tags,
        always_include: tool.always_include,
        metadata: tool.metadata,
        anchors: tool.iterAnchors({
          includeDescription: this.routing.include_description_as_anchor,
        }),
      })),
    };

    const canonical = JSON.stringify(sortKeysDeep(payload));
    return crypto.createHash("sha256").update(canonical, "utf-8").digest("hex");
  }
}

/** Validate an in-memory object into a RouterConfig. */
export function loadConfigDict(data: Record<string, unknown>): RouterConfig {
  if (!isPlainObject(data)) {
    throw new ConfigError("Top-level configuration must be a mapping/object.");
  }
  return new RouterConfig(data as RouterConfigInput);
}

/** Load and validate a YAML, JSON, or TOML router configuration file. */
export function loadConfig(configPathInput: string): RouterConfig {
  const expandedPath = expandUserPath(configPathInput);
  if (!fs.existsSync(expandedPath)) {
    throw new ConfigError(`Configuration file not found: ${expandedPath}`, {
      code: "CONFIG_NOT_FOUND",
    });
  }

  let stat: fs.Stats;
  try {
    stat = fs.statSync(expandedPath);
  } catch (err) {
    throw new ConfigError(`Failed to inspect configuration file ${expandedPath}: ${String(err)}`, {
      cause: err,
    });
  }
  if (!stat.isFile()) {
    throw new ConfigError(`Configuration path is not a file: ${expandedPath}`, {
      code: "CONFIG_INVALID",
    });
  }

  const resolvedPath = path.resolve(expandedPath);
  const baseDir = path.dirname(resolvedPath);
  const suffix = path.extname(resolvedPath).toLowerCase();

  let rawText: string;
  try {
    rawText = fs.readFileSync(resolvedPath, "utf-8");
  } catch (err) {
    throw new ConfigError(`Failed to read configuration file ${resolvedPath}: ${String(err)}`, {
      cause: err,
    });
  }

  let parsed: unknown;
  try {
    if (suffix === ".yaml" || suffix === ".yml") {
      parsed = parseYaml(rawText);
    } else if (suffix === ".json") {
      parsed = JSON.parse(rawText);
    } else if (suffix === ".toml") {
      parsed = parseToml(rawText);
    } else {
      throw new ConfigError(
        `Unsupported config format '${suffix}'. Use .yaml, .yml, .json, or .toml.`,
      );
    }
  } catch (err) {
    if (err instanceof ConfigError) {
      throw err;
    }
    throw new ConfigError(`Failed to parse ${path.basename(resolvedPath)}: ${String(err)}`, {
      cause: err,
    });
  }

  if (!isPlainObject(parsed)) {
    throw new ConfigError("Top-level configuration must be a mapping/object.");
  }

  const config = loadConfigDict(parsed);

  // Resolve relative filesystem paths relative to the config file directory.
  if (config.storage.path !== ":memory:") {
    const storagePath = expandUserPath(config.storage.path);
    if (!path.isAbsolute(storagePath)) {
      config.storage.path = path.resolve(baseDir, storagePath);
    } else {
      config.storage.path = storagePath;
    }
  }

  if (config.embedder.model_dir !== null) {
    const modelDir = expandUserPath(config.embedder.model_dir);
    if (!path.isAbsolute(modelDir)) {
      config.embedder.model_dir = path.resolve(baseDir, modelDir);
    } else {
      config.embedder.model_dir = modelDir;
    }
  }

  return config;
}

/** Return the JSON Schema object for RouterConfig. */
export function exportJsonSchema(): Record<string, unknown> {
  const schema = z.toJSONSchema(routerConfigSchema) as Record<string, unknown>;
  schema.title = "RouterConfig";
  return schema;
}
