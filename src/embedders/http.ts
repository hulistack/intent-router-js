/** HTTP-based embedders for OpenAI-compatible and Ollama endpoints. */

import { EmbedderError } from "../errors.js";
import { unitVector } from "../vectors.js";
import type { Embedder } from "./base.js";

export interface OpenAICompatibleEmbedderOptions {
  model: string;
  baseUrl?: string;
  apiKey?: string | null;
  apiKeyEnv?: string | null;
  dimension?: number | null;
  timeoutSeconds?: number;
  fetchFn?: typeof fetch;
}

/** Embedder calling an OpenAI-compatible POST /embeddings endpoint. */
export class OpenAICompatibleEmbedder implements Embedder {
  private readonly model: string;
  private readonly baseUrl: string;
  private readonly apiKey: string | null;
  private readonly _dimension: number | null;
  private readonly timeoutSeconds: number;
  private readonly fetchFn: typeof fetch;

  constructor(options: OpenAICompatibleEmbedderOptions) {
    this.model = options.model;
    this.baseUrl = (options.baseUrl ?? "https://api.openai.com/v1").replace(/\/+$/, "");
    this._dimension = options.dimension ?? null;
    this.timeoutSeconds = options.timeoutSeconds ?? 30.0;
    this.fetchFn = options.fetchFn ?? globalThis.fetch;

    const apiKeyEnv = options.apiKeyEnv === undefined ? "OPENAI_API_KEY" : options.apiKeyEnv;
    let resolvedKey = options.apiKey ?? null;
    if (resolvedKey === null && apiKeyEnv) {
      resolvedKey = process.env[apiKeyEnv] ?? null;
    }
    this.apiKey = resolvedKey;
  }

  get modelId(): string {
    return `openai:${this.model}`;
  }

  get dimension(): number | null {
    return this._dimension;
  }

  async embed(texts: readonly string[]): Promise<number[][]> {
    if (texts.length === 0) {
      return [];
    }

    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }

    const payload = { model: this.model, input: [...texts] };
    let body: unknown;
    try {
      const response = await this.fetchFn(`${this.baseUrl}/embeddings`, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(this.timeoutSeconds * 1000),
      });
      if (!response.ok) {
        throw new EmbedderError(
          "EMBEDDER_HTTP_ERROR",
          `Embedding request failed with HTTP ${response.status} ${response.statusText}`,
          { retryable: true },
        );
      }
      try {
        body = await response.json();
      } catch (jsonErr) {
        throw new EmbedderError(
          "EMBEDDER_RESPONSE_INVALID",
          `Invalid JSON response: ${String(jsonErr)}`,
          { cause: jsonErr },
        );
      }
    } catch (err) {
      if (err instanceof EmbedderError) {
        throw err;
      }
      throw new EmbedderError("EMBEDDER_HTTP_ERROR", `Embedding request failed: ${String(err)}`, {
        retryable: true,
        cause: err,
      });
    }

    const data =
      typeof body === "object" && body !== null
        ? (body as Record<string, unknown>).data
        : undefined;
    if (!Array.isArray(data) || data.length !== texts.length) {
      throw new EmbedderError(
        "ROUTER_VECTOR",
        "Embedding endpoint returned a mismatched number of vectors.",
      );
    }

    const sortedItems = [...data].sort((a, b) => {
      const idxA =
        typeof a === "object" && a !== null ? Number((a as Record<string, unknown>).index ?? 0) : 0;
      const idxB =
        typeof b === "object" && b !== null ? Number((b as Record<string, unknown>).index ?? 0) : 0;
      return idxA - idxB;
    });

    const vectors: number[][] = [];
    for (const item of sortedItems) {
      const raw =
        typeof item === "object" && item !== null
          ? (item as Record<string, unknown>).embedding
          : undefined;
      if (!Array.isArray(raw)) {
        throw new EmbedderError("ROUTER_VECTOR", "Missing 'embedding' list in response item.");
      }
      vectors.push(unitVector(raw as number[], this._dimension));
    }
    return vectors;
  }

  close(): void {
    // No persistent connection to close for fetch.
  }
}

export interface OllamaEmbedderOptions {
  model: string;
  baseUrl?: string;
  dimension?: number | null;
  timeoutSeconds?: number;
  fetchFn?: typeof fetch;
}

/** Embedder calling a local or remote Ollama POST /api/embed endpoint. */
export class OllamaEmbedder implements Embedder {
  private readonly model: string;
  private readonly baseUrl: string;
  private readonly _dimension: number | null;
  private readonly timeoutSeconds: number;
  private readonly fetchFn: typeof fetch;

  constructor(options: OllamaEmbedderOptions) {
    this.model = options.model;
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:11434").replace(/\/+$/, "");
    this._dimension = options.dimension ?? null;
    this.timeoutSeconds = options.timeoutSeconds ?? 30.0;
    this.fetchFn = options.fetchFn ?? globalThis.fetch;
  }

  get modelId(): string {
    return `ollama:${this.model}`;
  }

  get dimension(): number | null {
    return this._dimension;
  }

  async embed(texts: readonly string[]): Promise<number[][]> {
    if (texts.length === 0) {
      return [];
    }

    const payload = { model: this.model, input: [...texts] };
    let body: unknown;
    try {
      const response = await this.fetchFn(`${this.baseUrl}/api/embed`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(this.timeoutSeconds * 1000),
      });
      if (!response.ok) {
        throw new EmbedderError(
          "EMBEDDER_HTTP_ERROR",
          `Ollama embedding request failed with HTTP ${response.status} ${response.statusText}`,
          { retryable: true },
        );
      }
      try {
        body = await response.json();
      } catch (jsonErr) {
        throw new EmbedderError(
          "EMBEDDER_RESPONSE_INVALID",
          `Invalid JSON response: ${String(jsonErr)}`,
          { cause: jsonErr },
        );
      }
    } catch (err) {
      if (err instanceof EmbedderError) {
        throw err;
      }
      throw new EmbedderError(
        "EMBEDDER_HTTP_ERROR",
        `Ollama embedding request failed: ${String(err)}`,
        { retryable: true, cause: err },
      );
    }

    const rawEmbeddings =
      typeof body === "object" && body !== null
        ? (body as Record<string, unknown>).embeddings
        : undefined;
    if (!Array.isArray(rawEmbeddings) || rawEmbeddings.length !== texts.length) {
      throw new EmbedderError(
        "ROUTER_VECTOR",
        "Ollama endpoint returned a mismatched number of embeddings.",
      );
    }

    return rawEmbeddings.map((vec) => unitVector(vec as number[], this._dimension));
  }

  close(): void {
    // No persistent connection to close for fetch.
  }
}
