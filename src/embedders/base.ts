/** Embedder interface and callable wrapper. */

import { unitVector } from "../vectors.js";

/** Interface implemented by synchronous or asynchronous embedding providers. */
export interface Embedder {
  /** Stable identifier of the embedding model used for cache keys. */
  readonly modelId: string;
  /** Expected embedding dimension, or null if determined dynamically. */
  readonly dimension: number | null;
  /** Embed a sequence of strings into float vectors. */
  embed(texts: readonly string[]): Promise<number[][]> | number[][];
  /** Release underlying resources. */
  close(): Promise<void> | void;
}

export type EmbedderCallback = (
  texts: string[],
) => Promise<readonly (readonly number[])[]> | readonly (readonly number[])[];

export interface CallableEmbedderOptions {
  modelId?: string;
  dimension?: number | null;
  normalize?: boolean;
}

/** Adapter wrapping a simple JS/TS function as an Embedder. */
export class CallableEmbedder implements Embedder {
  private readonly fn: EmbedderCallback;
  private readonly _modelId: string;
  private readonly _dimension: number | null;
  private readonly normalize: boolean;

  constructor(fn: EmbedderCallback, options: CallableEmbedderOptions = {}) {
    this.fn = fn;
    this._modelId = options.modelId ?? "callable";
    this._dimension = options.dimension ?? null;
    this.normalize = options.normalize ?? true;
  }

  get modelId(): string {
    return this._modelId;
  }

  get dimension(): number | null {
    return this._dimension;
  }

  async embed(texts: readonly string[]): Promise<number[][]> {
    if (texts.length === 0) {
      return [];
    }
    const rawVectors = await this.fn([...texts]);
    if (this.normalize) {
      return rawVectors.map((vec) => unitVector(vec, this._dimension));
    }
    return rawVectors.map((vec) => vec.map((x) => Number(x)));
  }

  close(): void {
    // Nothing to release for plain functions.
  }
}
