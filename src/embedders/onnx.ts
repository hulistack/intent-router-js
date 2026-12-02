/** Local CPU ONNX embedder for pinned Xenova/multilingual-e5-small. */

import fs from "node:fs";
import path from "node:path";
import { expandUserPath } from "../config.js";
import { EmbedderError } from "../errors.js";
import { unitVector } from "../vectors.js";
import { EMBEDDING_REVISION, verifyModels } from "./artifacts.js";
import type { Embedder } from "./base.js";

export interface TokenizerEncodingLike {
  ids: readonly number[];
  attention_mask: readonly number[];
}

export interface TokenizerLike {
  encode(text: string): TokenizerEncodingLike;
}

export interface OrtTensorLike {
  data: Float32Array | Float64Array | Int32Array | BigInt64Array | readonly number[];
  dims: readonly number[];
}

export interface OrtSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames?: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>;
  release?(): Promise<void>;
}

export interface OrtModuleLike {
  Tensor: new (type: string, data: BigInt64Array, dims: readonly number[]) => unknown;
  InferenceSession: {
    create(
      modelPath: string,
      options?: Record<string, unknown>,
    ): Promise<OrtSessionLike>;
  };
}

export interface OnnxE5EmbedderLoaders {
  loadOrt: () => Promise<OrtModuleLike>;
  loadTokenizer: (modelRoot: string) => Promise<TokenizerLike>;
}

export interface OnnxE5EmbedderOptions {
  verifyChecksums?: boolean;
  maxTokens?: number;
  threads?: number;
  dimension?: number;
  _loaders?: OnnxE5EmbedderLoaders;
}

async function defaultLoadOrt(): Promise<OrtModuleLike> {
  try {
    const modName = "onnxruntime-node";
    const ort = (await import(/* @vite-ignore */ modName)) as unknown as OrtModuleLike;
    return ort;
  } catch (err) {
    throw new EmbedderError(
      "EMBEDDER_UNAVAILABLE",
      "OnnxE5Embedder requires optional peer dependency 'onnxruntime-node'. Install with: npm install onnxruntime-node @huggingface/tokenizers",
      { cause: err },
    );
  }
}

async function defaultLoadTokenizer(modelRoot: string): Promise<TokenizerLike> {
  let TokenizerCtor: new (tokenizerJson: object, tokenizerConfig: object) => TokenizerLike;
  try {
    const modName = "@huggingface/tokenizers";
    const mod = (await import(/* @vite-ignore */ modName)) as unknown as {
      Tokenizer: new (tokenizerJson: object, tokenizerConfig: object) => TokenizerLike;
    };
    TokenizerCtor = mod.Tokenizer;
  } catch (err) {
    throw new EmbedderError(
      "EMBEDDER_UNAVAILABLE",
      "OnnxE5Embedder requires optional peer dependency '@huggingface/tokenizers'. Install with: npm install onnxruntime-node @huggingface/tokenizers",
      { cause: err },
    );
  }

  const tokenizerJsonPath = path.join(modelRoot, "tokenizer.json");
  const tokenizerConfigPath = path.join(modelRoot, "tokenizer_config.json");
  const tokenizerJson = JSON.parse(fs.readFileSync(tokenizerJsonPath, "utf-8")) as object;
  const tokenizerConfig = fs.existsSync(tokenizerConfigPath)
    ? (JSON.parse(fs.readFileSync(tokenizerConfigPath, "utf-8")) as object)
    : {};
  return new TokenizerCtor(tokenizerJson, tokenizerConfig);
}

/** Offline CPU ONNX embedder backed by onnxruntime-node and @huggingface/tokenizers. */
export class OnnxE5Embedder implements Embedder {
  private readonly _modelId: string;
  private readonly _dimension: number;
  private readonly maxTokens: number;
  private readonly ort: OrtModuleLike;
  private readonly tokenizer: TokenizerLike;
  private session: OrtSessionLike | null;
  private readonly inputNames: Set<string>;

  private constructor(
    ort: OrtModuleLike,
    tokenizer: TokenizerLike,
    session: OrtSessionLike,
    options: { dimension: number; maxTokens: number },
  ) {
    this.ort = ort;
    this.tokenizer = tokenizer;
    this.session = session;
    this.inputNames = new Set(session.inputNames);
    this._dimension = options.dimension;
    this.maxTokens = options.maxTokens;
    this._modelId = `onnx:Xenova/multilingual-e5-small@${EMBEDDING_REVISION}`;
  }

  /** Asynchronously create and initialize an OnnxE5Embedder from a local model directory. */
  static async create(
    modelDir: string,
    options: OnnxE5EmbedderOptions = {},
  ): Promise<OnnxE5Embedder> {
    const verifyChecksums = options.verifyChecksums ?? true;
    const maxTokens = options.maxTokens ?? 512;
    const threads = options.threads ?? 1;
    const dimension = options.dimension ?? 384;

    const loadOrt = options._loaders?.loadOrt ?? defaultLoadOrt;
    const loadTokenizer = options._loaders?.loadTokenizer ?? defaultLoadTokenizer;

    const ort = await loadOrt();

    const root = path.resolve(expandUserPath(modelDir));
    let modelRoot: string;
    if (verifyChecksums) {
      verifyModels(root);
      modelRoot = path.join(root, "multilingual-e5-small");
    } else {
      const candidate = path.join(root, "multilingual-e5-small");
      modelRoot =
        fs.existsSync(candidate) && fs.statSync(candidate).isDirectory() ? candidate : root;
    }

    const tokenizerPath = path.join(modelRoot, "tokenizer.json");
    const onnxPath = path.join(modelRoot, "onnx", "model_quantized.onnx");
    if (
      !fs.existsSync(tokenizerPath) ||
      !fs.statSync(tokenizerPath).isFile() ||
      !fs.existsSync(onnxPath) ||
      !fs.statSync(onnxPath).isFile()
    ) {
      throw new EmbedderError(
        "EMBEDDER_UNAVAILABLE",
        `Missing ONNX model files under ${modelRoot}.`,
      );
    }

    const tokenizer = await loadTokenizer(modelRoot);
    const session = await ort.InferenceSession.create(onnxPath, {
      intraOpNumThreads: threads,
      interOpNumThreads: threads,
      executionMode: "sequential",
      executionProviders: ["cpu"],
    });

    return new OnnxE5Embedder(ort, tokenizer, session, { dimension, maxTokens });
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
    if (this.session === null) {
      throw new EmbedderError("EMBEDDER_UNAVAILABLE", "ONNX session has been closed.");
    }

    const encodings = texts.map((text) => this.tokenizer.encode(text));
    let maxLen = 0;
    for (const enc of encodings) {
      if (enc.ids.length > maxLen) {
        maxLen = enc.ids.length;
      }
    }
    if (maxLen > this.maxTokens) {
      throw new EmbedderError(
        "ROUTER_CONTEXT",
        `Input length ${maxLen} exceeds the embedding tokenizer limit (${this.maxTokens}).`,
      );
    }

    const batchSize = encodings.length;
    const totalElements = batchSize * maxLen;
    const inputIdsData = new BigInt64Array(totalElements);
    const attentionMaskData = new BigInt64Array(totalElements);

    // Pad sequences to maxLen using pad_id = 1 (<pad>) and attention_mask = 0.
    for (let b = 0; b < batchSize; b++) {
      const enc = encodings[b]!;
      const offset = b * maxLen;
      for (let t = 0; t < maxLen; t++) {
        if (t < enc.ids.length) {
          inputIdsData[offset + t] = BigInt(enc.ids[t]!);
          attentionMaskData[offset + t] = BigInt(enc.attention_mask[t] ?? 1);
        } else {
          inputIdsData[offset + t] = 1n;
          attentionMaskData[offset + t] = 0n;
        }
      }
    }

    const feeds: Record<string, unknown> = {
      input_ids: new this.ort.Tensor("int64", inputIdsData, [batchSize, maxLen]),
      attention_mask: new this.ort.Tensor("int64", attentionMaskData, [batchSize, maxLen]),
    };
    if (this.inputNames.has("token_type_ids")) {
      feeds.token_type_ids = new this.ort.Tensor(
        "int64",
        new BigInt64Array(totalElements),
        [batchSize, maxLen],
      );
    }

    const outputs = await this.session.run(feeds);
    const firstKey = this.session.outputNames?.[0] ?? Object.keys(outputs)[0];
    const lastHidden = firstKey ? outputs[firstKey] : undefined;
    if (
      !lastHidden ||
      lastHidden.dims.length !== 3 ||
      lastHidden.dims[0] !== batchSize ||
      lastHidden.dims[2] !== this._dimension
    ) {
      throw new EmbedderError(
        "ROUTER_VECTOR",
        `Unexpected ONNX output shape ${JSON.stringify(lastHidden?.dims ?? null)}.`,
      );
    }

    const seqLen = lastHidden.dims[1]!;
    const data = lastHidden.data;
    const dim = this._dimension;
    const results: number[][] = [];

    for (let b = 0; b < batchSize; b++) {
      const summed = new Array<number>(dim).fill(0.0);
      let maskCount = 0.0;
      for (let t = 0; t < seqLen; t++) {
        const m = Number(attentionMaskData[b * maxLen + t] ?? 0n);
        if (m === 0) {
          continue;
        }
        maskCount += m;
        const baseIdx = (b * seqLen + t) * dim;
        for (let d = 0; d < dim; d++) {
          summed[d]! += Number(data[baseIdx + d]!) * m;
        }
      }
      const denom = Math.max(1e-9, maskCount);
      const pooled = summed.map((v) => v / denom);
      results.push(unitVector(pooled, dim));
    }

    return results;
  }

  async close(): Promise<void> {
    if (this.session !== null) {
      const s = this.session;
      this.session = null;
      if (typeof s.release === "function") {
        await s.release();
      }
    }
  }
}
