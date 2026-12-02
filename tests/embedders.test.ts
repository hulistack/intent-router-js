import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  ArtifactError,
  CallableEmbedder,
  ConfigError,
  EmbedderError,
  MULTILINGUAL_E5_SMALL_ARTIFACTS,
  OllamaEmbedder,
  OnnxE5Embedder,
  OpenAICompatibleEmbedder,
  createEmbedder,
  provisionModels,
  verifyArtifact,
  verifyModels,
  type EmbedderConfig,
  type ModelArtifact,
} from "../src/index.js";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "intent-router-emb-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("embedders", () => {
  it("normalizes outputs in CallableEmbedder", async () => {
    const emb = new CallableEmbedder(
      (texts) => texts.map(() => [3.0, 4.0]),
      { modelId: "demo", dimension: 2 },
    );
    const vecs = await emb.embed(["a", "b"]);
    expect(vecs).toHaveLength(2);
    expect(vecs[0]![0]).toBeCloseTo(0.6, 6);
    expect(vecs[0]![1]).toBeCloseTo(0.8, 6);
    expect(await emb.embed([])).toEqual([]);
  });

  it("handles OpenAICompatibleEmbedder with mocked fetch and index sorting", async () => {
    const capturedAuth: string[] = [];
    const prevKey = process.env.TEST_OPENAI_KEY;
    process.env.TEST_OPENAI_KEY = "secret-token";

    try {
      const mockFetch: typeof fetch = async (input, init) => {
        expect(String(input)).toBe("https://api.example.com/v1/embeddings");
        const headers = init?.headers as Record<string, string>;
        capturedAuth.push(headers.Authorization ?? "");
        const body = JSON.parse(String(init?.body)) as { model: string };
        expect(body.model).toBe("text-embedding-3-small");

        return new Response(
          JSON.stringify({
            data: [
              { index: 1, embedding: [0.0, 2.0] },
              { index: 0, embedding: [3.0, 4.0] },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      };

      const emb = new OpenAICompatibleEmbedder({
        model: "text-embedding-3-small",
        baseUrl: "https://api.example.com/v1",
        apiKeyEnv: "TEST_OPENAI_KEY",
        dimension: 2,
        fetchFn: mockFetch,
      });

      const vecs = await emb.embed(["first", "second"]);
      expect(capturedAuth).toEqual(["Bearer secret-token"]);
      expect(vecs[0]![0]).toBeCloseTo(0.6, 6);
      expect(vecs[0]![1]).toBeCloseTo(0.8, 6);
      expect(vecs[1]![0]).toBeCloseTo(0.0, 6);
      expect(vecs[1]![1]).toBeCloseTo(1.0, 6);
    } finally {
      if (prevKey === undefined) {
        delete process.env.TEST_OPENAI_KEY;
      } else {
        process.env.TEST_OPENAI_KEY = prevKey;
      }
    }
  });

  it("handles OllamaEmbedder success and HTTP error", async () => {
    const okFetch: typeof fetch = async (input) => {
      expect(String(input)).toBe("http://localhost:11434/api/embed");
      return new Response(JSON.stringify({ embeddings: [[1.0, 0.0]] }), { status: 200 });
    };

    const emb = new OllamaEmbedder({
      model: "nomic-embed-text",
      baseUrl: "http://localhost:11434",
      fetchFn: okFetch,
    });
    expect(await emb.embed(["hello"])).toEqual([[1.0, 0.0]]);

    const errFetch: typeof fetch = async () =>
      new Response(JSON.stringify({ error: "boom" }), { status: 500, statusText: "Server Error" });
    const badEmb = new OllamaEmbedder({ model: "nomic-embed-text", fetchFn: errFetch });

    let caught: unknown;
    try {
      await badEmb.embed(["hello"]);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(EmbedderError);
    expect((caught as EmbedderError).code).toBe("EMBEDDER_HTTP_ERROR");
    expect((caught as EmbedderError).retryable).toBe(true);
  });

  it("verifies artifacts and detects missing or mismatched checksums", () => {
    const tmp = makeTempDir();
    const sample = path.join(tmp, "config.json");
    const content = Buffer.from('{"test": true}', "utf-8");
    fs.writeFileSync(sample, content);
    const expected = crypto.createHash("sha256").update(content).digest("hex");

    verifyArtifact(sample, expected);

    let mismatchErr: unknown;
    try {
      verifyArtifact(sample, "0".repeat(64));
    } catch (err) {
      mismatchErr = err;
    }
    expect(mismatchErr).toBeInstanceOf(ArtifactError);
    expect((mismatchErr as ArtifactError).code).toBe("ARTIFACT_CHECKSUM_MISMATCH");

    let missingErr: unknown;
    try {
      verifyArtifact(path.join(tmp, "does_not_exist.json"), expected);
    } catch (err) {
      missingErr = err;
    }
    expect(missingErr).toBeInstanceOf(ArtifactError);
    expect((missingErr as ArtifactError).code).toBe("ARTIFACT_MISSING");

    let missingModelsErr: unknown;
    try {
      verifyModels(tmp, MULTILINGUAL_E5_SMALL_ARTIFACTS);
    } catch (err) {
      missingModelsErr = err;
    }
    expect(missingModelsErr).toBeInstanceOf(ArtifactError);
    expect((missingModelsErr as ArtifactError).code).toBe("ARTIFACT_MISSING");
  });

  it("provisions and verifies artifacts using fetch", async () => {
    const tmp = makeTempDir();
    const payload = Buffer.from('{"hello":"world"}', "utf-8");
    const sha = crypto.createHash("sha256").update(payload).digest("hex");

    const artifacts: ModelArtifact[] = [
      {
        repo: "test/repo",
        revision: "rev1",
        file: "config.json",
        local: "sub/config.json",
        sha256: sha,
        maxBytes: 1024,
      },
    ];

    const paths = await provisionModels(tmp, {
      artifacts,
      fetchFn: async () => new Response(payload, { status: 200 }),
    });
    expect(paths).toEqual([path.join(tmp, "sub", "config.json")]);
    verifyModels(tmp, artifacts);
  });

  it("validates createEmbedder configuration", async () => {
    const baseCfg: EmbedderConfig = {
      provider: "none",
      model: null,
      model_dir: null,
      base_url: null,
      api_key_env: null,
      dimension: null,
      max_tokens: 512,
      timeout_seconds: 30.0,
      threads: 1,
      verify_checksums: true,
    };

    expect(await createEmbedder({ ...baseCfg, provider: "none" })).toBeNull();
    expect(await createEmbedder({ ...baseCfg, provider: "custom" })).toBeNull();

    await expect(createEmbedder({ ...baseCfg, provider: "onnx" })).rejects.toThrow(ConfigError);
    await expect(createEmbedder({ ...baseCfg, provider: "openai" })).rejects.toThrow(ConfigError);
    await expect(createEmbedder({ ...baseCfg, provider: "ollama" })).rejects.toThrow(ConfigError);
  });

  it("handles missing ONNX dependencies and mocked pooling/context limits", async () => {
    const tmp = makeTempDir();

    // 1. Missing optional dependency raises clean EmbedderError
    await expect(
      OnnxE5Embedder.create(tmp, {
        verifyChecksums: false,
        _loaders: {
          loadOrt: async () => {
            throw new EmbedderError("EMBEDDER_UNAVAILABLE", "No module named onnxruntime-node");
          },
          loadTokenizer: async () => {
            throw new Error("unreachable");
          },
        },
      }),
    ).rejects.toMatchObject({ code: "EMBEDDER_UNAVAILABLE" });

    // 2. Mocked onnxruntime-node and @huggingface/tokenizers verify pooling & context limit
    const modelRoot = path.join(tmp, "multilingual-e5-small");
    fs.mkdirSync(path.join(modelRoot, "onnx"), { recursive: true });
    fs.writeFileSync(path.join(modelRoot, "tokenizer.json"), "{}", "utf-8");
    fs.writeFileSync(path.join(modelRoot, "onnx", "model_quantized.onnx"), Buffer.from("fake"));

    class FakeTensor {
      readonly type: string;
      readonly data: BigInt64Array;
      readonly dims: readonly number[];
      constructor(type: string, data: BigInt64Array, dims: readonly number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
    }

    const emb = await OnnxE5Embedder.create(tmp, {
      verifyChecksums: false,
      dimension: 4,
      maxTokens: 512,
      _loaders: {
        loadOrt: async () => ({
          Tensor: FakeTensor,
          InferenceSession: {
            create: async () => ({
              inputNames: ["input_ids", "attention_mask"],
              outputNames: ["last_hidden_state"],
              run: async (feeds) => {
                const inputIds = feeds.input_ids as FakeTensor;
                const batch = inputIds.dims[0]!;
                // 3 tokens x 4 dims; third token is padded (mask=0)
                const flat = new Float32Array(batch * 3 * 4);
                for (let b = 0; b < batch; b++) {
                  const base = b * 12;
                  flat.set([3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 99.0, 99.0, 99.0, 99.0], base);
                }
                return {
                  last_hidden_state: {
                    data: flat,
                    dims: [batch, 3, 4],
                  },
                };
              },
            }),
          },
        }),
        loadTokenizer: async () => ({
          encode: (text: string) =>
            text.includes("long")
              ? { ids: Array.from({ length: 600 }, (_, i) => i), attention_mask: Array(600).fill(1) }
              : { ids: [1, 2, 3], attention_mask: [1, 1, 0] },
        }),
      },
    });

    const vecs = await emb.embed(["hello"]);
    expect(vecs).toHaveLength(1);
    const expected = [0.6, 0.8, 0.0, 0.0];
    for (let i = 0; i < expected.length; i++) {
      expect(Math.abs(vecs[0]![i]! - expected[i]!)).toBeLessThan(1e-6);
    }

    let ctxErr: unknown;
    try {
      await emb.embed(["too long input"]);
    } catch (err) {
      ctxErr = err;
    }
    expect(ctxErr).toBeInstanceOf(EmbedderError);
    expect((ctxErr as EmbedderError).code).toBe("ROUTER_CONTEXT");
    await emb.close();
  });
});
