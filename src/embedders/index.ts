/** Embedder abstractions, factories, and pinned artifact utilities. */

import type { EmbedderConfig } from "../config.js";
import { ConfigError } from "../errors.js";
import { EMBEDDING_REVISION } from "./artifacts.js";
import type { Embedder } from "./base.js";
import { OllamaEmbedder, OpenAICompatibleEmbedder } from "./http.js";
import { OnnxE5Embedder } from "./onnx.js";

export {
  EMBEDDING_REVISION,
  MULTILINGUAL_E5_SMALL_ARTIFACTS,
  provisionModels,
  verifyArtifact,
  verifyModels,
  type ModelArtifact,
  type ProvisionModelsOptions,
} from "./artifacts.js";
export {
  CallableEmbedder,
  type CallableEmbedderOptions,
  type Embedder,
  type EmbedderCallback,
} from "./base.js";
export {
  OllamaEmbedder,
  OpenAICompatibleEmbedder,
  type OllamaEmbedderOptions,
  type OpenAICompatibleEmbedderOptions,
} from "./http.js";
export {
  OnnxE5Embedder,
  type OnnxE5EmbedderLoaders,
  type OnnxE5EmbedderOptions,
  type OrtModuleLike,
  type OrtSessionLike,
  type OrtTensorLike,
  type TokenizerEncodingLike,
  type TokenizerLike,
} from "./onnx.js";

/** Return the deterministic modelId for an EmbedderConfig without initializing heavy runtimes. */
export function resolveConfiguredModelId(config: EmbedderConfig): string | null {
  if (config.provider === "none" || config.provider === "custom") {
    return null;
  }
  if (config.provider === "onnx") {
    return `onnx:Xenova/multilingual-e5-small@${EMBEDDING_REVISION}`;
  }
  if (config.provider === "openai") {
    if (!config.model) {
      throw new ConfigError("embedder.model is required when embedder.provider is 'openai'.");
    }
    return `openai:${config.model}`;
  }
  if (config.provider === "ollama") {
    if (!config.model) {
      throw new ConfigError("embedder.model is required when embedder.provider is 'ollama'.");
    }
    return `ollama:${config.model}`;
  }
  throw new ConfigError(`Unsupported embedder provider: ${String(config.provider)}`);
}

/** Synchronously instantiate non-ONNX embedders; returns undefined for ONNX (which requires async init). */
export function createSyncEmbedder(config: EmbedderConfig): Embedder | null | undefined {
  if (config.provider === "none" || config.provider === "custom") {
    return null;
  }
  if (config.provider === "onnx") {
    if (!config.model_dir) {
      throw new ConfigError("embedder.model_dir is required when embedder.provider is 'onnx'.");
    }
    return undefined;
  }
  if (config.provider === "openai") {
    if (!config.model) {
      throw new ConfigError("embedder.model is required when embedder.provider is 'openai'.");
    }
    return new OpenAICompatibleEmbedder({
      model: config.model,
      baseUrl: config.base_url ?? "https://api.openai.com/v1",
      apiKeyEnv: config.api_key_env ?? "OPENAI_API_KEY",
      dimension: config.dimension,
      timeoutSeconds: config.timeout_seconds,
    });
  }
  if (config.provider === "ollama") {
    if (!config.model) {
      throw new ConfigError("embedder.model is required when embedder.provider is 'ollama'.");
    }
    return new OllamaEmbedder({
      model: config.model,
      baseUrl: config.base_url ?? "http://127.0.0.1:11434",
      dimension: config.dimension,
      timeoutSeconds: config.timeout_seconds,
    });
  }
  throw new ConfigError(`Unsupported embedder provider: ${String(config.provider)}`);
}

/** Instantiate an Embedder from an EmbedderConfig. */
export async function createEmbedder(config: EmbedderConfig): Promise<Embedder | null> {
  if (config.provider === "none" || config.provider === "custom") {
    return null;
  }

  if (config.provider === "onnx") {
    if (!config.model_dir) {
      throw new ConfigError("embedder.model_dir is required when embedder.provider is 'onnx'.");
    }
    return OnnxE5Embedder.create(config.model_dir, {
      verifyChecksums: config.verify_checksums,
      maxTokens: config.max_tokens,
      threads: config.threads,
      dimension: config.dimension ?? 384,
    });
  }

  if (config.provider === "openai") {
    if (!config.model) {
      throw new ConfigError("embedder.model is required when embedder.provider is 'openai'.");
    }
    return new OpenAICompatibleEmbedder({
      model: config.model,
      baseUrl: config.base_url ?? "https://api.openai.com/v1",
      apiKeyEnv: config.api_key_env ?? "OPENAI_API_KEY",
      dimension: config.dimension,
      timeoutSeconds: config.timeout_seconds,
    });
  }

  if (config.provider === "ollama") {
    if (!config.model) {
      throw new ConfigError("embedder.model is required when embedder.provider is 'ollama'.");
    }
    return new OllamaEmbedder({
      model: config.model,
      baseUrl: config.base_url ?? "http://127.0.0.1:11434",
      dimension: config.dimension,
      timeoutSeconds: config.timeout_seconds,
    });
  }

  throw new ConfigError(`Unsupported embedder provider: ${String(config.provider)}`);
}
