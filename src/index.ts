/** Configuration-driven hybrid SQLite RAG intent router for AI agent tool selection. */

export { extractToolName } from "./adapters.js";
export {
  RetrievalMode,
  RouterConfig,
  ToolDefinition,
  embedderConfigSchema,
  exportJsonSchema,
  loadConfig,
  loadConfigDict,
  routerConfigSchema,
  routingConfigSchema,
  storageConfigSchema,
  toolDefinitionSchema,
  type EmbedderConfig,
  type EmbedderConfigInput,
  type RouterConfigInput,
  type RoutingConfig,
  type RoutingConfigInput,
  type StorageConfig,
  type StorageConfigInput,
  type ToolDefinitionInput,
} from "./config.js";
export {
  CallableEmbedder,
  EMBEDDING_REVISION,
  MULTILINGUAL_E5_SMALL_ARTIFACTS,
  OllamaEmbedder,
  OnnxE5Embedder,
  OpenAICompatibleEmbedder,
  createEmbedder,
  provisionModels,
  verifyArtifact,
  verifyModels,
  type CallableEmbedderOptions,
  type Embedder,
  type EmbedderCallback,
  type ModelArtifact,
  type OllamaEmbedderOptions,
  type OnnxE5EmbedderLoaders,
  type OnnxE5EmbedderOptions,
  type OpenAICompatibleEmbedderOptions,
  type ProvisionModelsOptions,
} from "./embedders/index.js";
export {
  ArtifactError,
  ConfigError,
  EmbedderError,
  IntentRouterError,
  RouterNotReadyError,
  StorageError,
  type IntentRouterErrorOptions,
} from "./errors.js";
export {
  RoutingResult,
  type MatchedAnchor,
  type RoutingResultInit,
  type ToolScore,
} from "./models.js";
export {
  IntentRouter,
  type FilterToolsOptions,
  type FromConfigOptions,
  type IntentRouterOptions,
  type RouteOptions,
  type ToolCallable,
} from "./router.js";
export {
  SCHEMA_VERSION,
  SQLiteToolStore,
  buildFtsQuery,
  normalizeText,
  type IndexedAnchor,
  type SQLiteToolStoreOptions,
  type StoredTool,
} from "./storage.js";
export {
  cosineSimilarity,
  packVector,
  unitVector,
  unpackVector,
} from "./vectors.js";
export { VERSION } from "./version.js";
