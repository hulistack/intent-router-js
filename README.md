# intent-router-js

Configuration-driven hybrid SQLite RAG intent router for AI agent tool selection.

`intent-router-js` is the TypeScript/Node.js port of [`intent-router-py`](https://github.com/hulistack/intent-router-py). It lets you declare your agent's tools and intent anchors in a single config file, index them into a portable SQLite database (combining `float32` embedding BLOBs with SQLite FTS5 BM25), and dynamically select only the most relevant tools for each user query.

Config files (`tools.yaml` / `.json` / `.toml`), JSON outputs, SQLite `.db` files, and SHA-256 cache fingerprints are 100% compatible with `intent-router-py`.

## Features

- **Declarative Configuration**: Define tools, multilingual intent anchors (`en`, `cs`, etc.), tags, `always_include` rules, and retrieval thresholds in YAML, JSON, or TOML validated with Zod v4.
- **Hybrid SQLite RAG**: Combines cosine similarity over `float32` embedding BLOBs with SQLite FTS5 BM25 (`unicode61 remove_diacritics 2`) via Node's built-in `node:sqlite` in WAL mode with zero external vector database services.
- **Fingerprint-Cached Indexing**: Computes a SHA-256 config + embedder fingerprint so persistent SQLite databases skip redundant re-embedding on startup.
- **Pluggable Embedders**:
  - **Local ONNX** (optional peer deps `onnxruntime-node` + `@huggingface/tokenizers`): Offline CPU `Xenova/multilingual-e5-small` (384d, pinned HuggingFace revision with SHA-256 checksum verification).
  - **HTTP**: Built-in `fetch` OpenAI-compatible (`/embeddings`) and Ollama (`/api/embed`) endpoints.
  - **Custom**: Wrap any JS/TS embedding function with `CallableEmbedder` or implement the `Embedder` interface.
  - **Pure lexical mode (`mode: lexical`)**: Works out of the box with zero embedding models or optional dependencies.
- **Framework-Agnostic Integration**: Bind functions with `router.tool(...)` or filter existing OpenAI, Anthropic, or MCP tool lists via `router.filterTools(...)` / `router.selectSchemas(...)`.
- **Dual ESM + CJS & CLI**: Ships full TypeScript declarations, ESM & CommonJS bundles, and the `intent-router` CLI binary.

## Requirements

- **Node.js `>=22.5.0`** (uses built-in `node:sqlite` and `fetch`).
- Optional peer dependencies for local CPU ONNX inference: `onnxruntime-node` and `@huggingface/tokenizers`.

## Installation

```bash
# Core library (YAML/JSON/TOML config + SQLite FTS5 + HTTP & custom embedders)
npm install intent-router-js

# Optional: local CPU ONNX multilingual-e5-small support
npm install onnxruntime-node @huggingface/tokenizers
```

## Quickstart

### 1. Define `tools.yaml`

```yaml
version: "1"

routing:
  mode: hybrid          # hybrid | semantic | lexical
  threshold: 0.45
  max_tools: 4
  semantic_weight: 0.7
  lexical_weight: 0.3

storage:
  path: "./router_index.db"

embedder:
  provider: onnx        # onnx | openai | ollama | none | custom
  model_dir: "./models"

tools:
  - id: track_shipment
    description: Track parcel delivery status, carrier updates, and estimated arrival dates.
    tags: [orders, shipping]
    anchors:
      en:
        - "Where is my package right now?"
        - "Track shipment status and estimated delivery date for my order."
      cs:
        - "Kde se právě nachází můj balík?"

  - id: process_refund
    description: Initiate item returns, return labels, and check refund payout status.
    tags: [orders, returns]
    anchors:
      en:
        - "I want to return an item and get a refund."
```

### 2. Route queries in TypeScript / Node.js

```ts
import { IntentRouter } from "intent-router-js";

const router = await IntentRouter.fromConfig("tools.yaml");
try {
  await router.warm(); // Syncs SQLite RAG index; no-op on subsequent runs when config is unchanged

  const result = await router.route("Kde se právě nachází můj balík?");
  console.log(result.tool_ids); // ['track_shipment']
  for (const match of result.tools) {
    console.log(match.tool_id, match.score, match.matched_anchor);
  }
} finally {
  await router.close();
}
```

### 3. Filter callables or LLM tool schemas

```ts
router.tool("track_shipment", async (orderId: string) => ({ orderId, status: "in_transit" }));

// Callable selection
const callables = await router.selectCallables("Where is my package?");

// OpenAI / Anthropic / MCP tool schema filtering
const selectedOpenaiTools = await router.selectSchemas("Where is my package?", openaiTools);
const selectedMcpTools = await router.filterTools("Where is my package?", mcpTools);
```

## CLI Usage

```bash
# Validate config
npx intent-router validate examples/ecommerce_support.yaml

# Build or verify persistent SQLite index
npx intent-router index examples/ecommerce_support.yaml

# Route a query
npx intent-router route examples/ecommerce_support.yaml \
  "Kde se právě nachází můj balík?" --mode lexical --json

# Export JSON Schema for RouterConfig (for editor autocomplete & CI)
npx intent-router schema > router-config.schema.json

# Download and SHA-256 verify pinned multilingual-e5-small ONNX artifacts
npx intent-router provision-models --dir ./models
npx intent-router verify-models --dir ./models
```

## SQLite RAG Architecture

`SQLiteToolStore` maintains four structures inside one `.db` file:

1. `router_meta`: Stores `schema_version`, SHA-256 `fingerprint`, `embedder_id`, `dimension`, and `synced_at`.
2. `tools`: Canonical tool definitions, tags, `always_include` flag, and JSON metadata.
3. `tool_anchors`: Each anchor utterance and tool description alongside its little-endian `float32` L2-normalized vector `BLOB`.
4. `tool_anchors_fts`: SQLite FTS5 virtual table using `unicode61 remove_diacritics 2` for diacritic-insensitive BM25 lexical scoring across anchor text and tags.

During `route()`, candidates are filtered by optional `tags` / `allowedTools`, scored via cosine similarity and/or FTS5 BM25, combined with `semantic_weight` and `lexical_weight`, and gated by `threshold`, `min_tools`, `max_tools`, and `always_include`.

## Development

```bash
npm install
npm run typecheck
npm test
npm run build
```

## License

MIT — see [LICENSE](./LICENSE).
