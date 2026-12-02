import { defineConfig } from "tsup";

export default defineConfig([
  {
    entry: { index: "src/index.ts" },
    format: ["esm", "cjs"],
    dts: true,
    sourcemap: true,
    clean: true,
    platform: "node",
    target: "node22",
    removeNodeProtocol: false,
    external: ["node:sqlite", "onnxruntime-node", "@huggingface/tokenizers"],
  },
  {
    entry: { cli: "src/bin.ts" },
    format: ["esm"],
    dts: false,
    sourcemap: true,
    clean: false,
    platform: "node",
    target: "node22",
    removeNodeProtocol: false,
    banner: {
      js: "#!/usr/bin/env node",
    },
    external: ["node:sqlite", "onnxruntime-node", "@huggingface/tokenizers"],
  },
]);
