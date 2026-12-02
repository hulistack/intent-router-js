import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  ConfigError,
  RetrievalMode,
  ToolDefinition,
  exportJsonSchema,
  loadConfig,
  loadConfigDict,
} from "../src/index.js";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "intent-router-config-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("config", () => {
  it("loads yaml, json, and toml and resolves relative paths", () => {
    const tmp = makeTempDir();
    const yamlPath = path.join(tmp, "router.yaml");
    fs.writeFileSync(
      yamlPath,
      `
version: "1"
routing:
  mode: hybrid
  threshold: 0.5
  max_tools: 3
storage:
  path: "data/index.db"
embedder:
  provider: onnx
  model_dir: "models"
tools:
  - id: accounts
    description: Inspect accounts
    anchors:
      en: ["Show accounts"]
      cs: ["Ukaž účty"]
`,
      "utf-8",
    );

    const cfg = loadConfig(yamlPath);
    expect(cfg.routing.mode).toBe(RetrievalMode.HYBRID);
    expect(cfg.storage.path).toBe(path.resolve(tmp, "data", "index.db"));
    expect(cfg.embedder.model_dir).toBe(path.resolve(tmp, "models"));

    const jsonPath = path.join(tmp, "router.json");
    fs.writeFileSync(
      jsonPath,
      JSON.stringify({
        routing: { mode: "lexical" },
        storage: { path: ":memory:" },
        tools: [{ id: "t1", description: "Tool one", anchors: ["one", "one"] }],
      }),
      "utf-8",
    );
    const cfgJson = loadConfig(jsonPath);
    expect(cfgJson.storage.path).toBe(":memory:");
    expect(cfgJson.tools[0]!.iterAnchors({ includeDescription: false })).toEqual([
      ["default", "anchor", "one"],
    ]);

    const tomlPath = path.join(tmp, "router.toml");
    fs.writeFileSync(
      tomlPath,
      `
version = "1"
[routing]
mode = "lexical"

[[tools]]
id = "t_toml"
description = "TOML tool"
anchors = ["alpha", "beta"]
`,
      "utf-8",
    );
    const cfgToml = loadConfig(tomlPath);
    expect(cfgToml.tools[0]!.id).toBe("t_toml");
  });

  it("rejects bad config inputs", () => {
    const tmp = makeTempDir();

    let missingErr: unknown;
    try {
      loadConfig(path.join(tmp, "missing.yaml"));
    } catch (err) {
      missingErr = err;
    }
    expect(missingErr).toBeInstanceOf(ConfigError);
    expect((missingErr as ConfigError).code).toBe("CONFIG_NOT_FOUND");

    const badExt = path.join(tmp, "router.txt");
    fs.writeFileSync(badExt, "{}", "utf-8");
    expect(() => loadConfig(badExt)).toThrow(ConfigError);

    // Duplicate tool IDs
    expect(() =>
      loadConfigDict({
        tools: [
          { id: "dup", description: "First" },
          { id: "dup", description: "Second" },
        ],
      }),
    ).toThrow(ConfigError);

    // min_tools > max_tools
    expect(() =>
      loadConfigDict({
        routing: { min_tools: 4, max_tools: 2 },
        tools: [{ id: "a", description: "Tool A" }],
      }),
    ).toThrow(ConfigError);

    // hybrid weights both zero
    expect(() =>
      loadConfigDict({
        routing: { mode: "hybrid", semantic_weight: 0.0, lexical_weight: 0.0 },
        tools: [{ id: "a", description: "Tool A" }],
      }),
    ).toThrow(ConfigError);

    // invalid threshold
    expect(() =>
      loadConfigDict({
        routing: { threshold: 1.0 },
        tools: [{ id: "a", description: "Tool A" }],
      }),
    ).toThrow(ConfigError);
  });

  it("changes fingerprint on enabled tool or embedder change", () => {
    const base = loadConfigDict({
      tools: [
        { id: "a", description: "Alpha", anchors: ["one"] },
        { id: "b", description: "Beta", enabled: false },
      ],
    });
    const same = loadConfigDict({
      tools: [
        { id: "b", description: "Beta modified", enabled: false },
        { id: "a", description: "Alpha", anchors: ["one"] },
      ],
    });
    expect(base.fingerprint("emb-1")).toBe(same.fingerprint("emb-1"));
    expect(base.fingerprint("emb-1")).not.toBe(base.fingerprint("emb-2"));

    const modified = loadConfigDict({
      tools: [{ id: "a", description: "Alpha", anchors: ["one", "two"] }],
    });
    expect(base.fingerprint("emb-1")).not.toBe(modified.fingerprint("emb-1"));
  });

  it("produces identical SHA-256 fingerprint to intent-router-py on ecommerce_support.yaml", () => {
    const examplePath = path.resolve(__dirname, "..", "examples", "ecommerce_support.yaml");
    const cfg = loadConfig(examplePath);
    expect(cfg.fingerprint()).toBe(
      "50aed19d1fb15625d06f999d441c1124b2fc2064b5c236e37bbc552fdbeedd35",
    );
  });

  it("deduplicates tool anchors and exports JSON Schema", () => {
    const tool = new ToolDefinition({
      id: "find_users",
      description: "Search users",
      anchors: { cs: ["  Najdi uživatele ", "Najdi uživatele", ""], en: ["Find users"] },
    });
    const anchors = tool.iterAnchors({ includeDescription: true });
    expect(anchors).toEqual([
      ["cs", "anchor", "Najdi uživatele"],
      ["en", "anchor", "Find users"],
      ["default", "description", "find_users: Search users"],
    ]);

    const schema = exportJsonSchema() as { title?: string; properties?: Record<string, unknown> };
    expect(schema.title).toBe("RouterConfig");
    expect(schema.properties).toBeDefined();
    expect("tools" in schema.properties!).toBe(true);
  });
});
