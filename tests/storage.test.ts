import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import {
  SQLiteToolStore,
  StorageError,
  ToolDefinition,
  buildFtsQuery,
  normalizeText,
  unitVector,
  type IndexedAnchor,
} from "../src/index.js";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "intent-router-storage-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("storage", () => {
  it("normalizes text and sanitizes FTS queries", () => {
    expect(normalizeText("  Zpožděná   ZÁSILKA  ")).toBe("zpozdena zasilka");
    const [ftsExpr, tokens] = buildFtsQuery('Track "P1" OR NOT (order-package) * test?');
    expect(ftsExpr).toContain('"Track"');
    expect(ftsExpr).toContain('"OR"');
    expect(ftsExpr).toContain('"NOT"');
    expect(tokens).toEqual(new Set(["track", "p1", "or", "not", "order", "package", "test"]));
  });

  it("supports persistent SQLite WAL, FTS5 diacritics, semantic search, and filtering", () => {
    const tmp = makeTempDir();
    const dbFile = path.join(tmp, "rag", "tools.db");
    const store = new SQLiteToolStore(dbFile, { walMode: true });

    try {
      const tools = [
        new ToolDefinition({
          id: "track_shipment",
          description: "Track parcel delivery and courier status",
          tags: ["shipping", "orders"],
        }),
        new ToolDefinition({
          id: "process_refund",
          description: "Process product returns and refunds",
          tags: ["billing", "returns"],
        }),
        new ToolDefinition({
          id: "check_store_inventory",
          description: "Check retail store stock for pickup",
          tags: ["retail"],
        }),
      ];

      const anchors: IndexedAnchor[] = [
        {
          tool_id: "track_shipment",
          locale: "cs",
          kind: "anchor",
          text: "Sledovat stav zásilky a doručení balíku",
          embedding: unitVector([1.0, 0.0, 0.0]),
        },
        {
          tool_id: "process_refund",
          locale: "en",
          kind: "anchor",
          text: "Return damaged item and request a refund",
          embedding: unitVector([0.0, 1.0, 0.0]),
        },
        {
          tool_id: "check_store_inventory",
          locale: "en",
          kind: "anchor",
          text: "Check store stock availability",
          embedding: unitVector([0.0, 0.0, 1.0]),
        },
      ];

      store.sync(tools, anchors, {
        fingerprint: "fp-1",
        embedderId: "test-emb",
        dimension: 3,
      });

      expect(store.isSynced("fp-1")).toBe(true);
      expect(store.isSynced("fp-2")).toBe(false);
      const meta = store.getMeta();
      expect(meta.embedder_id).toBe("test-emb");
      expect(meta.dimension).toBe("3");

      // Tag and allowed_tools filtering
      const shippingTools = store.loadTools({ tags: ["shipping"] });
      expect(shippingTools.map((t) => t.id)).toEqual(["track_shipment"]);

      const subset = store.loadTools({
        allowedTools: ["process_refund", "check_store_inventory"],
      });
      expect(new Set(subset.map((t) => t.id))).toEqual(
        new Set(["process_refund", "check_store_inventory"]),
      );

      // Czech diacritic-insensitive FTS5 query + operator safety
      const lexHits = store.searchLexical(
        'zasilky doruceni OR "baliku" NOT (bad-query*)',
        {
          candidateToolIds: new Set([
            "track_shipment",
            "process_refund",
            "check_store_inventory",
          ]),
        },
      );
      expect(lexHits.has("track_shipment")).toBe(true);
      expect(lexHits.get("track_shipment")![0]).toBeGreaterThan(0.0);

      // Semantic query
      const semHits = store.searchSemantic(unitVector([0.05, 0.99, 0.0]), {
        candidateToolIds: new Set([
          "track_shipment",
          "process_refund",
          "check_store_inventory",
        ]),
      });
      expect(semHits.get("process_refund")![0]).toBeGreaterThan(
        semHits.get("track_shipment")![0],
      );
    } finally {
      store.close();
    }

    // Verify schema version persisted on disk
    const rawConn = new DatabaseSync(dbFile);
    try {
      const row = rawConn.prepare("PRAGMA user_version").get() as Record<string, unknown>;
      expect(Number(Object.values(row)[0])).toBe(1);
    } finally {
      rawConn.close();
    }
  });

  it("errors when semantic search is called without embeddings", () => {
    const store = new SQLiteToolStore(":memory:");
    try {
      const tools = [new ToolDefinition({ id: "t1", description: "Test tool" })];
      const anchors: IndexedAnchor[] = [
        {
          tool_id: "t1",
          locale: "default",
          kind: "anchor",
          text: "hello",
          embedding: null,
        },
      ];
      store.sync(tools, anchors, {
        fingerprint: "fp",
        embedderId: null,
        dimension: null,
      });

      let caught: unknown;
      try {
        store.searchSemantic([1.0, 0.0], { candidateToolIds: new Set(["t1"]) });
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(StorageError);
      expect((caught as StorageError).code).toBe("STORAGE_NO_EMBEDDINGS");
    } finally {
      store.close();
    }
  });
});

