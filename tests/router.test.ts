import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  CallableEmbedder,
  ConfigError,
  IntentRouter,
  RetrievalMode,
  RouterNotReadyError,
} from "../src/index.js";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "intent-router-router-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function keywordVectorEmbedder(callCounter?: number[]): CallableEmbedder {
  return new CallableEmbedder(
    (texts) => {
      if (callCounter !== undefined) {
        callCounter.push(texts.length);
      }
      return texts.map((raw) => {
        const text = raw.toLowerCase();
        const v0 = [
          "package",
          "shipment",
          "parcel",
          "balík",
          "balik",
          "zásilk",
          "zasilk",
        ].some((w) => text.includes(w))
          ? 1.0
          : 0.05;
        const v1 = [
          "refund",
          "return",
          "damaged",
          "vrácen",
          "vracen",
          "reklamac",
        ].some((w) => text.includes(w))
          ? 1.0
          : 0.05;
        const v2 = ["headphones", "laptop", "catalog", "product", "espresso"].some((w) =>
          text.includes(w),
        )
          ? 1.0
          : 0.05;
        const v3 = ["invoice", "vat", "receipt", "billing"].some((w) => text.includes(w))
          ? 1.0
          : 0.05;
        return [v0, v1, v2, v3];
      });
    },
    { modelId: "test-keyword-4d", dimension: 4 },
  );
}

function sampleConfigDict(storagePath = ":memory:", mode = "hybrid"): Record<string, unknown> {
  return {
    version: "1",
    routing: {
      mode,
      threshold: 0.45,
      max_tools: 2,
      min_tools: 0,
      semantic_weight: 0.7,
      lexical_weight: 0.3,
    },
    storage: { path: storagePath },
    embedder: { provider: mode !== "lexical" ? "custom" : "none" },
    tools: [
      {
        id: "track_shipment",
        description: "Track parcel delivery status and carrier updates",
        tags: ["shipping"],
        anchors: {
          en: ["Track shipment status and package delivery"],
          cs: ["Sledovat stav zásilky a doručení balíku"],
        },
      },
      {
        id: "process_refund",
        description: "Process item returns and refund payouts",
        tags: ["returns"],
        anchors: {
          en: ["Return damaged item and request a refund"],
          cs: ["Chci vrátit zboží a požádat o refundaci"],
        },
      },
      {
        id: "search_product_catalog",
        description: "Search headphones, laptops, and espresso machines",
        tags: ["catalog"],
        anchors: {
          en: ["Find wireless headphones and espresso machines"],
        },
      },
      {
        id: "download_tax_invoice",
        description: "Download PDF tax invoice and billing receipt",
        always_include: false,
        anchors: { en: ["Download billing VAT invoice PDF"] },
      },
    ],
  };
}

describe("IntentRouter", () => {
  it("throws RouterNotReadyError before warm", async () => {
    const router = await IntentRouter.fromDict(sampleConfigDict(), {
      embedder: keywordVectorEmbedder(),
    });
    try {
      expect(router.ready()).toBe(false);
      await expect(router.route("Where is my package?")).rejects.toThrow(RouterNotReadyError);
    } finally {
      await router.close();
    }
  });

  it("supports hybrid, semantic, and lexical modes plus out-of-domain gating", async () => {
    const router = await IntentRouter.fromDict(sampleConfigDict(), {
      embedder: keywordVectorEmbedder(),
    });
    try {
      expect(await router.warm()).toBe(true);
      expect(router.ready()).toBe(true);

      // Hybrid mode selects shipment tracking first
      const resCs = await router.route("Sledovat stav zásilky a doručení balíku");
      expect(resCs.tool_ids[0]).toBe("track_shipment");
      expect(resCs.tools[0]!.semantic_score).not.toBeNull();
      expect(resCs.tools[0]!.lexical_score).not.toBeNull();
      // tool_ids getter should not appear in JSON.stringify output
      const parsedJson = JSON.parse(JSON.stringify(resCs)) as Record<string, unknown>;
      expect("tool_ids" in parsedJson).toBe(false);

      // Semantic-only override
      const resSem = await router.route("I want a refund for a damaged order", {
        mode: RetrievalMode.SEMANTIC,
        threshold: 0.8,
      });
      expect(resSem.tool_ids).toEqual(["process_refund"]);

      // Lexical-only override
      const resLex = await router.route("wireless headphones", {
        mode: "lexical",
        threshold: 0.2,
      });
      expect(resLex.tool_ids).toEqual(["search_product_catalog"]);

      // Out-of-domain query returns []
      const resOod = await router.route("What is the weather forecast for tomorrow?", {
        threshold: 0.65,
      });
      expect(resOod.tool_ids).toEqual([]);
    } finally {
      await router.close();
    }
  });

  it("supports min_tools and always_include", async () => {
    const cfg = sampleConfigDict(":memory:", "lexical") as {
      routing: Record<string, unknown>;
      tools: Array<Record<string, unknown>>;
    };
    cfg.routing.threshold = 0.95;
    cfg.routing.min_tools = 1;
    cfg.routing.max_tools = 2;
    cfg.tools[3]!.always_include = true;

    const router = await IntentRouter.fromDict(cfg);
    try {
      await router.warm();
      const res = await router.route("delivery");
      expect(res.tool_ids).toHaveLength(2);
      expect(res.tool_ids[0]).toBe("track_shipment");
      expect(res.tool_ids).toContain("download_tax_invoice");
      const alwaysItem = res.tools.find((item) => item.tool_id === "download_tax_invoice");
      expect(alwaysItem?.always_included).toBe(true);
    } finally {
      await router.close();
    }
  });

  it("skips re-embedding when persistent SQLite cache matches", async () => {
    const tmp = makeTempDir();
    const dbPath = path.join(tmp, "router_cache.db");
    const calls: number[] = [];

    const router1 = await IntentRouter.fromDict(sampleConfigDict(dbPath), {
      embedder: keywordVectorEmbedder(calls),
    });
    try {
      expect(await router1.warm()).toBe(true);
      expect(calls).toHaveLength(1);
    } finally {
      await router1.close();
    }

    calls.length = 0;
    const router2 = await IntentRouter.fromDict(sampleConfigDict(dbPath), {
      embedder: keywordVectorEmbedder(calls),
    });
    try {
      expect(await router2.warm()).toBe(false);
      expect(calls).toEqual([]);
      const res = await router2.route("Return damaged item for a refund");
      expect(res.tool_ids[0]).toBe("process_refund");
      expect(calls).toHaveLength(1);
    } finally {
      await router2.close();
    }
  });

  it("throws ConfigError in hybrid mode without an embedder", async () => {
    const cfg = sampleConfigDict(":memory:", "hybrid") as {
      embedder: Record<string, unknown>;
    };
    cfg.embedder.provider = "none";
    const router = await IntentRouter.fromDict(cfg);
    try {
      await expect(router.warm()).rejects.toThrow(ConfigError);
    } finally {
      await router.close();
    }
  });

  it("supports callable registration and framework tool filtering", async () => {
    const cfg = sampleConfigDict(":memory:", "lexical") as {
      routing: Record<string, unknown>;
    };
    cfg.routing.threshold = 0.2;

    const router = await IntentRouter.fromDict(cfg, { warm: true });
    try {
      function track_shipment(): string {
        return "tracking";
      }
      function refund_order(): string {
        return "refund";
      }
      router.tool(track_shipment);
      router.tool("process_refund", refund_order);

      const selectedFns = await router.selectCallables("package delivery carrier updates");
      expect(selectedFns).toEqual([track_shipment]);

      // OpenAI format dicts
      const openaiSchemas = [
        { type: "function", function: { name: "search_product_catalog", parameters: {} } },
        { type: "function", function: { name: "process_refund", parameters: {} } },
        { type: "function", function: { name: "track_shipment", parameters: {} } },
      ];
      const filteredOpenai = await router.selectSchemas("damaged item refund", openaiSchemas);
      expect(filteredOpenai.map((s) => s.function.name)).toEqual(["process_refund"]);

      // Anthropic & MCP-like class objects
      class McpTool {
        readonly name: string;
        constructor(name: string) {
          this.name = name;
        }
      }

      const mcpTools = [
        new McpTool("search_product_catalog"),
        new McpTool("track_shipment"),
      ];
      const filteredMcp = await router.filterTools("wireless headphones", mcpTools);
      expect(filteredMcp.map((t) => t.name)).toEqual(["search_product_catalog"]);
    } finally {
      await router.close();
    }
  });

  it("supports empty queries cleanly", async () => {
    const cfg = sampleConfigDict(":memory:", "lexical") as {
      tools: Array<Record<string, unknown>>;
    };
    cfg.tools[3]!.always_include = true;

    const router = await IntentRouter.fromDict(cfg, { warm: true });
    try {
      const res = await router.route("   ");
      expect(res.tool_ids).toEqual(["download_tax_invoice"]);
      expect(res.scores).toHaveLength(4);
    } finally {
      await router.close();
    }
  });
});
