import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { runCli } from "../src/cli.js";

const EXAMPLE_CONFIG = path.resolve(__dirname, "..", "examples", "ecommerce_support.yaml");
const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "intent-router-cli-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function createIoCapture() {
  const out: string[] = [];
  const err: string[] = [];
  return {
    io: {
      stdout: (line: string) => out.push(line),
      stderr: (line: string) => err.push(line),
    },
    readOut: () => out.join("\n"),
    readErr: () => err.join("\n"),
  };
}

describe("cli", () => {
  it("supports validate and schema commands", async () => {
    const cap1 = createIoCapture();
    const rc = await runCli(["validate", EXAMPLE_CONFIG], cap1.io);
    expect(rc).toBe(0);
    expect(cap1.readOut()).toContain("Valid configuration: 8 enabled tools");
    expect(cap1.readOut()).toContain("fingerprint=50aed19d1fb1");

    const cap2 = createIoCapture();
    const rcSchema = await runCli(["schema"], cap2.io);
    expect(rcSchema).toBe(0);
    const schema = JSON.parse(cap2.readOut()) as { title?: string };
    expect(schema.title).toBe("RouterConfig");
  });

  it("supports index cache-hit and route --json commands", async () => {
    const tmp = makeTempDir();
    const cfgCopy = path.join(tmp, "router.yaml");
    const raw = fs
      .readFileSync(EXAMPLE_CONFIG, "utf-8")
      .replace('path: ":memory:"', 'path: "index.db"');
    fs.writeFileSync(cfgCopy, raw, "utf-8");

    const cap1 = createIoCapture();
    expect(await runCli(["index", cfgCopy], cap1.io)).toBe(0);
    expect(cap1.readOut()).toContain("re-indexed");

    const cap2 = createIoCapture();
    expect(await runCli(["index", cfgCopy], cap2.io)).toBe(0);
    expect(cap2.readOut()).toContain("cache-hit");

    const cap3 = createIoCapture();
    expect(
      await runCli(
        [
          "route",
          cfgCopy,
          "Sledovat stav zasilky a doruceni baliku",
          "--mode",
          "lexical",
          "--json",
        ],
        cap3.io,
      ),
    ).toBe(0);

    const payload = JSON.parse(cap3.readOut()) as {
      tools: Array<{ tool_id: string }>;
    };
    expect(payload.tools[0]!.tool_id).toBe("track_shipment");
  });
});
