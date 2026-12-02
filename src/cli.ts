/** Command-line interface for intent-router-js. */

import { parseArgs } from "node:util";
import { RetrievalMode, exportJsonSchema, loadConfig } from "./config.js";
import { provisionModels, verifyModels } from "./embedders/index.js";
import { IntentRouterError } from "./errors.js";
import { IntentRouter } from "./router.js";

export interface CliIo {
  stdout: (line: string) => void;
  stderr: (line: string) => void;
}

const DEFAULT_IO: CliIo = {
  stdout: (line: string) => console.log(line),
  stderr: (line: string) => console.error(line),
};

const HELP_TEXT = `Usage: intent-router <command> [options]

Configuration-driven hybrid SQLite RAG intent router CLI.

Commands:
  validate <config>            Validate a router configuration file.
  index <config> [--force]     Build or sync the SQLite RAG tool index.
  route <config> <query>       Route a query against a configured router.
  schema                       Export the JSON Schema for RouterConfig.
  provision-models [--dir DIR] Download and verify pinned ONNX artifacts.
  verify-models [--dir DIR]    Verify SHA-256 checksums for pinned ONNX artifacts.
`;

function parseRetrievalModeFlag(raw: string): RetrievalMode {
  if (
    raw === RetrievalMode.HYBRID ||
    raw === RetrievalMode.SEMANTIC ||
    raw === RetrievalMode.LEXICAL
  ) {
    return raw;
  }
  throw new Error(
    `Invalid --mode '${raw}'. Expected one of: hybrid, semantic, lexical.`,
  );
}

/** Entry point for the intent-router CLI. Returns numeric exit code. */
export async function runCli(
  argv: readonly string[] = process.argv.slice(2),
  io: CliIo = DEFAULT_IO,
): Promise<number> {
  if (argv.length === 0 || argv[0] === "-h" || argv[0] === "--help") {
    io.stdout(HELP_TEXT.trimEnd());
    return argv.length === 0 ? 1 : 0;
  }

  const [command, ...rest] = argv;

  try {
    if (command === "validate") {
      const parsed = parseArgs({
        args: [...rest],
        allowPositionals: true,
        strict: true,
        options: {
          help: { type: "boolean", short: "h" },
        },
      });
      if (parsed.values.help) {
        io.stdout("Usage: intent-router validate <config>");
        return 0;
      }
      const configPath = parsed.positionals[0];
      if (!configPath || parsed.positionals.length !== 1) {
        io.stderr("Usage: intent-router validate <config>");
        return 1;
      }

      const config = loadConfig(configPath);
      const enabled = config.enabledTools();
      io.stdout(
        `Valid configuration: ${enabled.length} enabled tools ` +
          `(${config.tools.length} total), mode=${config.routing.mode}, ` +
          `fingerprint=${config.fingerprint().slice(0, 12)}`,
      );
      return 0;
    }

    if (command === "index") {
      const parsed = parseArgs({
        args: [...rest],
        allowPositionals: true,
        strict: true,
        options: {
          force: { type: "boolean", default: false },
          help: { type: "boolean", short: "h" },
        },
      });
      if (parsed.values.help) {
        io.stdout("Usage: intent-router index <config> [--force]");
        return 0;
      }
      const configPath = parsed.positionals[0];
      if (!configPath || parsed.positionals.length !== 1) {
        io.stderr("Usage: intent-router index <config> [--force]");
        return 1;
      }

      const router = await IntentRouter.fromConfig(configPath);
      try {
        const rebuilt = await router.warm({ force: Boolean(parsed.values.force) });
        const status = rebuilt ? "re-indexed" : "cache-hit";
        io.stdout(
          `Index ready (${status}): storage=${router.store.path}, ` +
            `cache_key=${router.cacheKey.slice(0, 12)}`,
        );
      } finally {
        await router.close();
      }
      return 0;
    }

    if (command === "route") {
      const parsed = parseArgs({
        args: [...rest],
        allowPositionals: true,
        strict: true,
        options: {
          "top-k": { type: "string" },
          threshold: { type: "string" },
          mode: { type: "string" },
          tags: { type: "string" },
          locale: { type: "string" },
          json: { type: "boolean", default: false },
          help: { type: "boolean", short: "h" },
        },
      });
      if (parsed.values.help) {
        io.stdout(
          "Usage: intent-router route <config> <query> [--top-k N] [--threshold F] [--mode M] [--tags t1,t2] [--locale L] [--json]",
        );
        return 0;
      }
      const configPath = parsed.positionals[0];
      const query = parsed.positionals[1];
      if (!configPath || query === undefined || parsed.positionals.length !== 2) {
        io.stderr(
          "Usage: intent-router route <config> <query> [--top-k N] [--threshold F] [--mode M] [--tags t1,t2] [--locale L] [--json]",
        );
        return 1;
      }

      const topK =
        parsed.values["top-k"] !== undefined ? Number.parseInt(parsed.values["top-k"], 10) : undefined;
      if (topK !== undefined && Number.isNaN(topK)) {
        io.stderr("Error: --top-k must be an integer.");
        return 1;
      }

      const threshold =
        parsed.values.threshold !== undefined ? Number.parseFloat(parsed.values.threshold) : undefined;
      if (threshold !== undefined && Number.isNaN(threshold)) {
        io.stderr("Error: --threshold must be a number.");
        return 1;
      }

      const mode =
        parsed.values.mode !== undefined ? parseRetrievalModeFlag(parsed.values.mode) : undefined;
      const tags = parsed.values.tags
        ? parsed.values.tags
            .split(",")
            .map((t) => t.trim())
            .filter(Boolean)
        : undefined;

      const config = loadConfig(configPath);
      if (mode !== undefined) {
        config.routing.mode = mode;
        if (config.routing.mode === RetrievalMode.LEXICAL) {
          config.embedder.provider = "none";
        }
      }

      const router = new IntentRouter(config);
      let result;
      try {
        await router.warm();
        result = await router.route(query, {
          topK,
          threshold,
          mode,
          tags,
          locale: parsed.values.locale,
        });
      } finally {
        await router.close();
      }

      if (parsed.values.json) {
        io.stdout(JSON.stringify(result, null, 2));
      } else {
        if (result.tools.length === 0) {
          io.stdout("No tools matched threshold.");
        }
        result.tools.forEach((tool, idx) => {
          const flag = tool.always_included ? " [always]" : "";
          io.stdout(`${idx + 1}. ${tool.tool_id} (score=${tool.score.toFixed(4)})${flag}`);
        });
      }
      return 0;
    }

    if (command === "schema") {
      io.stdout(JSON.stringify(exportJsonSchema(), null, 2));
      return 0;
    }

    if (command === "provision-models") {
      const parsed = parseArgs({
        args: [...rest],
        allowPositionals: true,
        strict: true,
        options: {
          dir: { type: "string", default: "./models" },
          help: { type: "boolean", short: "h" },
        },
      });
      if (parsed.values.help) {
        io.stdout("Usage: intent-router provision-models [--dir ./models]");
        return 0;
      }
      const dir = parsed.values.dir ?? "./models";
      const paths = await provisionModels(dir);
      io.stdout(`Provisioned and verified ${paths.length} artifacts in ${dir}.`);
      return 0;
    }

    if (command === "verify-models") {
      const parsed = parseArgs({
        args: [...rest],
        allowPositionals: true,
        strict: true,
        options: {
          dir: { type: "string", default: "./models" },
          help: { type: "boolean", short: "h" },
        },
      });
      if (parsed.values.help) {
        io.stdout("Usage: intent-router verify-models [--dir ./models]");
        return 0;
      }
      const dir = parsed.values.dir ?? "./models";
      verifyModels(dir);
      io.stdout(`All pinned model checksums match in ${dir}.`);
      return 0;
    }

    io.stderr(`Unknown command '${command}'. Run 'intent-router --help' for usage.`);
    return 1;
  } catch (err) {
    if (err instanceof IntentRouterError) {
      io.stderr(`Error: ${err.toString()}`);
      return 2;
    }
    io.stderr(`Error: ${err instanceof Error ? err.message : String(err)}`);
    return 1;
  }
}
