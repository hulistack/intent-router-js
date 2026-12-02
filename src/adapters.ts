/** Framework-agnostic tool name extraction helpers. */

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Extract a tool identifier/name from callables, OpenAI/Anthropic objects, or class instances. */
export function extractToolName(tool: unknown): string {
  if (typeof tool === "string") {
    const name = tool.trim();
    if (name) {
      return name;
    }
    throw new TypeError("Tool string name must not be empty.");
  }

  if (typeof tool === "function") {
    const fnObj = tool as unknown as { name?: unknown; id?: unknown };
    for (const attr of ["name", "id"] as const) {
      const val = fnObj[attr];
      if (typeof val === "string" && val.trim()) {
        return val.trim();
      }
    }
    throw new TypeError("Unsupported tool function: missing non-empty name or id.");
  }

  if (isRecord(tool)) {
    // OpenAI function tool schema: {"type": "function", "function": {"name": "..."}}
    const fnBlock = tool.function;
    if (isRecord(fnBlock)) {
      const fnName = fnBlock.name;
      if (typeof fnName === "string" && fnName.trim()) {
        return fnName.trim();
      }
    }

    // Flat tool schema (Anthropic, MCP JSON, custom object, class instance)
    for (const field of ["name", "id"] as const) {
      const value = tool[field];
      if (typeof value === "string" && value.trim()) {
        return value.trim();
      }
    }

    throw new TypeError(`Could not extract tool name from object keys: [${Object.keys(tool).join(", ")}]`);
  }

  throw new TypeError(
    `Unsupported tool object of type ${tool === null ? "null" : typeof tool}: missing name/id.`,
  );
}
