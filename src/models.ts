/** Structured output models returned by IntentRouter. */

import type { RetrievalMode } from "./config.js";

/** Best matching anchor or description for a routed tool. */
export interface MatchedAnchor {
  text: string;
  locale: string;
  kind: string;
  score: number;
}

/** Score breakdown and metadata for a single candidate tool. */
export interface ToolScore {
  tool_id: string;
  name: string;
  description: string;
  score: number;
  semantic_score: number | null;
  lexical_score: number | null;
  selected: boolean;
  always_included: boolean;
  matched_anchor: MatchedAnchor | null;
  tags: string[];
  metadata: Record<string, unknown>;
}

export interface RoutingResultInit {
  query: string;
  mode: RetrievalMode;
  tools?: ToolScore[];
  scores?: ToolScore[];
  cache_key: string;
  latency_ms: number;
}

/** Result returned by IntentRouter.route. */
export class RoutingResult {
  query: string;
  mode: RetrievalMode;
  tools: ToolScore[];
  scores: ToolScore[];
  cache_key: string;
  latency_ms: number;

  constructor(init: RoutingResultInit) {
    this.query = init.query;
    this.mode = init.mode;
    this.tools = init.tools ?? [];
    this.scores = init.scores ?? [];
    this.cache_key = init.cache_key;
    this.latency_ms = init.latency_ms;
  }

  /** Ordered IDs of the selected tools (not serialized to JSON, matching Python @property). */
  get tool_ids(): string[] {
    return this.tools.map((tool) => tool.tool_id);
  }
}
