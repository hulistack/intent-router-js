/** Hybrid SQLite RAG storage combining float32 vector BLOBs and FTS5 BM25. */

import fs from "node:fs";
import path from "node:path";
import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import { expandUserPath, type ToolDefinition } from "./config.js";
import { StorageError } from "./errors.js";
import type { MatchedAnchor } from "./models.js";
import { cosineSimilarity, packVector, unpackVector } from "./vectors.js";

export const SCHEMA_VERSION = 1;
const WORD_RE = /[\p{L}\p{M}\p{N}]+/gu;

/** Strip combining diacritics, lowercase, and collapse whitespace. */
export function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{M}+/gu, "")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenizeNormalized(text: string): Set<string> {
  const matches = text.match(WORD_RE) ?? [];
  const result = new Set<string>();
  for (const tok of matches) {
    const norm = normalizeText(tok);
    if (norm) {
      result.add(norm);
    }
  }
  return result;
}

/** Build a safe SQLite FTS5 MATCH expression and normalized token set. */
export function buildFtsQuery(query: string): [string, Set<string>] {
  const rawTokens = query.match(WORD_RE) ?? [];
  const uniqueTokens: string[] = [];
  const seenLower = new Set<string>();
  const normalizedTokens = new Set<string>();

  for (const token of rawTokens) {
    const norm = normalizeText(token);
    if (!norm) {
      continue;
    }
    normalizedTokens.add(norm);
    if (!seenLower.has(norm)) {
      seenLower.add(norm);
      const escaped = token.replaceAll('"', '""');
      uniqueTokens.push(`"${escaped}"`);
    }
  }

  return [uniqueTokens.join(" OR "), normalizedTokens];
}

/** Anchor record prepared for SQLite persistence. */
export interface IndexedAnchor {
  tool_id: string;
  locale: string;
  kind: string;
  text: string;
  embedding?: readonly number[] | null;
}

/** Tool metadata retrieved from SQLite. */
export interface StoredTool {
  id: string;
  name: string;
  description: string;
  tags: readonly string[];
  always_include: boolean;
  metadata: Record<string, unknown>;
}

export interface SQLiteToolStoreOptions {
  walMode?: boolean;
}

/** SQLite store for tool definitions, vector BLOBs, and FTS5 index. */
export class SQLiteToolStore {
  private readonly _path: string;
  private readonly db: DatabaseSync;
  private closed = false;

  constructor(dbPath = ":memory:", options: SQLiteToolStoreOptions = {}) {
    const walMode = options.walMode ?? true;
    let resolvedPath = dbPath;

    if (resolvedPath !== ":memory:") {
      const expanded = expandUserPath(resolvedPath);
      fs.mkdirSync(path.dirname(expanded), { recursive: true });
      resolvedPath = expanded;
    }
    this._path = resolvedPath;

    try {
      this.db = new DatabaseSync(this._path);
      this.db.exec("PRAGMA foreign_keys = ON");
      if (walMode && this._path !== ":memory:") {
        this.db.exec("PRAGMA journal_mode = WAL");
      }
      this.ensureSchema();
    } catch (err) {
      throw new StorageError("STORAGE_INIT_FAILED", `Failed to initialize SQLite store: ${String(err)}`, {
        cause: err,
      });
    }
  }

  get path(): string {
    return this._path;
  }

  private runInTransaction(fn: () => void): void {
    this.db.exec("BEGIN");
    try {
      fn();
      this.db.exec("COMMIT");
    } catch (err) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback failure when already rolled back.
      }
      throw err;
    }
  }

  private ensureSchema(): void {
    this.runInTransaction(() => {
      const versionRow = this.db.prepare("PRAGMA user_version").get() as
        | Record<string, unknown>
        | undefined;
      const currentVersion = versionRow ? Number(Object.values(versionRow)[0] ?? 0) : 0;

      if (currentVersion !== 0 && currentVersion !== SCHEMA_VERSION) {
        // Reset stale schema version cleanly so re-syncing rebuilds the index.
        this.db.exec(`
          DROP TABLE IF EXISTS tool_anchors_fts;
          DROP TABLE IF EXISTS tool_anchors;
          DROP TABLE IF EXISTS tools;
          DROP TABLE IF EXISTS router_meta;
        `);
      }

      this.db.exec(`
        CREATE TABLE IF NOT EXISTS router_meta (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tools (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          description TEXT NOT NULL,
          tags_json TEXT NOT NULL,
          always_include INTEGER NOT NULL,
          metadata_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tool_anchors (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          tool_id TEXT NOT NULL REFERENCES tools(id) ON DELETE CASCADE,
          locale TEXT NOT NULL,
          kind TEXT NOT NULL,
          text TEXT NOT NULL,
          normalized_text TEXT NOT NULL,
          embedding BLOB
        );
        CREATE INDEX IF NOT EXISTS idx_tool_anchors_tool_id
          ON tool_anchors(tool_id);
        CREATE VIRTUAL TABLE IF NOT EXISTS tool_anchors_fts USING fts5(
          tool_id UNINDEXED,
          anchor_id UNINDEXED,
          locale UNINDEXED,
          kind UNINDEXED,
          text,
          tags,
          tokenize='unicode61 remove_diacritics 2'
        );
      `);
      this.db.exec(`PRAGMA user_version = ${SCHEMA_VERSION}`);
    });
  }

  /** Return all key-value pairs stored in router_meta. */
  getMeta(): Record<string, string> {
    const rows = this.db.prepare("SELECT key, value FROM router_meta").all() as Array<{
      key: unknown;
      value: unknown;
    }>;
    const meta: Record<string, string> = {};
    for (const row of rows) {
      meta[String(row.key)] = String(row.value);
    }
    return meta;
  }

  /** Return true if the database already matches fingerprint and contains tools. */
  isSynced(fingerprint: string): boolean {
    const meta = this.getMeta();
    if (meta.fingerprint !== fingerprint) {
      return false;
    }
    const countRow = this.db.prepare("SELECT COUNT(*) AS cnt FROM tools").get() as
      | { cnt: unknown }
      | undefined;
    return Boolean(countRow && Number(countRow.cnt) > 0);
  }

  /** Atomically replace stored tools, anchors, embeddings, and FTS5 index. */
  sync(
    tools: readonly ToolDefinition[],
    anchors: readonly IndexedAnchor[],
    options: {
      fingerprint: string;
      embedderId: string | null;
      dimension: number | null;
    },
  ): void {
    const toolTagsMap = new Map<string, string>();
    for (const tool of tools) {
      toolTagsMap.set(tool.id, tool.tags.join(" "));
    }
    const syncedAt = new Date().toISOString();

    this.runInTransaction(() => {
      this.db.exec("DELETE FROM tool_anchors_fts");
      this.db.exec("DELETE FROM tool_anchors");
      this.db.exec("DELETE FROM tools");
      this.db.exec("DELETE FROM router_meta");

      const insertToolStmt = this.db.prepare(`
        INSERT INTO tools (id, name, description, tags_json, always_include, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?)
      `);
      for (const tool of tools) {
        insertToolStmt.run(
          tool.id,
          tool.displayName,
          tool.description,
          JSON.stringify(tool.tags),
          tool.always_include ? 1 : 0,
          JSON.stringify(tool.metadata),
        );
      }

      const insertAnchorStmt = this.db.prepare(`
        INSERT INTO tool_anchors (tool_id, locale, kind, text, normalized_text, embedding)
        VALUES (?, ?, ?, ?, ?, ?)
      `);
      const insertFtsStmt = this.db.prepare(`
        INSERT INTO tool_anchors_fts (tool_id, anchor_id, locale, kind, text, tags)
        VALUES (?, ?, ?, ?, ?, ?)
      `);

      for (const anchor of anchors) {
        const blob =
          anchor.embedding !== undefined && anchor.embedding !== null
            ? packVector(anchor.embedding)
            : null;
        const result = insertAnchorStmt.run(
          anchor.tool_id,
          anchor.locale,
          anchor.kind,
          anchor.text,
          normalizeText(anchor.text),
          blob,
        );
        const anchorId = Number(result.lastInsertRowid);
        insertFtsStmt.run(
          anchor.tool_id,
          anchorId,
          anchor.locale,
          anchor.kind,
          anchor.text,
          toolTagsMap.get(anchor.tool_id) ?? "",
        );
      }

      const insertMetaStmt = this.db.prepare("INSERT INTO router_meta (key, value) VALUES (?, ?)");
      const metaEntries: [string, string][] = [
        ["schema_version", String(SCHEMA_VERSION)],
        ["fingerprint", options.fingerprint],
        ["embedder_id", options.embedderId ?? ""],
        ["dimension", options.dimension !== null ? String(options.dimension) : ""],
        ["synced_at", syncedAt],
      ];
      for (const [key, value] of metaEntries) {
        insertMetaStmt.run(key, value);
      }
    });
  }

  /** Load candidate tools filtered optionally by tags and allowed tool IDs. */
  loadTools(options: {
    tags?: readonly string[] | null;
    allowedTools?: readonly string[] | null;
  } = {}): StoredTool[] {
    const tagFilter =
      options.tags !== undefined && options.tags !== null
        ? new Set(options.tags.map((t) => t.trim()).filter(Boolean))
        : null;
    const allowedFilter =
      options.allowedTools !== undefined && options.allowedTools !== null
        ? new Set(options.allowedTools)
        : null;

    const rows = this.db
      .prepare("SELECT id, name, description, tags_json, always_include, metadata_json FROM tools")
      .all() as Array<{
      id: unknown;
      name: unknown;
      description: unknown;
      tags_json: unknown;
      always_include: unknown;
      metadata_json: unknown;
    }>;

    const results: StoredTool[] = [];
    for (const row of rows) {
      const toolId = String(row.id);
      if (allowedFilter !== null && !allowedFilter.has(toolId)) {
        continue;
      }
      const parsedTags = (JSON.parse(String(row.tags_json)) as unknown[]).map((item) =>
        String(item),
      );
      if (tagFilter !== null && !parsedTags.some((t) => tagFilter.has(t))) {
        continue;
      }
      results.push({
        id: toolId,
        name: String(row.name),
        description: String(row.description),
        tags: parsedTags,
        always_include: Boolean(row.always_include),
        metadata: JSON.parse(String(row.metadata_json)) as Record<string, unknown>,
      });
    }
    return results;
  }

  /** Score candidate tools by maximum cosine similarity across stored anchor BLOBs. */
  searchSemantic(
    queryVector: readonly number[],
    options: {
      candidateToolIds: ReadonlySet<string>;
      locale?: string | null;
    },
  ): Map<string, [number, MatchedAnchor]> {
    if (options.candidateToolIds.size === 0) {
      return new Map();
    }

    const sortedIds = Array.from(options.candidateToolIds).sort((a, b) =>
      a < b ? -1 : a > b ? 1 : 0,
    );
    const placeholders = sortedIds.map(() => "?").join(",");
    const params: SQLInputValue[] = [...sortedIds];
    let sql =
      `SELECT tool_id, locale, kind, text, embedding ` +
      `FROM tool_anchors WHERE tool_id IN (${placeholders})`;
    if (options.locale !== undefined && options.locale !== null) {
      sql += " AND (locale = ? OR locale = 'default')";
      params.push(options.locale);
    }

    const rows = this.db.prepare(sql).all(...params) as Array<{
      tool_id: unknown;
      locale: unknown;
      kind: unknown;
      text: unknown;
      embedding: Uint8Array | null;
    }>;

    if (rows.length === 0) {
      return new Map();
    }

    const best = new Map<string, [number, MatchedAnchor]>();
    let missingEmbeddings = 0;

    for (const row of rows) {
      const blob = row.embedding;
      if (blob === null || blob === undefined) {
        missingEmbeddings += 1;
        continue;
      }
      const anchorVec = unpackVector(blob);
      const score = cosineSimilarity(queryVector, anchorVec);
      const toolId = String(row.tool_id);
      const current = best.get(toolId);
      if (current === undefined || score > current[0]) {
        best.set(toolId, [
          score,
          {
            text: String(row.text),
            locale: String(row.locale),
            kind: String(row.kind),
            score,
          },
        ]);
      }
    }

    if (best.size === 0 && missingEmbeddings > 0) {
      throw new StorageError(
        "STORAGE_NO_EMBEDDINGS",
        "Stored anchors do not contain vector embeddings. Re-index with an embedder enabled.",
      );
    }
    return best;
  }

  /** Score candidate tools using SQLite FTS5 BM25 normalized into [0, 1]. */
  searchLexical(
    query: string,
    options: {
      candidateToolIds: ReadonlySet<string>;
      locale?: string | null;
    },
  ): Map<string, [number, MatchedAnchor]> {
    if (options.candidateToolIds.size === 0) {
      return new Map();
    }

    const [ftsQuery, queryTokens] = buildFtsQuery(query);
    if (!ftsQuery || queryTokens.size === 0) {
      return new Map();
    }

    const sortedIds = Array.from(options.candidateToolIds).sort((a, b) =>
      a < b ? -1 : a > b ? 1 : 0,
    );
    const placeholders = sortedIds.map(() => "?").join(",");
    const params: SQLInputValue[] = [ftsQuery, ...sortedIds];
    let sql =
      "SELECT tool_id, locale, kind, text, tags, bm25(tool_anchors_fts) AS rank " +
      "FROM tool_anchors_fts " +
      `WHERE tool_anchors_fts MATCH ? AND tool_id IN (${placeholders})`;
    if (options.locale !== undefined && options.locale !== null) {
      sql += " AND (locale = ? OR locale = 'default')";
      params.push(options.locale);
    }

    const totalDocsRow = this.db
      .prepare("SELECT COUNT(*) AS cnt FROM tool_anchors_fts")
      .get() as { cnt: unknown } | undefined;
    const totalDocs = totalDocsRow ? Number(totalDocsRow.cnt) : 0;
    const rows = this.db.prepare(sql).all(...params) as Array<{
      tool_id: unknown;
      locale: unknown;
      kind: unknown;
      text: unknown;
      tags: unknown;
      rank: unknown;
    }>;

    const best = new Map<string, [number, MatchedAnchor]>();
    for (const row of rows) {
      const rawBm25 = Math.max(0.0, -Number(row.rank));
      let score: number;
      // SQLite FTS5 IDF clamps near 1e-6 when a corpus has <= 3 documents; fall back to token overlap.
      if (totalDocs <= 3 && rawBm25 < 1e-3) {
        const docTokens = tokenizeNormalized(`${String(row.text)} ${String(row.tags)}`);
        let overlap = 0;
        for (const tok of queryTokens) {
          if (docTokens.has(tok)) {
            overlap += 1;
          }
        }
        score = overlap / queryTokens.size;
      } else {
        score = rawBm25 / (2.0 + rawBm25);
      }

      const toolId = String(row.tool_id);
      const current = best.get(toolId);
      if (current === undefined || score > current[0]) {
        best.set(toolId, [
          score,
          {
            text: String(row.text),
            locale: String(row.locale),
            kind: String(row.kind),
            score,
          },
        ]);
      }
    }

    return best;
  }

  /** Close the underlying SQLite connection. */
  close(): void {
    if (!this.closed) {
      this.closed = true;
      this.db.close();
    }
  }
}
