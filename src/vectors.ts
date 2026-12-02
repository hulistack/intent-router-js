/** Pure TypeScript vector normalization, similarity, and binary float32 packing. */

import { EmbedderError, StorageError } from "./errors.js";

/** Neumaier compensated summation for precision comparable to Python's math.fsum. */
function fsum(values: Iterable<number>): number {
  let sum = 0.0;
  let c = 0.0;
  for (const x of values) {
    const t = sum + x;
    if (Math.abs(sum) >= Math.abs(x)) {
      c += sum - t + x;
    } else {
      c += x - t + sum;
    }
    sum = t;
  }
  return sum + c;
}

/** Validate and L2-normalize a vector into a number array. */
export function unitVector(vector: readonly number[], dimension?: number | null): number[] {
  if (vector.length === 0) {
    throw new EmbedderError("ROUTER_VECTOR", "The embedding vector must not be empty.");
  }
  if (dimension !== undefined && dimension !== null && vector.length !== dimension) {
    throw new EmbedderError(
      "ROUTER_VECTOR",
      `Expected embedding dimension ${dimension}, got ${vector.length}.`,
    );
  }

  const floats: number[] = [];
  for (let i = 0; i < vector.length; i++) {
    const val = Number(vector[i]);
    if (!Number.isFinite(val)) {
      throw new EmbedderError("ROUTER_VECTOR", "The embedding vector contains non-finite values.");
    }
    floats.push(val);
  }

  const normSq = fsum(floats.map((v) => v * v));
  const norm = Math.sqrt(normSq);
  if (!Number.isFinite(norm) || norm <= 0.0) {
    throw new EmbedderError("ROUTER_VECTOR", "The embedding vector has zero or invalid length.");
  }
  return floats.map((v) => v / norm);
}

/** Compute dot product / cosine similarity for two equal-length unit vectors. */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new EmbedderError(
      "ROUTER_VECTOR",
      `Cannot compute cosine similarity for mismatched dimensions (${a.length} vs ${b.length}).`,
    );
  }
  if (a.length === 0) {
    throw new EmbedderError("ROUTER_VECTOR", "Cannot compute cosine similarity for empty vectors.");
  }
  const products = new Array<number>(a.length);
  for (let i = 0; i < a.length; i++) {
    products[i] = a[i]! * b[i]!;
  }
  return fsum(products);
}

/** Pack a sequence of numbers into a compact little-endian float32 BLOB. */
export function packVector(vector: readonly number[]): Uint8Array {
  if (vector.length === 0) {
    throw new EmbedderError("ROUTER_VECTOR", "Cannot pack an empty vector.");
  }
  const buffer = new ArrayBuffer(vector.length * 4);
  const view = new DataView(buffer);
  for (let i = 0; i < vector.length; i++) {
    view.setFloat32(i * 4, Number(vector[i]), true);
  }
  return new Uint8Array(buffer);
}

/** Unpack a little-endian float32 BLOB into an array of numbers. */
export function unpackVector(blob: Uint8Array | ArrayBuffer): number[] {
  const bytes = blob instanceof Uint8Array ? blob : new Uint8Array(blob);
  if (bytes.byteLength === 0 || bytes.byteLength % 4 !== 0) {
    throw new StorageError(
      "STORAGE_CORRUPT_VECTOR",
      `Stored embedding BLOB has invalid byte length (${bytes.byteLength}).`,
    );
  }
  const count = bytes.byteLength / 4;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const result = new Array<number>(count);
  for (let i = 0; i < count; i++) {
    result[i] = view.getFloat32(i * 4, true);
  }
  return result;
}
