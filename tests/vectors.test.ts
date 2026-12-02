import { describe, expect, it } from "vitest";
import {
  EmbedderError,
  StorageError,
  cosineSimilarity,
  packVector,
  unitVector,
  unpackVector,
} from "../src/index.js";

describe("vectors", () => {
  it("normalizes and checks dimension", () => {
    const vec = unitVector([3.0, 4.0], 2);
    expect(vec[0]).toBeCloseTo(0.6, 9);
    expect(vec[1]).toBeCloseTo(0.8, 9);
    const sumSq = vec.reduce((acc, v) => acc + v * v, 0);
    expect(sumSq).toBeCloseTo(1.0, 9);
  });

  it.each([
    [[]],
    [[0.0, 0.0]],
    [[Number.NaN, 1.0]],
    [[Number.POSITIVE_INFINITY, 0.0]],
    [[Number.NEGATIVE_INFINITY, 1.0]],
  ])("rejects invalid vector values: %j", (badVector) => {
    let caught: unknown;
    try {
      unitVector(badVector);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(EmbedderError);
    expect((caught as EmbedderError).code).toBe("ROUTER_VECTOR");
  });

  it("rejects dimension mismatch", () => {
    let caught: unknown;
    try {
      unitVector([1.0, 0.0], 3);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(EmbedderError);
    expect((caught as EmbedderError).code).toBe("ROUTER_VECTOR");
  });

  it("computes cosine similarity and checks mismatches", () => {
    const a = unitVector([1.0, 1.0]);
    const b = unitVector([1.0, 0.0]);
    expect(cosineSimilarity(a, a)).toBeCloseTo(1.0, 9);
    expect(cosineSimilarity(a, b)).toBeCloseTo(Math.SQRT1_2, 9);

    expect(() => cosineSimilarity([1.0, 0.0], [1.0, 0.0, 0.0])).toThrow(EmbedderError);
    expect(() => cosineSimilarity([], [])).toThrow(EmbedderError);
  });

  it("packs and unpacks float32 blob", () => {
    const vec = unitVector([0.25, -0.5, 0.75, 1.0]);
    const blob = packVector(vec);
    expect(blob.byteLength).toBe(16);
    const restored = unpackVector(blob);
    expect(restored).toHaveLength(4);
    for (let i = 0; i < vec.length; i++) {
      expect(Math.abs(vec[i]! - restored[i]!)).toBeLessThan(1e-6);
    }
  });

  it("unpacks slice with non-zero byteOffset correctly", () => {
    const vec = unitVector([1.0, 2.0]);
    const blob = packVector(vec);
    const padded = new Uint8Array(blob.byteLength + 4);
    padded.set(blob, 2);
    const slice = padded.subarray(2, 2 + blob.byteLength);
    const restored = unpackVector(slice);
    expect(restored).toHaveLength(2);
    expect(Math.abs(vec[0]! - restored[0]!)).toBeLessThan(1e-6);
    expect(Math.abs(vec[1]! - restored[1]!)).toBeLessThan(1e-6);
  });

  it.each([[new Uint8Array(0)], [new Uint8Array([0, 1, 2])]])(
    "rejects corrupt blobs",
    (badBlob) => {
      let caught: unknown;
      try {
        unpackVector(badBlob);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(StorageError);
      expect((caught as StorageError).code).toBe("STORAGE_CORRUPT_VECTOR");
    },
  );
});
