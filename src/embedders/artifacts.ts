/** Pinned embedding model artifacts and SHA-256 verification/provisioning. */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { ArtifactError } from "../errors.js";
import { VERSION } from "../version.js";

export const EMBEDDING_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78";

/** Pinned HuggingFace file specification with SHA-256 digest and size cap. */
export interface ModelArtifact {
  readonly repo: string;
  readonly revision: string;
  readonly file: string;
  readonly local: string;
  readonly sha256: string;
  readonly maxBytes: number;
}

export const MULTILINGUAL_E5_SMALL_ARTIFACTS: readonly ModelArtifact[] = [
  {
    repo: "Xenova/multilingual-e5-small",
    revision: EMBEDDING_REVISION,
    file: "config.json",
    local: "multilingual-e5-small/config.json",
    sha256: "cb99455288675345e1a4f411438d5d0adbba5fbd3a67ea4fb03c015433b996c1",
    maxBytes: 64 * 1024 * 1024,
  },
  {
    repo: "Xenova/multilingual-e5-small",
    revision: EMBEDDING_REVISION,
    file: "tokenizer_config.json",
    local: "multilingual-e5-small/tokenizer_config.json",
    sha256: "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
    maxBytes: 64 * 1024 * 1024,
  },
  {
    repo: "Xenova/multilingual-e5-small",
    revision: EMBEDDING_REVISION,
    file: "tokenizer.json",
    local: "multilingual-e5-small/tokenizer.json",
    sha256: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    maxBytes: 64 * 1024 * 1024,
  },
  {
    repo: "Xenova/multilingual-e5-small",
    revision: EMBEDDING_REVISION,
    file: "special_tokens_map.json",
    local: "multilingual-e5-small/special_tokens_map.json",
    sha256: "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    maxBytes: 64 * 1024 * 1024,
  },
  {
    repo: "Xenova/multilingual-e5-small",
    revision: EMBEDDING_REVISION,
    file: "onnx/model_quantized.onnx",
    local: "multilingual-e5-small/onnx/model_quantized.onnx",
    sha256: "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    maxBytes: 150_000_000,
  },
] as const;

/** Verify that target path exists as a file and matches expectedSha256. */
export function verifyArtifact(filePath: string, expectedSha256: string): void {
  if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    throw new ArtifactError("ARTIFACT_MISSING", `Model artifact not found: ${filePath}`);
  }

  const digest = crypto.createHash("sha256");
  const buffer = Buffer.allocUnsafe(65536);
  const fd = fs.openSync(filePath, "r");
  try {
    let bytesRead = 0;
    while ((bytesRead = fs.readSync(fd, buffer, 0, buffer.length, null)) > 0) {
      digest.update(buffer.subarray(0, bytesRead));
    }
  } finally {
    fs.closeSync(fd);
  }

  const actual = digest.digest("hex");
  if (actual !== expectedSha256) {
    throw new ArtifactError(
      "ARTIFACT_CHECKSUM_MISMATCH",
      `Model artifact checksum mismatch for ${filePath}. Reprovision from the pinned revision.`,
    );
  }
}

/** Verify every pinned model artifact inside directory. */
export function verifyModels(
  directory: string,
  artifacts: readonly ModelArtifact[] = MULTILINGUAL_E5_SMALL_ARTIFACTS,
): void {
  for (const artifact of artifacts) {
    verifyArtifact(path.join(directory, artifact.local), artifact.sha256);
  }
}

export interface ProvisionModelsOptions {
  artifacts?: readonly ModelArtifact[];
  timeoutSeconds?: number;
  fetchFn?: typeof fetch;
}

/** Download and SHA-256-verify pinned model artifacts into directory. */
export async function provisionModels(
  directory: string,
  options: ProvisionModelsOptions = {},
): Promise<string[]> {
  const artifacts = options.artifacts ?? MULTILINGUAL_E5_SMALL_ARTIFACTS;
  const timeoutSeconds = options.timeoutSeconds ?? 600.0;
  const fetchFn = options.fetchFn ?? globalThis.fetch;

  const verifiedPaths: string[] = [];

  for (const artifact of artifacts) {
    const target = path.join(directory, artifact.local);
    if (fs.existsSync(target)) {
      verifyArtifact(target, artifact.sha256);
      verifiedPaths.push(target);
      continue;
    }

    fs.mkdirSync(path.dirname(target), { recursive: true });
    const tempPath = path.join(
      path.dirname(target),
      `${path.basename(target)}.download-${process.pid}-${crypto.randomUUID()}`,
    );
    const url = `https://huggingface.co/${artifact.repo}/resolve/${artifact.revision}/${artifact.file}`;

    try {
      const response = await fetchFn(url, {
        headers: { "User-Agent": `intent-router-js/${VERSION}` },
        signal: AbortSignal.timeout(timeoutSeconds * 1000),
      });

      if (response.status !== 200) {
        throw new ArtifactError(
          "ARTIFACT_DOWNLOAD_FAILED",
          `Model download failed for ${artifact.local} with HTTP ${response.status}.`,
        );
      }

      const digest = crypto.createHash("sha256");
      let totalBytes = 0;

      const outFd = fs.openSync(tempPath, "w");
      try {
        if (response.body) {
          const reader = response.body.getReader();
          while (true) {
            const { done, value } = await reader.read();
            if (done) {
              break;
            }
            if (value) {
              totalBytes += value.byteLength;
              if (totalBytes > artifact.maxBytes) {
                throw new ArtifactError(
                  "ARTIFACT_SIZE_EXCEEDED",
                  `Download for ${artifact.local} exceeded size budget (${artifact.maxBytes} bytes).`,
                );
              }
              digest.update(value);
              fs.writeSync(outFd, value);
            }
          }
        } else {
          const buf = new Uint8Array(await response.arrayBuffer());
          totalBytes = buf.byteLength;
          if (totalBytes > artifact.maxBytes) {
            throw new ArtifactError(
              "ARTIFACT_SIZE_EXCEEDED",
              `Download for ${artifact.local} exceeded size budget (${artifact.maxBytes} bytes).`,
            );
          }
          digest.update(buf);
          fs.writeSync(outFd, buf);
        }
      } finally {
        fs.closeSync(outFd);
      }

      if (digest.digest("hex") !== artifact.sha256) {
        throw new ArtifactError(
          "ARTIFACT_CHECKSUM_MISMATCH",
          `Downloaded checksum mismatch for ${artifact.local}.`,
        );
      }

      fs.renameSync(tempPath, target);
      verifiedPaths.push(target);
    } catch (err) {
      if (err instanceof ArtifactError) {
        throw err;
      }
      throw new ArtifactError(
        "ARTIFACT_DOWNLOAD_FAILED",
        `Failed to download ${artifact.local}: ${String(err)}`,
        { cause: err },
      );
    } finally {
      if (fs.existsSync(tempPath)) {
        fs.rmSync(tempPath, { force: true });
      }
    }
  }

  return verifiedPaths;
}
