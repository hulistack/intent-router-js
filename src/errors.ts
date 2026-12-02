/** Typed exceptions for intent-router-js. */

export interface IntentRouterErrorOptions {
  retryable?: boolean;
  cause?: unknown;
}

/** Base exception raised by intent-router-js. */
export class IntentRouterError extends Error {
  readonly code: string;
  readonly retryable: boolean;

  constructor(code: string, message: string, options: IntentRouterErrorOptions = {}) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined);
    Object.setPrototypeOf(this, new.target.prototype);
    this.name = new.target.name;
    this.code = code;
    this.retryable = options.retryable ?? false;
  }

  override toString(): string {
    return `[${this.code}] ${this.message}`;
  }
}

/** Raised when configuration loading or validation fails. */
export class ConfigError extends IntentRouterError {
  constructor(message: string, options: { code?: string; cause?: unknown } = {}) {
    super(options.code ?? "CONFIG_INVALID", message, {
      retryable: false,
      cause: options.cause,
    });
  }
}

/** Raised when routing is requested before the router has been warmed. */
export class RouterNotReadyError extends IntentRouterError {
  constructor(
    message = "The intent router is not warmed. Call warm() first.",
    options: { code?: string; cause?: unknown } = {},
  ) {
    super(options.code ?? "ROUTER_UNAVAILABLE", message, {
      retryable: true,
      cause: options.cause,
    });
  }
}

/** Raised when an embedding provider fails or produces invalid vectors. */
export class EmbedderError extends IntentRouterError {
  constructor(code: string, message: string, options: IntentRouterErrorOptions = {}) {
    super(code, message, {
      retryable: options.retryable ?? false,
      cause: options.cause,
    });
  }
}

/** Raised when a pinned model artifact is missing or fails checksum verification. */
export class ArtifactError extends IntentRouterError {
  constructor(code: string, message: string, options: { cause?: unknown } = {}) {
    super(code, message, {
      retryable: false,
      cause: options.cause,
    });
  }
}

/** Raised when SQLite storage operations or stored blobs are invalid. */
export class StorageError extends IntentRouterError {
  constructor(code: string, message: string, options: { cause?: unknown } = {}) {
    super(code, message, {
      retryable: false,
      cause: options.cause,
    });
  }
}
