export const ErrorCategory = Object.freeze({
  API_UNAVAILABLE: "API_UNAVAILABLE",
  API_NOT_IMPLEMENTED_501: "API_NOT_IMPLEMENTED_501",
  TIMEOUT: "TIMEOUT",
  REQUEST_TIMEOUT: "TIMEOUT",
  UPLOAD_VALIDATION: "UPLOAD_VALIDATION",
  EMPTY_EVIDENCE: "EMPTY_EVIDENCE",
  RATE_LIMITED: "RATE_LIMITED",
  BAD_REQUEST: "BAD_REQUEST",
  SERVER_ERROR: "SERVER_ERROR",
  ABORTED: "ABORTED",
  STALE_RESPONSE: "STALE_RESPONSE",
  UNKNOWN_RECOVERABLE: "UNKNOWN_RECOVERABLE",
});

export const USER_ERROR_KEY = Object.freeze({
  API_UNAVAILABLE: "errApiUnavailable",
  API_NOT_IMPLEMENTED_501: "errBadEndpoint",
  TIMEOUT: "errRequestTimeout",
  UPLOAD_VALIDATION: "errUploadValidation",
  EMPTY_EVIDENCE: "errEmptyEvidence",
  RATE_LIMITED: "errRateLimited",
  BAD_REQUEST: "errBadRequest",
  SERVER_ERROR: "errServer",
  ABORTED: "errAborted",
  STALE_RESPONSE: "errStaleResponse",
  UNKNOWN_RECOVERABLE: "errUnknownRecoverable",
});

function statusCategory(status) {
  if (status === 501 || status === 405 || status === 404) return ErrorCategory.API_NOT_IMPLEMENTED_501;
  if (status === 413) return ErrorCategory.UPLOAD_VALIDATION;
  if (status === 429) return ErrorCategory.RATE_LIMITED;
  if (status === 400 || status === 422) return ErrorCategory.BAD_REQUEST;
  if (status >= 500) return ErrorCategory.SERVER_ERROR;
  return ErrorCategory.UNKNOWN_RECOVERABLE;
}

export function errorMessageFromPayload(payload, status) {
  if (typeof payload === "string" && payload.trim()) return payload.trim();

  if (payload && typeof payload === "object") {
    if (payload.error && typeof payload.error === "object") {
      if (typeof payload.error.message === "string" && payload.error.message.trim()) {
        return payload.error.message.trim();
      }
    }
    if (typeof payload.message === "string" && payload.message.trim()) return payload.message.trim();
    if (typeof payload.error === "string" && payload.error.trim()) return payload.error.trim();

    if (payload.detail && typeof payload.detail === "object") {
      if (typeof payload.detail.message === "string" && payload.detail.message.trim()) {
        return payload.detail.message.trim();
      }
    }

    if (typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail.trim();
    }
  }

  if (Number.isFinite(status)) return `HTTP ${status}`;
  return "Request failed";
}

function extractErrorDetails(payload) {
  if (!payload || typeof payload !== "object") return null;
  if (payload.error && typeof payload.error === "object" && payload.error.details && typeof payload.error.details === "object") {
    return payload.error.details;
  }
  if (payload.details && typeof payload.details === "object") return payload.details;
  if (payload.detail && typeof payload.detail === "object") return payload.detail;
  return null;
}

export function normalizeRequestError(input) {
  const status = Number.isFinite(input.status) ? Number(input.status) : null;
  const stale = input.stale === true;
  const aborted = input.aborted === true;
  const timeout = input.timeout === true;
  const unavailable = input.unavailable === true;
  const uploadValidation = input.uploadValidation === true;
  const emptyEvidence = input.emptyEvidence === true;

  let category = ErrorCategory.UNKNOWN_RECOVERABLE;
  if (stale) category = ErrorCategory.STALE_RESPONSE;
  else if (aborted) category = ErrorCategory.ABORTED;
  else if (timeout) category = ErrorCategory.TIMEOUT;
  else if (unavailable) category = ErrorCategory.API_UNAVAILABLE;
  else if (uploadValidation) category = ErrorCategory.UPLOAD_VALIDATION;
  else if (emptyEvidence) category = ErrorCategory.EMPTY_EVIDENCE;
  else if (status !== null) category = statusCategory(status);

  const message = errorMessageFromPayload(input.data, status);
  const err = new Error(message);
  err.name = "RuntimeClientError";
  err.category = category;
  err.status = status;
  err.traceId = input.traceId || "";
  err.operationKey = input.operationKey || "";
  err.method = input.method || "";
  err.url = input.url || "";
  err.sequence = Number.isFinite(input.sequence) ? Number(input.sequence) : 0;
  err.baseVersion = Number.isFinite(input.baseVersion) ? Number(input.baseVersion) : 0;
  err.attempt = Number.isFinite(input.attempt) ? Number(input.attempt) : 1;
  err.attemptCount = Number.isFinite(input.attemptCount) ? Number(input.attemptCount) : err.attempt;
  err.retryCount = Number.isFinite(input.retryCount) ? Number(input.retryCount) : Math.max(0, err.attempt - 1);
  err.durationMs = Number.isFinite(input.durationMs) ? Number(input.durationMs) : 0;
  err.totalDurationMs = Number.isFinite(input.totalDurationMs) ? Number(input.totalDurationMs) : err.durationMs;
  err.abortReason = input.abortReason ? String(input.abortReason) : "";
  err.timeoutReason = input.timeoutReason ? String(input.timeoutReason) : "";
  err.userMessageKey = USER_ERROR_KEY[category] || USER_ERROR_KEY.UNKNOWN_RECOVERABLE;
  err.retryable = isRetryable(err);
  err.details = extractErrorDetails(input.data);
  err.errorCode = err.details && typeof err.details.code === "string" ? err.details.code : "";
  err.cause = input.cause || null;
  return err;
}

export function normalizeClientError(input) {
  return normalizeRequestError(input);
}

export function isRetryable(error) {
  if (!error || !error.category) return false;
  const c = String(error.category);
  if (c === ErrorCategory.API_UNAVAILABLE) return true;
  if (c === ErrorCategory.TIMEOUT) return true;
  if (c === ErrorCategory.RATE_LIMITED) return true;
  if (c === ErrorCategory.SERVER_ERROR) return true;
  if (c === ErrorCategory.UNKNOWN_RECOVERABLE) return true;
  return false;
}
