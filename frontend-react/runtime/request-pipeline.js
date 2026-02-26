import { ErrorCategory, isRetryable, normalizeRequestError } from "./errors.js";

function normalizeBaseURL(input) {
  const value = String(input || "").trim().replace(/\/+$/, "");
  if (!value) throw new Error("Missing required request pipeline base URL");
  if (!/^https?:\/\//i.test(value)) return `http://${value}`;
  return value;
}

function toAbsoluteURL(baseURL, path) {
  if (/^https?:\/\//i.test(path)) return String(path);
  const left = String(baseURL || "").replace(/\/+$/, "");
  const right = String(path || "").replace(/^\/+/, "");
  return `${left}/${right}`;
}

function wait(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function randomTraceId() {
  return `trace_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

function readRetryAfterMs(response) {
  const raw = response.headers.get("retry-after");
  if (!raw) return 0;

  const intValue = Number.parseInt(raw, 10);
  if (Number.isFinite(intValue) && intValue > 0) return intValue * 1000;

  const dateValue = Date.parse(raw);
  if (Number.isFinite(dateValue)) {
    const delta = dateValue - Date.now();
    if (delta > 0) return delta;
  }

  return 0;
}

function computeBackoffMs(baseMs, attempt) {
  const exponential = baseMs * (2 ** Math.max(0, attempt - 1));
  const jitter = Math.floor(Math.random() * 130);
  return exponential + jitter;
}

function reasonToString(reason) {
  if (!reason) return "";
  if (typeof reason === "string") return reason;
  if (typeof reason.message === "string" && reason.message) return reason.message;
  try {
    return JSON.stringify(reason);
  } catch {
    return String(reason);
  }
}

function toHeadersObject(headers) {
  const out = {};
  headers.forEach((value, key) => {
    out[key] = value;
  });
  return out;
}

async function parseResponsePayload(response) {
  const contentType = (response.headers.get("content-type") || "").toLowerCase();

  if (contentType.includes("application/json")) {
    try {
      return await response.json();
    } catch {
      return null;
    }
  }

  const text = await response.text();
  if (!text) return null;

  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function createTimeoutSignal(timeoutMs) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => {
    controller.abort(new DOMException("Request timeout", "TimeoutError"));
  }, timeoutMs);

  return {
    signal: controller.signal,
    dispose() {
      window.clearTimeout(timeoutId);
    },
  };
}

function mergeSignals(sourceSignals) {
  const controller = new AbortController();
  const listeners = [];

  function abortWith(signal) {
    if (controller.signal.aborted) return;
    const reason = signal && "reason" in signal ? signal.reason : undefined;
    controller.abort(reason);
  }

  for (const signal of sourceSignals) {
    if (!signal) continue;

    if (signal.aborted) {
      abortWith(signal);
      continue;
    }

    const onAbort = () => abortWith(signal);
    signal.addEventListener("abort", onAbort, { once: true });
    listeners.push(() => signal.removeEventListener("abort", onAbort));
  }

  return {
    signal: controller.signal,
    dispose() {
      listeners.forEach((clear) => clear());
      listeners.length = 0;
    },
  };
}

function bodyForRequest(body, headers) {
  if (body == null) return undefined;
  if (body instanceof FormData) return body;
  if (typeof body === "string") return body;

  const contentType = String(headers["Content-Type"] || headers["content-type"] || "");
  if (contentType.includes("application/json")) return JSON.stringify(body);
  return JSON.stringify(body);
}

export function createRequestPipeline(config = {}) {
  const logger = config.logger || null;
  const defaultTimeoutMs = Number.isFinite(config.defaultTimeoutMs) ? Number(config.defaultTimeoutMs) : 30000;
  const defaultRetryCount = Number.isFinite(config.defaultRetryCount) ? Number(config.defaultRetryCount) : 1;
  const baseRetryDelayMs = Number.isFinite(config.baseRetryDelayMs) ? Number(config.baseRetryDelayMs) : 240;

  let baseURL = normalizeBaseURL(config.baseURL);
  let baseVersion = 1;
  const activeOps = new Map();

  function setBaseURL(nextBaseURL) {
    const normalized = normalizeBaseURL(nextBaseURL);
    if (normalized === baseURL) return baseURL;
    baseURL = normalized;
    baseVersion += 1;
    abortAll("base-url-updated");
    if (logger) {
      logger.info("api.pipeline", "base-url-updated", { baseURL, baseVersion });
    }
    return baseURL;
  }

  function getBaseURL() {
    return baseURL;
  }

  function getBaseVersion() {
    return baseVersion;
  }

  function startOperation(operationKey) {
    const key = String(operationKey || "default");
    const previous = activeOps.get(key);

    if (previous && previous.controller && !previous.controller.signal.aborted) {
      previous.controller.abort("operation-superseded");
    }

    const controller = new AbortController();
    const sequence = previous ? previous.sequence + 1 : 1;
    const token = {
      operationKey: key,
      sequence,
      baseVersion,
      controller,
    };

    activeOps.set(key, token);
    return token;
  }

  function isCurrentOperation(token) {
    const active = activeOps.get(token.operationKey);
    if (!active) return false;
    if (active.sequence !== token.sequence) return false;
    if (active.baseVersion !== token.baseVersion) return false;
    return true;
  }

  function clearOperationIfCurrent(token) {
    if (isCurrentOperation(token)) activeOps.delete(token.operationKey);
  }

  function abortOperation(operationKey, reason = "manual-abort") {
    const key = String(operationKey || "default");
    const active = activeOps.get(key);
    if (!active) return;
    if (active.controller && !active.controller.signal.aborted) {
      active.controller.abort(reason);
    }
    activeOps.delete(key);
  }

  function abortAll(reason = "abort-all") {
    activeOps.forEach((item) => {
      if (item.controller && !item.controller.signal.aborted) {
        item.controller.abort(reason);
      }
    });
    activeOps.clear();
  }

  async function request(params = {}) {
    const method = String(params.method || "GET").toUpperCase();
    const path = String(params.path || "/");
    const url = toAbsoluteURL(baseURL, path);
    const operationKey = String(params.operationKey || `${method}:${path}`);
    const timeoutMs = Number.isFinite(params.timeoutMs) ? Number(params.timeoutMs) : defaultTimeoutMs;
    const retryCount = Number.isFinite(params.retryCount) ? Number(params.retryCount) : defaultRetryCount;
    const traceId = String(params.traceId || randomTraceId());

    const token = startOperation(operationKey);
    const headers = { ...(params.headers || {}) };
    const hasBody = params.body !== undefined && params.body !== null;

    if (hasBody && !(params.body instanceof FormData) && !headers["Content-Type"] && !headers["content-type"]) {
      headers["Content-Type"] = "application/json";
    }

    const totalAttempts = Math.max(1, retryCount + 1);
    const requestStartMs = performance.now();
    const attemptDurationsMs = [];
    const attemptStatuses = [];
    let lastError = null;

    for (let attempt = 1; attempt <= totalAttempts; attempt += 1) {
      const spanStart = performance.now();
      const timeoutSignal = createTimeoutSignal(timeoutMs);
      const mergedSignal = mergeSignals([token.controller.signal, params.signal, timeoutSignal.signal]);

      try {
        if (logger) {
          logger.debug("api.request", "start", {
            traceId,
            method,
            url,
            operationKey,
            sequence: token.sequence,
            baseVersion: token.baseVersion,
            attempt,
          });
        }

        const response = await fetch(url, {
          method,
          headers,
          body: bodyForRequest(params.body, headers),
          signal: mergedSignal.signal,
        });

        const payload = await parseResponsePayload(response);
        const durationMs = Math.round((performance.now() - spanStart) * 100) / 100;
        const totalDurationMs = Math.round((performance.now() - requestStartMs) * 100) / 100;
        attemptDurationsMs.push(durationMs);
        attemptStatuses.push({
          attempt,
          status: response.status,
          ok: response.ok,
          durationMs,
        });

        if (!isCurrentOperation(token)) {
          throw normalizeRequestError({
            stale: true,
            method,
            url,
            operationKey,
            sequence: token.sequence,
            baseVersion: token.baseVersion,
            attempt,
            attemptCount: attempt,
            retryCount: Math.max(0, attempt - 1),
            durationMs,
            totalDurationMs,
            traceId,
            data: { message: "Stale response ignored" },
          });
        }

        if (!response.ok) {
          const normalized = normalizeRequestError({
            status: response.status,
            data: payload,
            method,
            url,
            operationKey,
            sequence: token.sequence,
            baseVersion: token.baseVersion,
            attempt,
            attemptCount: attempt,
            retryCount: Math.max(0, attempt - 1),
            durationMs,
            totalDurationMs,
            traceId,
          });

          const retryable = isRetryable(normalized) && attempt < totalAttempts;
          if (logger) {
            logger.warn("api.request", "failure", {
              traceId,
              method,
              url,
              operationKey,
              sequence: token.sequence,
              baseVersion: token.baseVersion,
              attempt,
              failureType: "http",
              status: response.status,
              category: normalized.category,
              retryable,
              durationMs,
              totalDurationMs,
              retryCount: Math.max(0, attempt - 1),
            });
          }

          if (retryable) {
            const retryAfter = readRetryAfterMs(response);
            const waitMs = retryAfter > 0 ? retryAfter : computeBackoffMs(baseRetryDelayMs, attempt);
            await wait(waitMs);
            continue;
          }

          throw normalized;
        }

        const result = {
          ok: true,
          traceId,
          method,
          url,
          status: response.status,
          headers: toHeadersObject(response.headers),
          data: payload,
          durationMs,
          totalDurationMs,
          operationKey,
          sequence: token.sequence,
          baseVersion: token.baseVersion,
          attempt,
          attemptCount: attempt,
          retryCount: Math.max(0, attempt - 1),
          attemptDurationsMs: attemptDurationsMs.slice(),
          attemptStatuses: attemptStatuses.slice(),
        };

        if (logger) {
          logger.info("api.request", "success", {
            traceId,
            method,
            url,
            operationKey,
            sequence: token.sequence,
            baseVersion: token.baseVersion,
            attempt,
            status: response.status,
            durationMs,
            totalDurationMs,
            retryCount: Math.max(0, attempt - 1),
          });
        }

        clearOperationIfCurrent(token);
        return result;
      } catch (error) {
        if (error && error.name === "RuntimeClientError") {
          lastError = error;

          if (error.category === ErrorCategory.STALE_RESPONSE || error.category === ErrorCategory.ABORTED) {
            clearOperationIfCurrent(token);
            throw error;
          }

          const retryable = isRetryable(error) && attempt < totalAttempts;
          if (!retryable) {
            clearOperationIfCurrent(token);
            throw error;
          }

          const waitMs = computeBackoffMs(baseRetryDelayMs, attempt);
          await wait(waitMs);
          continue;
        }

        const timedOut = timeoutSignal.signal.aborted && !token.controller.signal.aborted;
        const aborted = token.controller.signal.aborted || Boolean(params.signal && params.signal.aborted);
        const unavailable = error instanceof TypeError && !timedOut && !aborted;
        const durationMs = Math.round((performance.now() - spanStart) * 100) / 100;
        const totalDurationMs = Math.round((performance.now() - requestStartMs) * 100) / 100;
        attemptDurationsMs.push(durationMs);
        attemptStatuses.push({
          attempt,
          status: null,
          ok: false,
          durationMs,
        });
        const timeoutReason = timedOut ? reasonToString(timeoutSignal.signal.reason) || "timeout-signal" : "";
        const abortReason = aborted
          ? (reasonToString(token.controller.signal.reason) || reasonToString(params.signal && params.signal.reason) || "aborted")
          : "";

        const normalized = normalizeRequestError({
          timeout: timedOut,
          aborted,
          unavailable,
          method,
          url,
          operationKey,
          sequence: token.sequence,
          baseVersion: token.baseVersion,
          attempt,
          attemptCount: attempt,
          retryCount: Math.max(0, attempt - 1),
          durationMs,
          totalDurationMs,
          timeoutReason,
          abortReason,
          traceId,
          data: {
            message: error && error.message ? error.message : "Unknown network failure",
          },
          cause: error,
        });

        lastError = normalized;
        const retryable = isRetryable(normalized) && attempt < totalAttempts;

        if (logger) {
          logger.warn("api.request", "failure", {
            traceId,
            method,
            url,
            operationKey,
            sequence: token.sequence,
            baseVersion: token.baseVersion,
            attempt,
            failureType: "transport",
            category: normalized.category,
            retryable,
            message: normalized.message,
            durationMs,
            totalDurationMs,
            retryCount: Math.max(0, attempt - 1),
            timeoutReason,
            abortReason,
          });
        }

        if (!retryable) {
          clearOperationIfCurrent(token);
          throw normalized;
        }

        const waitMs = computeBackoffMs(baseRetryDelayMs, attempt);
        await wait(waitMs);
      } finally {
        mergedSignal.dispose();
        timeoutSignal.dispose();
      }
    }

    clearOperationIfCurrent(token);
    throw lastError || normalizeRequestError({
      method,
      url,
      operationKey,
      attempt: totalAttempts,
      attemptCount: totalAttempts,
      retryCount: Math.max(0, totalAttempts - 1),
      totalDurationMs: Math.round((performance.now() - requestStartMs) * 100) / 100,
      traceId,
      data: { message: "Unknown recoverable request error" },
    });
  }

  return {
    request,
    setBaseURL,
    getBaseURL,
    getBaseVersion,
    abortOperation,
    abortAll,
    query(payload, options = {}) {
      return request({
        ...options,
        method: "POST",
        path: "/query",
        body: payload,
        operationKey: options.operationKey || "query",
      });
    },
    health(options = {}) {
      return request({
        ...options,
        method: "GET",
        path: "/health",
        operationKey: options.operationKey || "poll-health",
      });
    },
    metrics(options = {}) {
      return request({
        ...options,
        method: "GET",
        path: "/metrics",
        operationKey: options.operationKey || "poll-metrics",
      });
    },
    llmOptions(options = {}) {
      return request({
        ...options,
        method: "GET",
        path: "/v1/llm/options",
        operationKey: options.operationKey || "poll-llm-options",
      });
    },
    uploadSession(payload = {}, options = {}) {
      const sessionId = String(payload.sessionId || payload.session_id || "").trim();
      const files = Array.isArray(payload.files) ? payload.files : [];
      const vectorEngine = String(payload.vectorEngine || payload.vector_engine || "").trim();

      const form = new FormData();
      form.append("session_id", sessionId);
      for (const file of files) {
        if (!file) continue;
        const fileName = typeof file.name === "string" && file.name ? file.name : "upload.pdf";
        form.append("files", file, fileName);
      }

      const path = vectorEngine
        ? `/upload?vector_engine=${encodeURIComponent(vectorEngine)}`
        : "/upload";

      return request({
        ...options,
        method: "POST",
        path,
        body: form,
        operationKey: options.operationKey || "upload-session",
      });
    },
    sessionStats(sessionId, options = {}) {
      const normalizedSessionId = String(sessionId || "").trim();
      return request({
        ...options,
        method: "GET",
        path: `/v1/session/${encodeURIComponent(normalizedSessionId)}/stats`,
        operationKey: options.operationKey || "session-stats",
      });
    },
  };
}
