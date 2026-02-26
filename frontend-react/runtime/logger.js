const DEFAULT_MAX = 1500;

function cloneMeta(meta) {
  if (!meta || typeof meta !== "object") return {};
  try {
    return JSON.parse(JSON.stringify(meta));
  } catch {
    return { serialization_error: true };
  }
}

function now() {
  return new Date().toISOString();
}

export function createRuntimeLogger(options = {}) {
  const max = Number.isFinite(options.maxEntries) ? Math.max(200, Math.floor(options.maxEntries)) : DEFAULT_MAX;
  const mirror = options.consoleMirror === true;
  let enabled = options.enabled !== false;
  const entries = [];

  function push(level, scope, event, meta) {
    if (!enabled) return;

    const item = {
      ts: now(),
      level,
      scope: scope || "runtime",
      event: event || "event",
      meta: cloneMeta(meta),
    };

    entries.push(item);
    if (entries.length > max) entries.shift();

    if (mirror) {
      const msg = `[${item.ts}] [${item.level}] [${item.scope}] ${item.event}`;
      if (level === "error") console.error(msg, item.meta);
      else if (level === "warn") console.warn(msg, item.meta);
      else console.log(msg, item.meta);
    }
  }

  return {
    debug(scope, event, meta = {}) {
      push("debug", scope, event, meta);
    },
    info(scope, event, meta = {}) {
      push("info", scope, event, meta);
    },
    warn(scope, event, meta = {}) {
      push("warn", scope, event, meta);
    },
    error(scope, event, meta = {}) {
      push("error", scope, event, meta);
    },
    getEntries() {
      return entries.slice();
    },
    clear() {
      entries.length = 0;
    },
    setEnabled(value) {
      enabled = Boolean(value);
    },
    isEnabled() {
      return enabled;
    },
  };
}
