export function createPerfTracker(options = {}) {
  const logger = options.logger || null;
  const maxSamples = Number.isFinite(options.maxSamples) ? Math.max(200, Math.floor(options.maxSamples)) : 2000;

  const spans = new Map();
  const samples = [];

  function pushSample(name, durationMs, outcome, meta = {}) {
    const row = {
      ts: new Date().toISOString(),
      name,
      durationMs: Math.round(Number(durationMs) * 100) / 100,
      outcome,
      meta,
    };
    samples.push(row);
    if (samples.length > maxSamples) samples.shift();

    if (logger) {
      logger.debug("perf.span", "sample", row);
    }

    return row;
  }

  function start(name, meta = {}) {
    const id = `${name}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 9)}`;
    spans.set(id, {
      id,
      name,
      startedAt: performance.now(),
      meta,
    });
    return id;
  }

  function end(id, outcome = "ok", extraMeta = {}) {
    const span = spans.get(id);
    if (!span) return null;
    spans.delete(id);

    const durationMs = performance.now() - span.startedAt;
    return pushSample(span.name, durationMs, outcome, { ...span.meta, ...extraMeta });
  }

  function markRender(component, phase, actualDuration, baseDuration) {
    return pushSample(`render:${component}`, actualDuration, phase || "render", {
      baseDuration: Math.round(Number(baseDuration || 0) * 100) / 100,
    });
  }

  function snapshot() {
    const grouped = {};
    for (const sample of samples) {
      if (!grouped[sample.name]) {
        grouped[sample.name] = { count: 0, totalMs: 0, avgMs: 0 };
      }
      grouped[sample.name].count += 1;
      grouped[sample.name].totalMs += sample.durationMs;
    }

    Object.keys(grouped).forEach((k) => {
      const g = grouped[k];
      g.avgMs = g.count > 0 ? Math.round((g.totalMs / g.count) * 100) / 100 : 0;
      g.totalMs = Math.round(g.totalMs * 100) / 100;
    });

    return {
      sampleCount: samples.length,
      groups: grouped,
      latest: samples.slice(-100),
    };
  }

  function clear() {
    spans.clear();
    samples.length = 0;
  }

  return {
    start,
    end,
    markRender,
    snapshot,
    clear,
  };
}
