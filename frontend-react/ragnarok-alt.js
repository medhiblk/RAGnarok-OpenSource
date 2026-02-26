const STORAGE_KEY = "ragnarok_alt_api_base";

const state = {
  apiBase: normalizeBase(localStorage.getItem(STORAGE_KEY) || window.location.origin),
  lastJobId: "",
  lastDocumentId: "",
};

const el = {
  apiBase: document.getElementById("api-base"),
  healthPill: document.getElementById("health-pill"),
  healthText: document.getElementById("health-text"),
  saveBase: document.getElementById("save-base"),
  checkHealth: document.getElementById("check-health"),
  question: document.getElementById("question"),
  provider: document.getElementById("provider"),
  model: document.getElementById("model"),
  role: document.getElementById("role"),
  runQuery: document.getElementById("run-query"),
  clearOutput: document.getElementById("clear-output"),
  queryStatus: document.getElementById("query-status"),
  answerBox: document.getElementById("answer-box"),
  metaBox: document.getElementById("meta-box"),
  evidenceTableBody: document.querySelector("#evidence-table tbody"),
  auditTableBody: document.querySelector("#audit-table tbody"),
  kpiTableBody: document.querySelector("#kpi-table tbody"),
  ingestKey: document.getElementById("ingest-key"),
  pdfFile: document.getElementById("pdf-file"),
  uploadPdf: document.getElementById("upload-pdf"),
  refreshJob: document.getElementById("refresh-job"),
  ingestStatus: document.getElementById("ingest-status"),
  samples: Array.from(document.querySelectorAll(".sample")),
};

init();

function init() {
  el.apiBase.value = state.apiBase;

  el.saveBase.addEventListener("click", onSaveBase);
  el.checkHealth.addEventListener("click", onCheckHealth);
  el.runQuery.addEventListener("click", onRunQuery);
  el.clearOutput.addEventListener("click", onClearOutput);
  el.uploadPdf.addEventListener("click", onUploadPdf);
  el.refreshJob.addEventListener("click", onRefreshJob);
  el.samples.forEach((btn) => {
    btn.addEventListener("click", () => {
      el.question.value = btn.dataset.q || "";
      el.question.focus();
    });
  });

  onCheckHealth();
}

function endpoints() {
  const base = state.apiBase.replace(/\/+$/, "");
  return {
    health: `${base}/health`,
    query: `${base}/query`,
    ingest: `${base}/v1/documents`,
    jobs: `${base}/v1/jobs`,
    docs: `${base}/v1/documents`,
  };
}

function normalizeBase(value) {
  return (value || "").trim().replace(/\/+$/, "") || window.location.origin;
}

function setPill(text, ok = true) {
  el.healthPill.textContent = text;
  el.healthPill.classList.toggle("status-ok", ok);
  el.healthPill.classList.toggle("status-error", !ok);
}

function setStatus(node, text, ok = true) {
  node.textContent = text || "";
  node.classList.toggle("status-ok", ok);
  node.classList.toggle("status-error", !ok);
}

function onSaveBase() {
  state.apiBase = normalizeBase(el.apiBase.value);
  el.apiBase.value = state.apiBase;
  localStorage.setItem(STORAGE_KEY, state.apiBase);
  setStatus(el.healthText, `Backend URL saved: ${state.apiBase}`, true);
}

async function onCheckHealth() {
  setPill("Checking...", true);
  try {
    const res = await fetch(endpoints().health, { method: "GET" });
    const payload = await readJsonSafe(res);
    if (!res.ok) throw new Error(payload?.detail || `HTTP ${res.status}`);

    const llm = payload?.llm_active_provider || payload?.llm_model || "unknown";
    const vec = payload?.vector_engine || "unknown";
    setPill("Backend Ready", true);
    setStatus(el.healthText, `LLM: ${llm} | Vector: ${vec} | DB: ${payload?.structured_db_path || "-"}`, true);
  } catch (err) {
    setPill("Backend Offline", false);
    setStatus(el.healthText, String(err.message || err), false);
  }
}

async function onRunQuery() {
  const question = (el.question.value || "").trim();
  if (!question) {
    setStatus(el.queryStatus, "Please enter a question.", false);
    return;
  }

  setStatus(el.queryStatus, "Running query...", true);
  clearTables();

  const body = {
    question,
    analysis_role: (el.role.value || "").trim() || undefined,
    llm_provider: (el.provider.value || "").trim() || undefined,
    llm_model: (el.model.value || "").trim() || undefined,
  };

  const started = performance.now();
  try {
    const res = await fetch(endpoints().query, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    const payload = await readJsonSafe(res);
    if (!res.ok) {
      const msg = payload?.detail?.message || payload?.detail || payload?.message || `HTTP ${res.status}`;
      throw new Error(msg);
    }

    renderQueryResult(payload, performance.now() - started);
    setStatus(el.queryStatus, "Query completed.", true);
  } catch (err) {
    setStatus(el.queryStatus, String(err.message || err), false);
    el.answerBox.textContent = "Query failed.";
    el.metaBox.textContent = "";
  }
}

function renderQueryResult(payload, localMs) {
  el.answerBox.textContent = payload?.response || "No answer.";

  const backend = payload?.backend_metrics || {};
  const intent = payload?.intent || "unknown";
  const provider = payload?.llm_provider || "default";
  const model = payload?.llm_model || "default";
  const total = Number(payload?.duration_ms || backend?.total_ms || localMs || 0).toFixed(2);
  el.metaBox.textContent = `intent=${intent} | provider=${provider} | model=${model} | total_ms=${total}`;

  renderEvidence(payload?.evidence || []);
  renderAudit(payload?.audit_report || {});
  renderKpis(payload?.metrics_details || {});
}

function renderEvidence(rows) {
  if (!Array.isArray(rows) || !rows.length) {
    el.evidenceTableBody.innerHTML = "<tr><td colspan='2'>No evidence.</td></tr>";
    return;
  }

  el.evidenceTableBody.innerHTML = rows
    .map((row) => `<tr><td>${escapeHtml(row?.id || "-")}</td><td>${escapeHtml(row?.source || "-")}</td></tr>`)
    .join("");
}

function renderAudit(report) {
  const findings = Array.isArray(report?.findings) ? report.findings : [];
  if (!findings.length) {
    el.auditTableBody.innerHTML = "<tr><td colspan='4'>No findings.</td></tr>";
    return;
  }

  el.auditTableBody.innerHTML = findings
    .map((f) => {
      return `<tr>
        <td>${escapeHtml(String(f?.severity || "-").toUpperCase())}</td>
        <td>${escapeHtml(f?.metric || "-")}</td>
        <td>${escapeHtml(f?.period || "-")}</td>
        <td>${escapeHtml(f?.message || "-")}</td>
      </tr>`;
    })
    .join("");
}

function renderKpis(metricsDetails) {
  const rows = [];
  for (const [period, metrics] of Object.entries(metricsDetails || {})) {
    for (const [metric, details] of Object.entries(metrics || {})) {
      rows.push({
        period,
        metric,
        value: details?.display ?? details?.value ?? "-",
        unit: details?.unit || "-",
        source: details?.source || "-",
      });
    }
  }

  if (!rows.length) {
    el.kpiTableBody.innerHTML = "<tr><td colspan='5'>No structured KPI rows.</td></tr>";
    return;
  }

  el.kpiTableBody.innerHTML = rows
    .map((r) => {
      return `<tr>
        <td>${escapeHtml(r.period)}</td>
        <td>${escapeHtml(r.metric)}</td>
        <td>${escapeHtml(String(r.value))}</td>
        <td>${escapeHtml(r.unit)}</td>
        <td>${escapeHtml(r.source)}</td>
      </tr>`;
    })
    .join("");
}

function clearTables() {
  el.evidenceTableBody.innerHTML = "";
  el.auditTableBody.innerHTML = "";
  el.kpiTableBody.innerHTML = "";
}

function onClearOutput() {
  el.answerBox.textContent = "No answer yet.";
  el.metaBox.textContent = "";
  setStatus(el.queryStatus, "", true);
  clearTables();
}

async function onUploadPdf() {
  const file = el.pdfFile.files?.[0];
  if (!file) {
    setStatus(el.ingestStatus, "Select a PDF file first.", false);
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  const headers = {};
  const ingestKey = (el.ingestKey.value || "").trim();
  if (ingestKey) headers["x-ingest-key"] = ingestKey;

  setStatus(el.ingestStatus, "Uploading PDF...", true);
  try {
    const res = await fetch(endpoints().ingest, {
      method: "POST",
      headers,
      body: formData,
    });
    const payload = await readJsonSafe(res);
    if (!res.ok) {
      const msg = payload?.detail || payload?.message || `HTTP ${res.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }

    state.lastJobId = payload?.job_id || "";
    state.lastDocumentId = payload?.document_id || "";
    setStatus(
      el.ingestStatus,
      `Queued: job=${state.lastJobId || "-"} | document=${state.lastDocumentId || "-"} | status=${payload?.status || "-"}`,
      true
    );
  } catch (err) {
    setStatus(el.ingestStatus, String(err.message || err), false);
  }
}

async function onRefreshJob() {
  if (!state.lastJobId) {
    setStatus(el.ingestStatus, "No job id yet. Upload a PDF first.", false);
    return;
  }

  const headers = {};
  const ingestKey = (el.ingestKey.value || "").trim();
  if (ingestKey) headers["x-ingest-key"] = ingestKey;

  try {
    const jobRes = await fetch(`${endpoints().jobs}/${encodeURIComponent(state.lastJobId)}`, { headers });
    const jobPayload = await readJsonSafe(jobRes);
    if (!jobRes.ok) {
      const msg = jobPayload?.detail || `Job HTTP ${jobRes.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }

    let line = `Job ${jobPayload?.job_id}: ${jobPayload?.status}`;
    if (state.lastDocumentId) {
      const docRes = await fetch(`${endpoints().docs}/${encodeURIComponent(state.lastDocumentId)}`, { headers });
      const docPayload = await readJsonSafe(docRes);
      if (docRes.ok) {
        line += ` | Document ${docPayload?.document_id}: ${docPayload?.status}`;
      }
    }

    setStatus(el.ingestStatus, line, true);
  } catch (err) {
    setStatus(el.ingestStatus, String(err.message || err), false);
  }
}

async function readJsonSafe(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
