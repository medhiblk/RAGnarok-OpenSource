import React, { memo, useCallback, useEffect, useMemo, useReducer, useRef, useState } from "https://esm.sh/react@18.3.1";
import { createRoot } from "https://esm.sh/react-dom@18.3.1/client";
import htm from "https://esm.sh/htm@3.1.1";
import { createRuntimeLogger } from "./runtime/logger.js";
import { createPerfTracker } from "./runtime/perf.js";
import { createRequestPipeline } from "./runtime/request-pipeline.js";
const html = htm.bind(React.createElement);

const CFG = window.__RAGNAROK_CONFIG__ || {};
const STORAGE_KEY = "rai_api_base";
const LANG_KEY = "rai_lang";
const COOKIE_KEY = "rai_cookie_consent";
const PROVIDER_KEY = "rai_provider";
const MODEL_KEY = "rai_model";
const VECTOR_ENGINE_KEY = "rai_vector_engine";
const SESSION_KEY = "rai_session_id";

function normalizeBasePath(basePath) {
  const raw = String(basePath || "").trim();
  if (!raw) return "";
  const withLeadingSlash = raw.startsWith("/") ? raw : `/${raw}`;
  return withLeadingSlash.replace(/\/+$/, "");
}

function detectAppBasePath(pathname, configuredBasePath) {
  const fromConfig = normalizeBasePath(configuredBasePath);
  if (fromConfig) return fromConfig;

  const current = String(pathname || "");
  if (current === "/ragnarok" || current.startsWith("/ragnarok/")) return "/ragnarok";
  return "";
}

function withBasePath(basePath, routePath) {
  const path = String(routePath || "/");
  if (!basePath) return path;
  if (path === "/") return basePath;
  return `${basePath}${path}`;
}

function stripBasePath(pathname, basePath) {
  const raw = String(pathname || "").replace(/\/+$/, "") || "/";
  if (!basePath) return raw;
  if (raw === basePath) return "/";
  if (raw.startsWith(`${basePath}/`)) return raw.slice(basePath.length) || "/";
  return raw;
}

function inferDefaultApiBase(configuredApiBase) {
  const configured = String(configuredApiBase || "").trim();
  if (configured) return configured;
  throw new Error("Missing required window.__RAGNAROK_CONFIG__.apiBase");
}

const APP_BASE_PATH = detectAppBasePath(window.location.pathname, CFG.basePath);
const DEFAULT_API_BASE = inferDefaultApiBase(CFG.apiBase);

const VIEW_TO_PATH = Object.freeze({
  landing: withBasePath(APP_BASE_PATH, "/"),
  hub: withBasePath(APP_BASE_PATH, "/demo"),
  workspace: withBasePath(APP_BASE_PATH, "/workspace"),
});

const RUNTIME_LOGGER = createRuntimeLogger({ enabled: true, consoleMirror: false, maxEntries: 2500 });
const RUNTIME_PERF = createPerfTracker({ logger: RUNTIME_LOGGER, maxSamples: 3000 });
const QUERY_DIAGNOSTICS = {
  maxEntries: 250,
  order: [],
  bySeq: {},
  summary: {
    staleRejected: 0,
    aborted: 0,
    timeout: 0,
    failed: 0,
    succeeded: 0,
  },
  polling: {
    cycles: 0,
    cyclesWhileQueryLoading: 0,
    lastCycleReason: "",
    lastCycleStart: "",
    lastCycleEnd: "",
    lastFailure: null,
  },
  providerDebounce: {
    lastProviderSelectAt: "",
    lastProviderAppliedAt: "",
    lastModelInputAt: "",
    lastModelAppliedAt: "",
  },
};

function nowIso() {
  return new Date().toISOString();
}

function round2(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.round(n * 100) / 100;
}

function ensureQueryDiagnostic(seq) {
  const key = String(seq);
  if (!QUERY_DIAGNOSTICS.bySeq[key]) {
    QUERY_DIAGNOSTICS.bySeq[key] = {
      seq: Number(seq),
      startTs: "",
      responseTs: "",
      commitTs: "",
      staleRejectTs: "",
      startPerfMs: 0,
      responsePerfMs: 0,
      commitPerfMs: 0,
      durationMs: 0,
      httpDurationMs: 0,
      httpTotalDurationMs: 0,
      retryCount: 0,
      attemptCount: 0,
      timeoutReason: "",
      abortReason: "",
      category: "",
      traceId: "",
      status: null,
      baseVersion: 0,
      provider: "",
      model: "",
      pollingAtStart: false,
      pollingOverlap: false,
      staleRejected: false,
      staleReason: "",
      commitState: "",
      timelinePrinted: false,
      notes: [],
    };
    QUERY_DIAGNOSTICS.order.push(key);
    while (QUERY_DIAGNOSTICS.order.length > QUERY_DIAGNOSTICS.maxEntries) {
      const oldest = QUERY_DIAGNOSTICS.order.shift();
      if (oldest) delete QUERY_DIAGNOSTICS.bySeq[oldest];
    }
  }
  return QUERY_DIAGNOSTICS.bySeq[key];
}

function addQueryDiagnosticNote(seq, note) {
  if (!Number.isFinite(Number(seq)) || Number(seq) <= 0) return;
  const entry = ensureQueryDiagnostic(seq);
  entry.notes.push({ ts: nowIso(), note: String(note || "") });
  if (entry.notes.length > 25) {
    entry.notes = entry.notes.slice(entry.notes.length - 25);
  }
}

function markQueryDiagnostic(seq, patch) {
  const entry = ensureQueryDiagnostic(seq);
  Object.assign(entry, patch || {});
  return entry;
}

function buildQueryTimelineLine(entry) {
  const duration = entry.commitPerfMs && entry.startPerfMs
    ? round2(entry.commitPerfMs - entry.startPerfMs)
    : entry.responsePerfMs && entry.startPerfMs
      ? round2(entry.responsePerfMs - entry.startPerfMs)
      : 0;

  const response = entry.responseTs || "-";
  const commit = entry.commitTs || "-";
  const start = entry.startTs || "-";
  const retries = Number.isFinite(entry.retryCount) ? entry.retryCount : "-";
  const http = entry.httpDurationMs ? `${entry.httpDurationMs}ms` : "-";
  const httpTotal = entry.httpTotalDurationMs ? `${entry.httpTotalDurationMs}ms` : "-";
  const timeoutReason = entry.timeoutReason || "-";
  const stale = entry.staleRejected ? "1" : "0";

  return `[QUERY TIMELINE] seq=${entry.seq} start=${start} response=${response} commit=${commit} duration=${duration}ms http=${http} total_http=${httpTotal} retries=${retries} timeout_reason=${timeoutReason} stale_rejected=${stale}`;
}

function emitQueryTimeline(seq, force = false) {
  const entry = ensureQueryDiagnostic(seq);
  const canPrint = force || (!entry.timelinePrinted && !!entry.commitTs);
  if (!canPrint) return;
  entry.timelinePrinted = true;
  entry.durationMs = entry.commitPerfMs && entry.startPerfMs
    ? round2(entry.commitPerfMs - entry.startPerfMs)
    : entry.responsePerfMs && entry.startPerfMs
      ? round2(entry.responsePerfMs - entry.startPerfMs)
      : 0;
  console.debug(buildQueryTimelineLine(entry));
}

function getQueryDiagnosticsSnapshot() {
  const timelines = QUERY_DIAGNOSTICS.order
    .map((key) => QUERY_DIAGNOSTICS.bySeq[key])
    .filter(Boolean)
    .map((entry) => ({ ...entry, notes: Array.isArray(entry.notes) ? entry.notes.slice() : [] }));

  return {
    summary: { ...QUERY_DIAGNOSTICS.summary },
    polling: { ...QUERY_DIAGNOSTICS.polling },
    providerDebounce: { ...QUERY_DIAGNOSTICS.providerDebounce },
    timelines,
    latest: timelines.length > 0 ? timelines[timelines.length - 1] : null,
  };
}

function clearQueryDiagnostics() {
  QUERY_DIAGNOSTICS.order = [];
  QUERY_DIAGNOSTICS.bySeq = {};
  QUERY_DIAGNOSTICS.summary = {
    staleRejected: 0,
    aborted: 0,
    timeout: 0,
    failed: 0,
    succeeded: 0,
  };
  QUERY_DIAGNOSTICS.polling = {
    cycles: 0,
    cyclesWhileQueryLoading: 0,
    lastCycleReason: "",
    lastCycleStart: "",
    lastCycleEnd: "",
    lastFailure: null,
  };
  QUERY_DIAGNOSTICS.providerDebounce = {
    lastProviderSelectAt: "",
    lastProviderAppliedAt: "",
    lastModelInputAt: "",
    lastModelAppliedAt: "",
  };
}

/* ─── Translations ──────────────────────── */
const T = {
  fr: {
    navProduct: "Produit", navUseCases: "Use Cases",
    tryDemo: "Try Demo →", backBtn: "← Retour",
    heroBadge: "Financial AI Analyst — Dataset Tesla 2010–2024",
    heroH1a: "Posez vos questions financières.",
    heroEm: "preuves instantanées.",
    heroSub: "Interrogez 76 rapports Tesla avec citations exactes. Résultats sourcés, page par page. Toujours.",
    heroSub2: "Surface de raisonnement contrôlée avec sorties traçables et liées aux sources.",
    cta1: "Try Tesla Demo →", cta2: "Upload my PDFs",
    metrics: [
      { v: "76", s: "", l: "Rapports analysables", n: "10-K & Shareholder Letters" },
      { v: "14", s: " ans", l: "Historique complet", n: "2010 – 2024" },
      { v: "~600", s: " h", l: "De recherche évitées", n: "Estimation · ~4 min/page" },
    ],
    howLabel: "Comment ça marche", howH2: "Trois étapes. Aucune configuration.",
    steps: [
      { n: "1", title: "Indexez", body: "Chargez vos PDF ou utilisez la base Tesla prête à l'emploi." },
      { n: "2", title: "Interrogez", body: "Posez votre question en langage naturel. Comparez, cherchez, auditez." },
      { n: "3", title: "Vérifiez", body: "Chaque réponse cite la page et le document source exact." },
    ],
    forLabel: "Pour qui", forH2: "Conçu pour l'exigence métier",
    forWho: ["Analystes Equity & Research", "CFOs & Équipes FP&A", "Gérants de Portefeuilles", "Consultants en Stratégie"],
    ucLabel: "Use Cases", ucH2: "Ce que vous pouvez faire maintenant",
    uc: [
      { i: "📊", t: "Comparaison multi-périodes", d: "Comparez une marge brute sur 3 ans en quelques mots." },
      { i: "🔍", t: "Audit de nouveaux risques", d: "Identifiez les nouveaux facteurs de risque dans le dernier 10-K." },
      { i: "💬", t: "Analyse du discours", d: "Suivez l'évolution du ton du management sur 5 ans." },
      { i: "⚡", t: "KPI instantané", d: "Trouvez une marge trimestrielle précise sans ouvrir un PDF." },
      { i: "🎓", t: "Onboarding junior", d: "Maîtriser 14 ans d'historique Tesla en une journée." },
    ],
    ctaBandH2: "Prêt à tester ?", ctaBandSub: "Aucun compte requis. La démo Tesla est disponible immédiatement.",
    footerCopy: "© 2025 BAI Tech Studio",
    cookieText: "Nous utilisons des cookies pour améliorer votre expérience.",
    cookieAccept: "Accepter", cookieDecline: "Refuser",
    cookieLink: "En savoir plus",
    hubH1: "Choisissez votre dataset",
    hubSub: "Utilisez la base Tesla pré-indexée ou importez vos propres documents financiers.",
    hubPurposeLabel: "Objectif",
    hubPurpose: "Évaluation contrôlée d'un raisonnement financier ancré. Cet environnement ne représente pas un workflow confidentiel de production.",
    hubTrustNotice: "Trust Notice: corpus Tesla public uniquement. Mode cloud query-only sans rétention de documents clients.",
    teslaTitle: "Explore Tesla 2010–2024",
    teslaSub: "76 rapports SEC & Shareholder Letters pré-indexés. Aucune configuration.",
    teslaBtn: "Ouvrir le Workspace →",
    uploadTitle: "Upload your PDFs",
    uploadSub: "Importez vos propres rapports financiers.",
    dropText: "Glissez vos PDF ici",
    dropSub: "ou cliquez pour parcourir",
    extracting: "Extraction du contexte…",
    uploadReady: (n) => `${n} doc${n > 1 ? "s" : ""} prêt${n > 1 ? "s" : ""} · Ouvrir →`,
    constraints: "PDF uniquement · Max 50 MB · Max 10 fichiers · Max 500 pages/doc",
    historyLabel: "Historique uploads (session)",
    historyEmpty: "Aucun upload pour cette session.",
    wsNewAnalysis: "+ Nouvelle analyse",
    wsSrcExplorer: "Source Explorer",
    wsAnalysisMode: "Mode d'analyse",
    wsLLMTitle: "Source d'analyse",
    wsLLMNotConfigured: "Non configuré",
    wsLLMConfigured: "Disponible",
    wsModelLabel: "Modèle spécifique (optionnel)",
    wsModelPlaceholder: "Défaut du fournisseur",
    wsAdvanced: "Paramètres avancés",
    wsApiLabel: "URL Backend API",
    wsApiPlaceholder: "http://localhost:8000",
    wsApiHint: "Votre backend FastAPI (pas ce serveur statique)",
    wsRuntime: "Runtime",
    wsZeroTitle: "Que voulez-vous analyser ?",
    wsZeroSub: "Posez votre question ou choisissez une suggestion.",
    wsSendBtn: "Analyser", wsSending: "Analyse…",
    wsInputHint: "Entrée pour envoyer · Shift+Entrée pour nouvelle ligne",
    wsInputPlaceholder: "Comparez une marge, cherchez un risque, auditez le discours…",
    wsYou: "Vous", wsAssistant: "Analyste IA",
    wsLoading: "Extraction du contexte et synthèse de la réponse…",
    wsCopy: "Copier", wsCopied: "✓ Copié",
    wsEvidenceTitle: "Evidence & Audit Signal",
    wsEvidenceEmpty: "Lancez une analyse pour voir les sources et l'évaluation de confiance.",
    wsAuditLabel: "Audit Signal",
    wsHighTrust: "High Trust", wsAmbiguity: "Ambiguity", wsConflict: "Conflict",
    wsHighTrustDetail: "Sources concordantes. Aucune ambiguïté détectée.",
    wsPrimary: "Sources primaires", wsReferenced: "Sources référencées",
    wsKPITitle: "KPIs structurés",
    wsKPIPeriod: "Période", wsKPIMetric: "Métrique", wsKPIValue: "Valeur", wsKPISource: "Source",
    wsRoles: [
      { v: "equity_analyst", l: "Analyste Equity" },
      { v: "cfo", l: "CFO / Direction Financière" },
      { v: "hedge_fund_pm", l: "Gérant de Portefeuille" },
      { v: "auditor", l: "Auditeur Senior" },
    ],
    wsSuggestions: [
      "Quelle était la marge brute Tesla en 2024-Q4 et quelle source le confirme ?",
      "Compare operating margin 2023-Q4 vs 2022-Q4 avec preuves exactes.",
      "Identifie les nouveaux facteurs de risque ajoutés dans le 10-K 2024 vs 2023.",
    ],
    wsConversionMessage: "Si cette évaluation s'aligne avec votre workflow, Tesla RAGNAROK peut être déployé dans votre périmètre d'infrastructure. Un walkthrough d'architecture technique peut être fourni sur demande.",
    errBadEndpoint: "⚠ Le backend renvoie HTTP 404/405/501. Assurez-vous que l'URL pointe vers votre FastAPI et non vers ce serveur statique.",
    errGeneric: "Erreur lors de la requête.",
    errApiUnavailable: "Service temporairement indisponible. Vous pouvez continuer à consulter les sources existantes.",
    errRequestTimeout: "La requête prend trop de temps. Veuillez réessayer.",
    errUnknownRecoverable: "Une erreur temporaire est survenue. Réessayez dans un instant.",
    errRateLimited: "Trop de requêtes en cours. Veuillez patienter puis réessayer.",
    errBadRequest: "La requête est invalide. Reformulez la question puis réessayez.",
    errServer: "Le backend a rencontré une erreur. Réessayez dans quelques instants.",
    errUploadValidation: "Fichier rejeté. Importez un PDF valide respectant les limites.",
    errEmptyEvidence: "Aucune preuve source n'a été renvoyée pour cette réponse.",
    errStaleResponse: "Réponse ignorée car une requête plus récente est déjà active.",
    errAborted: "La requête précédente a été interrompue par une nouvelle action.",
  },
  en: {
    navProduct: "Product", navUseCases: "Use Cases",
    tryDemo: "Try Demo →", backBtn: "← Back",
    heroBadge: "Financial AI Analyst — Tesla Dataset 2010–2024",
    heroH1a: "Ask financial questions.",
    heroEm: "instant evidence.",
    heroSub: "Query 76 Tesla reports with exact citations. Sourced results, page by page. Always.",
    heroSub2: "Controlled reasoning surface with evidence-linked, traceable outputs.",
    cta1: "Try Tesla Demo →", cta2: "Upload my PDFs",
    metrics: [
      { v: "76", s: "", l: "Analysable Reports", n: "10-K & Shareholder Letters" },
      { v: "14", s: " yrs", l: "Full History", n: "2010 – 2024" },
      { v: "~600", s: " h", l: "Research Hours Saved", n: "Estimate · ~4 min/page" },
    ],
    howLabel: "How it works", howH2: "Three steps. Zero setup.",
    steps: [
      { n: "1", title: "Index", body: "Upload your PDFs or use the ready-to-go Tesla dataset. No configuration needed." },
      { n: "2", title: "Ask", body: "Ask anything in plain language. Compare, search, audit financial data." },
      { n: "3", title: "Verify", body: "Every answer cites the exact page and source document." },
    ],
    forLabel: "Who is it for", forH2: "Built for financial rigor",
    forWho: ["Equity & Research Analysts", "CFOs & FP&A Teams", "Portfolio Managers", "Strategy Consultants"],
    ucLabel: "Use Cases", ucH2: "What you can do right now",
    uc: [
      { i: "📊", t: "Multi-period Comparison", d: "Compare a gross margin over 3 years in plain words." },
      { i: "🔍", t: "New Risk Audit", d: "Automatically identify new risk factors added in the latest 10-K." },
      { i: "💬", t: "Management Tone Analysis", d: "Track how management's language evolved over 5 years." },
      { i: "⚡", t: "Instant KPI Lookup", d: "Find a precise quarterly operating margin without opening a PDF." },
      { i: "🎓", t: "Junior Analyst Onboarding", d: "Master 14 years of Tesla history in a single workday." },
    ],
    ctaBandH2: "Ready to test?", ctaBandSub: "No account needed. Tesla demo is available immediately.",
    footerCopy: "© 2025 BAI Tech Studio",
    cookieText: "We use cookies to improve your experience.",
    cookieAccept: "Accept", cookieDecline: "Decline",
    cookieLink: "Learn more",
    hubH1: "Choose your dataset",
    hubSub: "Use the pre-indexed Tesla base or import your own financial documents.",
    hubPurposeLabel: "Purpose",
    hubPurpose: "Controlled evaluation of grounded financial reasoning. This environment does not represent a production confidential workflow.",
    hubTrustNotice: "Trust Notice: public Tesla filings only. Cloud demo runs in query-only mode with no customer document retention.",
    teslaTitle: "Explore Tesla 2010–2024",
    teslaSub: "76 pre-indexed SEC reports & Shareholder Letters. No setup required.",
    teslaBtn: "Open Workspace →",
    uploadTitle: "Upload your PDFs",
    uploadSub: "Import your own financial reports and make them queryable.",
    dropText: "Drop your PDFs here",
    dropSub: "or click to browse",
    extracting: "Extracting financial context…",
    uploadReady: (n) => `${n} doc${n > 1 ? "s" : ""} ready · Open →`,
    constraints: "PDF only · Max 50 MB · Max 10 files · Max 500 pages/doc",
    historyLabel: "Upload history (session)",
    historyEmpty: "No uploads this session.",
    wsNewAnalysis: "+ New Analysis",
    wsSrcExplorer: "Source Explorer",
    wsAnalysisMode: "Analysis Mode",
    wsLLMTitle: "Analysis Source",
    wsLLMNotConfigured: "Not configured",
    wsLLMConfigured: "Available",
    wsModelLabel: "Specific model (optional)",
    wsModelPlaceholder: "Provider default",
    wsAdvanced: "Advanced Settings",
    wsApiLabel: "Backend API URL",
    wsApiPlaceholder: "http://localhost:8000",
    wsApiHint: "Your FastAPI backend (not this static server)",
    wsRuntime: "Runtime",
    wsZeroTitle: "What would you like to analyze?",
    wsZeroSub: "Ask a question or pick a suggestion below.",
    wsSendBtn: "Analyze", wsSending: "Analyzing…",
    wsInputHint: "Enter to send · Shift+Enter for new line",
    wsInputPlaceholder: "Compare a margin, find a risk factor, audit management tone…",
    wsYou: "You", wsAssistant: "AI Analyst",
    wsLoading: "Retrieving evidence and synthesizing answer…",
    wsCopy: "Copy", wsCopied: "✓ Copied",
    wsEvidenceTitle: "Evidence & Audit Signal",
    wsEvidenceEmpty: "Run an analysis to see the exact sources and trust evaluation used to build the answer.",
    wsAuditLabel: "Audit Signal",
    wsHighTrust: "High Trust", wsAmbiguity: "Ambiguity", wsConflict: "Conflict",
    wsHighTrustDetail: "Concordant sources. No ambiguity detected.",
    wsPrimary: "Primary Sources", wsReferenced: "Referenced Sources",
    wsKPITitle: "Structured KPIs",
    wsKPIPeriod: "Period", wsKPIMetric: "Metric", wsKPIValue: "Value", wsKPISource: "Source",
    wsRoles: [
      { v: "equity_analyst", l: "Equity Analyst" },
      { v: "cfo", l: "CFO / Finance Director" },
      { v: "hedge_fund_pm", l: "Portfolio Manager" },
      { v: "auditor", l: "Senior Auditor" },
    ],
    wsSuggestions: [
      "What was Tesla's gross margin in 2024-Q4 and what source confirms it?",
      "Compare operating margin 2023-Q4 vs 2022-Q4 with exact evidence.",
      "Identify new risk factors added in the 2024 10-K compared to 2023.",
    ],
    wsConversionMessage: "If this evaluation aligns with your workflow, Tesla RAGNAROK can be deployed within your infrastructure perimeter. A technical architecture walkthrough can be provided on request.",
    errBadEndpoint: "⚠ Backend returned HTTP 404/405/501. Make sure the URL points to your FastAPI server, not this static file server.",
    errGeneric: "Request failed.",
    errApiUnavailable: "Service temporarily unavailable. You can continue reviewing existing sources.",
    errRequestTimeout: "The request took too long. Please retry.",
    errUnknownRecoverable: "A temporary error occurred. Please retry shortly.",
    errRateLimited: "Too many requests are being processed. Please wait and retry.",
    errBadRequest: "The request is invalid. Refine the question and retry.",
    errServer: "The backend encountered an error. Please retry in a moment.",
    errUploadValidation: "File rejected. Upload a valid PDF within the limits.",
    errEmptyEvidence: "No source evidence was returned for this answer.",
    errStaleResponse: "Response discarded because a newer request is already active.",
    errAborted: "The previous request was cancelled by a newer action.",
  },
};

const SOURCE_GROUPS = [
  { id: "10k", name_fr: "10-K Annual Reports", name_en: "10-K Annual Reports", desc: "16 docs · 2010–2024", checked: true },
  { id: "letters", name_fr: "Shareholder Letters", name_en: "Shareholder Letters", desc: "60 docs · Q1 2011–Q4 2024", checked: true },
];

const PROVIDER_MODEL_PRESETS = Object.freeze({
  deepseek: ["deepseek-reasoner", "deepseek-chat", "deepseek-coder"],
  groq: ["mixtral-8x7b-32768", "llama-3.1-70b-versatile", "llama-3.1-8b-instant"],
  qwen: ["qwen-plus", "qwen-turbo", "qwen2.5-72b-instruct"],
  mistral: ["mistral-small-latest", "mistral-medium-latest", "mistral-large-latest"],
  ollama: ["qwen2.5:14b-instruct", "llama3.1:8b", "mistral:7b"],
});

/* ─── Runtime Types & Helpers ───────────────── */
function safeLocalStorageGet(key, fallback = "") {
  try {
    const value = localStorage.getItem(key);
    if (value == null) return fallback;
    return value;
  } catch (_) {
    return fallback;
  }
}

function safeLocalStorageSet(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch (_) {
    // ignore storage errors
  }
}

function resolveViewFromPath(pathname) {
  const raw = stripBasePath(pathname, APP_BASE_PATH);
  if (raw === "/demo" || raw.endsWith("/demo")) return "hub";
  if (raw === "/workspace" || raw.endsWith("/workspace")) return "workspace";
  return "landing";
}

function resolvePathFromView(view) {
  if (view === "hub") return VIEW_TO_PATH.hub;
  if (view === "workspace") return VIEW_TO_PATH.workspace;
  return VIEW_TO_PATH.landing;
}

function normalizeLocale(value) {
  return value === "en" ? "en" : "fr";
}

function createId(prefix = "id") {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 9)}`;
}

function getOrCreateSessionId() {
  const existing = safeLocalStorageGet(SESSION_KEY, "").trim();
  if (existing) return existing;
  const created = createId("session");
  safeLocalStorageSet(SESSION_KEY, created);
  return created;
}

function errorCategoryToI18nKey(category) {
  if (category === "API_UNAVAILABLE") return "errApiUnavailable";
  if (category === "API_NOT_IMPLEMENTED_501") return "errBadEndpoint";
  if (category === "TIMEOUT") return "errRequestTimeout";
  if (category === "RATE_LIMITED") return "errRateLimited";
  if (category === "BAD_REQUEST") return "errBadRequest";
  if (category === "SERVER_ERROR") return "errServer";
  if (category === "UPLOAD_VALIDATION") return "errUploadValidation";
  if (category === "EMPTY_EVIDENCE") return "errEmptyEvidence";
  if (category === "STALE_RESPONSE") return "errStaleResponse";
  if (category === "ABORTED") return "errAborted";
  return "errUnknownRecoverable";
}

function mapRuntimeErrorForUI(error, t) {
  const category = error && error.category ? String(error.category) : "UNKNOWN_RECOVERABLE";
  const key = error && error.userMessageKey ? String(error.userMessageKey) : errorCategoryToI18nKey(category);
  const translated = t && t[key] ? t[key] : (t && t.errGeneric ? t.errGeneric : "Request failed.");

  return {
    id: createId("alert"),
    scope: "query",
    category,
    key,
    message: translated,
    technicalMessage: error && error.message ? String(error.message) : "",
    traceId: error && error.traceId ? String(error.traceId) : "",
    status: Number.isFinite(error && error.status) ? Number(error.status) : null,
  };
}

function serializeRuntimeError(error) {
  return {
    category: error && error.category ? String(error.category) : "UNKNOWN_RECOVERABLE",
    message: error && error.message ? String(error.message) : "Unknown recoverable error",
    key: error && error.userMessageKey ? String(error.userMessageKey) : "errUnknownRecoverable",
    traceId: error && error.traceId ? String(error.traceId) : "",
    status: Number.isFinite(error && error.status) ? Number(error.status) : null,
  };
}

function loadBootPreferences() {
  return {
    lang: normalizeLocale(safeLocalStorageGet(LANG_KEY, "fr")),
    cookieConsent: safeLocalStorageGet(COOKIE_KEY, "") || "",
    apiBase: normalizeBase(CFG.apiBase || safeLocalStorageGet(STORAGE_KEY, DEFAULT_API_BASE) || DEFAULT_API_BASE),
    provider: safeLocalStorageGet(PROVIDER_KEY, "") || "",
    model: safeLocalStorageGet(MODEL_KEY, "") || "",
    vectorEngine: safeLocalStorageGet(VECTOR_ENGINE_KEY, "optimized") || "optimized",
  };
}

function validateProviderAgainstOptions(preferredProvider, preferredModel, options, activeProvider) {
  const list = Array.isArray(options) ? options : [];
  const configured = list.filter((item) => item && item.configured);

  let provider = preferredProvider || "";
  if (!provider || !configured.some((item) => item.provider === provider)) {
    if (activeProvider && configured.some((item) => item.provider === activeProvider)) {
      provider = activeProvider;
    } else {
      provider = configured.length > 0 ? configured[0].provider : "";
    }
  }

  let model = preferredModel || "";
  const selected = list.find((item) => item.provider === provider);
  if ((!model || typeof model !== "string") && selected && selected.default_model) {
    model = selected.default_model;
  }

  return {
    provider,
    model,
    options: list,
  };
}

function normalizeLlmOptionsPayload(payload) {
  const safePayload = payload && typeof payload === "object" ? payload : {};
  const options = Array.isArray(safePayload.options) ? safePayload.options : [];
  const primary = Array.isArray(safePayload.primary) ? safePayload.primary : [];
  const advanced = Array.isArray(safePayload.advanced) ? safePayload.advanced : [];
  return {
    activeProvider: safePayload.active_provider || "",
    options,
    modelCatalog: { primary, advanced },
  };
}

function buildModelOptions(provider, llmOptions, modelDraft, modelCatalog, tier = "primary") {
  const selectedProvider = String(provider || "").trim();
  if (!selectedProvider) return [];
  const normalizedTier = tier === "advanced" ? "advanced" : "primary";
  const option = (Array.isArray(llmOptions) ? llmOptions : []).find((item) => item && item.provider === selectedProvider);
  if (!option || !option.configured) return [];

  const catalog = modelCatalog && typeof modelCatalog === "object" ? modelCatalog : { primary: [], advanced: [] };
  const tierRows = Array.isArray(catalog[normalizedTier]) ? catalog[normalizedTier] : [];
  const entries = tierRows.filter((item) => (
    item
    && item.provider === selectedProvider
    && item.available === true
  ));

  const defaultModel = option && option.default_model ? String(option.default_model) : "";
  const providerKey = selectedProvider.toLowerCase();
  const preset = Array.isArray(PROVIDER_MODEL_PRESETS[providerKey]) ? PROVIDER_MODEL_PRESETS[providerKey] : [];
  const values = [];

  entries.forEach((item) => {
    const value = String(item.model_key || item.model_name || "").trim();
    if (!value || values.find((row) => row.value === value)) return;
    values.push({
      value,
      label: item.label ? `${item.label} (${item.model_name})` : value,
    });
  });

  if (defaultModel && !values.find((row) => row.value === defaultModel)) {
    values.unshift({
      value: defaultModel,
      label: `${defaultModel} (default)`,
    });
  }

  preset.forEach((name) => {
    if (!name || values.find((row) => row.value === name)) return;
    values.push({
      value: name,
      label: name,
    });
  });

  const custom = String(modelDraft || "").trim();
  if (custom && !values.find((row) => row.value === custom)) {
    values.unshift({
      value: custom,
      label: `${custom} (custom)`,
    });
  }

  return values;
}

function getLastAssistantMessage(messages) {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i] && messages[i].role === "assistant") return messages[i];
  }
  return null;
}

function normalizeAssistantMessage(payload) {
  const metricsDetails = payload && typeof payload.metrics_details === "object" && payload.metrics_details
    ? payload.metrics_details
    : {};
  const metricsRows = flattenMetrics(metricsDetails);

  return {
    id: payload && payload.request_id ? String(payload.request_id) : createId("assistant"),
    role: "assistant",
    answer: payload && payload.response ? String(payload.response) : "",
    intent: payload && payload.intent ? String(payload.intent) : "",
    sources: Array.isArray(payload && payload.sources) ? payload.sources : [],
    evidence: Array.isArray(payload && payload.evidence) ? payload.evidence : [],
    citations: Array.isArray(payload && payload.citations) ? payload.citations : [],
    metricsDetails,
    metricsRows,
    auditReport: payload && payload.audit_report ? payload.audit_report : null,
    backendMetrics: payload && payload.backend_metrics ? payload.backend_metrics : {},
    queryInspector: payload && payload.query_inspector ? payload.query_inspector : {},
    durationMs: payload && Number.isFinite(Number(payload.duration_ms)) ? Number(payload.duration_ms) : null,
    createdAt: new Date().toISOString(),
  };
}

function makeSourceFilterMap() {
  const out = {};
  SOURCE_GROUPS.forEach((group) => {
    out[group.id] = Boolean(group.checked);
  });
  return out;
}

function createWorkspaceInitialState(initialHealthStatus, initialOptions, initialModelCatalog) {
  const safeCatalog = initialModelCatalog && typeof initialModelCatalog === "object"
    ? initialModelCatalog
    : { primary: [], advanced: [] };

  return {
    ui: {
      showAdvanced: false,
      copiedId: "",
      alerts: [],
    },
    preferences: {
      analysisRole: "equity_analyst",
    },
    dataset: {
      sourceFilters: makeSourceFilterMap(),
    },
    uploads: {
      items: [],
      status: "idle",
      error: null,
    },
    query: {
      draft: "",
      status: "idle",
      activeSeq: 0,
      activeBaseVersion: 0,
      lastCompletedSeq: 0,
      lastError: null,
    },
    response: {
      messages: [],
      status: "idle",
      lastSuccessAt: null,
      lastSuccessMessageId: "",
      lastError: null,
    },
    evidence: {
      activeMessageId: "",
      cache: {},
      filters: {
        search: "",
      },
      status: "empty",
      error: null,
    },
    api: {
      health: {
        status: initialHealthStatus || "booting",
      },
      metrics: null,
      llmOptions: Array.isArray(initialOptions) ? initialOptions : [],
      modelCatalog: {
        primary: Array.isArray(safeCatalog.primary) ? safeCatalog.primary : [],
        advanced: Array.isArray(safeCatalog.advanced) ? safeCatalog.advanced : [],
      },
      polling: false,
      lastPollAt: null,
      lastError: null,
      metricsRefreshing: false,
    },
  };
}

function actionMatchesActiveQuery(state, action) {
  return action.seq === state.query.activeSeq && action.baseVersion === state.query.activeBaseVersion;
}

function workspaceReducer(state, action) {
  if (!action || typeof action.type !== "string") return state;

  if (action.type === "BOOTSTRAP_FROM_APP") {
    const modelCatalog = action.modelCatalog && typeof action.modelCatalog === "object"
      ? action.modelCatalog
      : state.api.modelCatalog;
    return {
      ...state,
      api: {
        ...state.api,
        health: {
          ...(state.api.health || {}),
          status: action.healthStatus || state.api.health.status,
        },
        llmOptions: Array.isArray(action.llmOptions) ? action.llmOptions : state.api.llmOptions,
        modelCatalog: {
          primary: Array.isArray(modelCatalog && modelCatalog.primary) ? modelCatalog.primary : state.api.modelCatalog.primary,
          advanced: Array.isArray(modelCatalog && modelCatalog.advanced) ? modelCatalog.advanced : state.api.modelCatalog.advanced,
        },
      },
    };
  }

  if (action.type === "UI_TOGGLE_ADVANCED") {
    return {
      ...state,
      ui: {
        ...state.ui,
        showAdvanced: !state.ui.showAdvanced,
      },
    };
  }

  if (action.type === "UI_SET_COPIED") {
    return {
      ...state,
      ui: {
        ...state.ui,
        copiedId: action.id || "",
      },
    };
  }

  if (action.type === "UI_ADD_ALERT") {
    const nextAlerts = [...state.ui.alerts.filter((item) => item.scope !== action.alert.scope), action.alert];
    return {
      ...state,
      ui: {
        ...state.ui,
        alerts: nextAlerts,
      },
    };
  }

  if (action.type === "UI_CLEAR_ALERT") {
    return {
      ...state,
      ui: {
        ...state.ui,
        alerts: state.ui.alerts.filter((item) => item.id !== action.id),
      },
    };
  }

  if (action.type === "PREFERENCES_ROLE_CHANGED") {
    return {
      ...state,
      preferences: {
        ...state.preferences,
        analysisRole: action.role,
      },
    };
  }

  if (action.type === "DATASET_SOURCE_TOGGLED") {
    return {
      ...state,
      dataset: {
        ...state.dataset,
        sourceFilters: {
          ...state.dataset.sourceFilters,
          [action.sourceId]: Boolean(action.checked),
        },
      },
    };
  }

  if (action.type === "QUERY_DRAFT_UPDATED") {
    return {
      ...state,
      query: {
        ...state.query,
        draft: action.draft,
      },
    };
  }

  if (action.type === "QUERY_SUBMIT_STARTED") {
    const hasAssistant = state.response.messages.some((item) => item && item.role === "assistant");
    const nextMessages = [...state.response.messages, action.userMessage];

    return {
      ...state,
      query: {
        ...state.query,
        status: "loading",
        activeSeq: action.seq,
        activeBaseVersion: action.baseVersion,
        lastError: null,
      },
      response: {
        ...state.response,
        messages: nextMessages,
        status: hasAssistant ? "refreshing" : "loading",
        lastError: null,
      },
      ui: {
        ...state.ui,
        alerts: state.ui.alerts.filter((item) => item.scope !== "query"),
      },
    };
  }

  if (action.type === "API_REQUEST_STARTED") {
    return {
      ...state,
      query: {
        ...state.query,
        status: "loading",
      },
    };
  }

  if (action.type === "QUERY_SUBMIT_SUCCEEDED") {
    if (!actionMatchesActiveQuery(state, action)) return state;

    const message = action.message;
    const nextMessages = [...state.response.messages, message];
    const hasEvidence = (message.evidence && message.evidence.length > 0) || (message.sources && message.sources.length > 0);

    const nextCache = {
      ...state.evidence.cache,
      [message.id]: {
        evidence: Array.isArray(message.evidence) ? message.evidence : [],
        sources: Array.isArray(message.sources) ? message.sources : [],
        metricsRows: Array.isArray(message.metricsRows) ? message.metricsRows : [],
        auditReport: message.auditReport || null,
      },
    };

    return {
      ...state,
      query: {
        ...state.query,
        status: "success",
        lastCompletedSeq: action.seq,
        lastError: null,
        draft: "",
      },
      response: {
        ...state.response,
        messages: nextMessages,
        status: "success",
        lastSuccessAt: new Date().toISOString(),
        lastSuccessMessageId: message.id,
        lastError: null,
      },
      evidence: {
        ...state.evidence,
        cache: nextCache,
        activeMessageId: message.id,
        status: hasEvidence ? "success" : "empty",
        error: hasEvidence ? null : {
          category: "EMPTY_EVIDENCE",
          key: "errEmptyEvidence",
          message: "",
        },
      },
    };
  }

  if (action.type === "QUERY_SUBMIT_FAILED") {
    if (!actionMatchesActiveQuery(state, action)) return state;

    return {
      ...state,
      query: {
        ...state.query,
        status: "error",
        lastError: action.error,
      },
      response: {
        ...state.response,
        status: "error",
        lastError: action.error,
      },
    };
  }

  if (action.type === "API_METRICS_REFRESH_STARTED") {
    if (!actionMatchesActiveQuery(state, action)) return state;

    return {
      ...state,
      api: {
        ...state.api,
        metricsRefreshing: true,
      },
    };
  }

  if (action.type === "API_METRICS_REFRESH_SUCCEEDED") {
    if (!actionMatchesActiveQuery(state, action)) return state;

    return {
      ...state,
      api: {
        ...state.api,
        metrics: action.metrics,
        metricsRefreshing: false,
      },
    };
  }

  if (action.type === "API_METRICS_REFRESH_FAILED") {
    if (!actionMatchesActiveQuery(state, action)) return state;

    return {
      ...state,
      api: {
        ...state.api,
        metricsRefreshing: false,
        lastError: action.error,
      },
    };
  }

  if (action.type === "QUERY_IDLE") {
    if (!actionMatchesActiveQuery(state, action)) return state;

    return {
      ...state,
      query: {
        ...state.query,
        status: "idle",
      },
    };
  }

  if (action.type === "EVIDENCE_ACTIVE_SET") {
    const exists = state.response.messages.some((item) => item && item.role === "assistant" && item.id === action.messageId);
    if (!exists) return state;

    return {
      ...state,
      evidence: {
        ...state.evidence,
        activeMessageId: action.messageId,
      },
    };
  }

  if (action.type === "API_POLL_STARTED") {
    return {
      ...state,
      api: {
        ...state.api,
        polling: true,
      },
    };
  }

  if (action.type === "API_HEALTH_COMMIT") {
    return {
      ...state,
      api: {
        ...state.api,
        health: action.health,
      },
    };
  }

  if (action.type === "API_METRICS_COMMIT") {
    return {
      ...state,
      api: {
        ...state.api,
        metrics: action.metrics,
      },
    };
  }

  if (action.type === "API_OPTIONS_COMMIT") {
    const modelCatalog = action.modelCatalog && typeof action.modelCatalog === "object"
      ? action.modelCatalog
      : state.api.modelCatalog;
    return {
      ...state,
      api: {
        ...state.api,
        llmOptions: action.llmOptions,
        modelCatalog: {
          primary: Array.isArray(modelCatalog && modelCatalog.primary) ? modelCatalog.primary : state.api.modelCatalog.primary,
          advanced: Array.isArray(modelCatalog && modelCatalog.advanced) ? modelCatalog.advanced : state.api.modelCatalog.advanced,
        },
      },
    };
  }

  if (action.type === "API_POLL_FAILED") {
    return {
      ...state,
      api: {
        ...state.api,
        lastError: action.error,
      },
    };
  }

  if (action.type === "API_POLL_FINISHED") {
    return {
      ...state,
      api: {
        ...state.api,
        polling: false,
        lastPollAt: new Date().toISOString(),
      },
    };
  }

  if (action.type === "RESET_ANALYSIS") {
    return {
      ...state,
      query: {
        ...state.query,
        draft: "",
        status: "idle",
        activeSeq: 0,
        activeBaseVersion: 0,
        lastError: null,
      },
      response: {
        ...state.response,
        messages: [],
        status: "idle",
        lastSuccessAt: null,
        lastSuccessMessageId: "",
        lastError: null,
      },
      evidence: {
        ...state.evidence,
        activeMessageId: "",
        cache: {},
        status: "empty",
        error: null,
      },
      ui: {
        ...state.ui,
        alerts: [],
      },
    };
  }

  return state;
}

class RenderBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
    this.handleRetry = this.handleRetry.bind(this);
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      message: error && error.message ? error.message : "Render failed",
    };
  }

  componentDidCatch(error, info) {
    if (typeof this.props.onError === "function") {
      this.props.onError(error, info);
    }
  }

  handleRetry() {
    this.setState({ hasError: false, message: "" });
  }

  render() {
    if (this.state.hasError) {
      return html`
        <div className="workspace-shell" style=${{ display: "flex", alignItems: "center", justifyContent: "center", padding: "32px", background: "var(--surface-1)" }}>
          <div style=${{ maxWidth: "560px", background: "var(--surface-0)", border: "1px solid var(--border-subtle)", borderRadius: "var(--r-lg)", padding: "24px", boxShadow: "var(--shadow-md)" }}>
            <h2 style=${{ fontSize: "1.3rem", marginBottom: "8px" }}>Workspace temporarily unavailable</h2>
            <p style=${{ color: "var(--text-secondary)", marginBottom: "16px" }}>${this.state.message}</p>
            <button className="btn btn-primary" onClick=${this.handleRetry}>Retry</button>
          </div>
        </div>
      `;
    }
    return this.props.children;
  }
}

/* ─── Root ──────────────────────────────── */
function App() {
  const loggerRef = useRef(RUNTIME_LOGGER);
  const perfRef = useRef(RUNTIME_PERF);
  const requestPipelineRef = useRef(createRequestPipeline({
    baseURL: normalizeBase(CFG.apiBase || DEFAULT_API_BASE),
    logger: loggerRef.current,
    defaultTimeoutMs: 30000,
    defaultRetryCount: 1,
    baseRetryDelayMs: 240,
  }));

  const bootGuardRef = useRef(false);
  const persistTimerRef = useRef(null);

  const [boot, setBoot] = useState({ status: "booting", error: "" });
  const [view, setView] = useState(() => resolveViewFromPath(window.location.pathname));
  const [preferences, setPreferences] = useState(() => ({
    lang: normalizeLocale(safeLocalStorageGet(LANG_KEY, "fr")),
    cookieConsent: safeLocalStorageGet(COOKIE_KEY, "") || "",
    apiBase: normalizeBase(CFG.apiBase || safeLocalStorageGet(STORAGE_KEY, DEFAULT_API_BASE) || DEFAULT_API_BASE),
    provider: safeLocalStorageGet(PROVIDER_KEY, "") || "",
    model: safeLocalStorageGet(MODEL_KEY, "") || "",
    vectorEngine: safeLocalStorageGet(VECTOR_ENGINE_KEY, "optimized") || "optimized",
  }));
  const [bootApi, setBootApi] = useState({
    healthStatus: "booting",
    llmOptions: [],
    modelCatalog: { primary: [], advanced: [] },
  });

  const requestPipeline = requestPipelineRef.current;
  const logger = loggerRef.current;
  const perf = perfRef.current;

  const t = T[preferences.lang] || T.fr;

  const persistPreferences = useCallback((nextPrefs) => {
    if (persistTimerRef.current) {
      clearTimeout(persistTimerRef.current);
    }

    persistTimerRef.current = setTimeout(() => {
      safeLocalStorageSet(LANG_KEY, nextPrefs.lang);
      safeLocalStorageSet(COOKIE_KEY, nextPrefs.cookieConsent || "");
      safeLocalStorageSet(STORAGE_KEY, nextPrefs.apiBase);
      safeLocalStorageSet(PROVIDER_KEY, nextPrefs.provider || "");
      safeLocalStorageSet(MODEL_KEY, nextPrefs.model || "");
      safeLocalStorageSet(VECTOR_ENGINE_KEY, nextPrefs.vectorEngine || "optimized");
    }, 180);
  }, []);

  const commitPreferences = useCallback((updater) => {
    setPreferences((prev) => {
      const next = typeof updater === "function" ? updater(prev) : updater;
      persistPreferences(next);
      return next;
    });
  }, [persistPreferences]);

  const setLang = useCallback((lang) => {
    const locale = normalizeLocale(lang);
    commitPreferences((prev) => ({ ...prev, lang: locale }));
  }, [commitPreferences]);

  const acceptCookies = useCallback(() => {
    commitPreferences((prev) => ({ ...prev, cookieConsent: "accepted" }));
  }, [commitPreferences]);

  const declineCookies = useCallback(() => {
    commitPreferences((prev) => ({ ...prev, cookieConsent: "declined" }));
  }, [commitPreferences]);

  const updateApiBase = useCallback((nextBase) => {
    const normalized = normalizeBase(nextBase);
    requestPipeline.setBaseURL(normalized);
    commitPreferences((prev) => ({ ...prev, apiBase: normalized }));
  }, [commitPreferences, requestPipeline]);

  const updateAnalysisSource = useCallback((provider, model) => {
    commitPreferences((prev) => ({
      ...prev,
      provider: provider || "",
      model: model || "",
    }));
  }, [commitPreferences]);

  const updateVectorEngine = useCallback((vectorEngine) => {
    const normalized = String(vectorEngine || "optimized").trim() || "optimized";
    commitPreferences((prev) => ({
      ...prev,
      vectorEngine: normalized,
    }));
  }, [commitPreferences]);

  const navigate = useCallback((nextView, replace = false) => {
    const safeView = nextView === "hub" || nextView === "workspace" ? nextView : "landing";
    const path = resolvePathFromView(safeView);
    setView(safeView);

    if (window.location.pathname !== path) {
      if (replace) window.history.replaceState({ view: safeView }, "", path);
      else window.history.pushState({ view: safeView }, "", path);
    }
  }, []);

  useEffect(() => {
    window.__RAGNAROK_DEBUG__ = {
      getLogs: () => logger.getEntries(),
      clearLogs: () => logger.clear(),
      getPerf: () => perf.snapshot(),
      getApiBase: () => requestPipeline.getBaseURL(),
      getApiBaseVersion: () => requestPipeline.getBaseVersion(),
      getQueryTimelines: () => getQueryDiagnosticsSnapshot().timelines,
      getQueryDiagnostics: () => getQueryDiagnosticsSnapshot(),
      getLatestQueryTimeline: () => getQueryDiagnosticsSnapshot().latest,
      clearQueryDiagnostics: () => clearQueryDiagnostics(),
    };

    return () => {
      delete window.__RAGNAROK_DEBUG__;
    };
  }, [logger, perf, requestPipeline, persistPreferences]);

  useEffect(() => {
    function onPopState() {
      setView(resolveViewFromPath(window.location.pathname));
    }

    window.addEventListener("popstate", onPopState);
    return () => {
      window.removeEventListener("popstate", onPopState);
    };
  }, []);

  useEffect(() => {
    if (bootGuardRef.current) return;
    bootGuardRef.current = true;

    let active = true;

    async function runBootSequence() {
      setBoot({ status: "booting", error: "" });
      const span = perf.start("boot.sequence", {});

      try {
        logger.info("boot.lifecycle", "loadPreferences", {});
        const loaded = loadBootPreferences();

        requestPipeline.setBaseURL(loaded.apiBase);

        logger.info("boot.lifecycle", "validateProvider", {
          preferredProvider: loaded.provider,
          preferredModel: loaded.model,
        });

        let providerResult = {
          provider: loaded.provider,
          model: loaded.model,
          options: [],
          modelCatalog: { primary: [], advanced: [] },
        };

        try {
          const optionsResponse = await requestPipeline.llmOptions({
            operationKey: "boot-llm-options",
            timeoutMs: 6500,
            retryCount: 0,
          });

          const optionsPayload = normalizeLlmOptionsPayload(optionsResponse && optionsResponse.data ? optionsResponse.data : {});
          providerResult = validateProviderAgainstOptions(
            loaded.provider,
            loaded.model,
            optionsPayload.options,
            optionsPayload.activeProvider
          );
          providerResult.modelCatalog = optionsPayload.modelCatalog;
        } catch (error) {
          logger.warn("boot.lifecycle", "validateProvider.failed", {
            message: error && error.message ? error.message : "validate provider failed",
            category: error && error.category ? error.category : "UNKNOWN_RECOVERABLE",
          });
        }

        logger.info("boot.lifecycle", "setLocale", { locale: loaded.lang });
        const locale = normalizeLocale(loaded.lang);

        logger.info("boot.lifecycle", "checkApiHealth", {});
        let healthStatus = "offline";
        try {
          const healthResponse = await requestPipeline.health({
            operationKey: "boot-health",
            timeoutMs: 6500,
            retryCount: 0,
          });
          const healthPayload = healthResponse && healthResponse.data ? healthResponse.data : {};
          healthStatus = healthPayload && healthPayload.status ? String(healthPayload.status) : "ok";
        } catch (error) {
          logger.warn("boot.lifecycle", "checkApiHealth.failed", {
            message: error && error.message ? error.message : "health check failed",
            category: error && error.category ? error.category : "UNKNOWN_RECOVERABLE",
          });
          healthStatus = "offline";
        }

        if (!active) return;

        const nextView = resolveViewFromPath(window.location.pathname);

        const bootPreferences = {
          lang: locale,
          cookieConsent: loaded.cookieConsent,
          apiBase: loaded.apiBase,
          provider: providerResult.provider,
          model: providerResult.model,
          vectorEngine: loaded.vectorEngine || "optimized",
        };

        setPreferences(bootPreferences);
        persistPreferences(bootPreferences);
        setBootApi({
          healthStatus,
          llmOptions: providerResult.options,
          modelCatalog: providerResult.modelCatalog || { primary: [], advanced: [] },
        });

        setView(nextView);
        setBoot({ status: "ready", error: "" });

        logger.info("boot.lifecycle", "renderRoute", { view: nextView, healthStatus });
        perf.end(span, "ok", { view: nextView, healthStatus });
      } catch (error) {
        if (!active) return;

        logger.error("boot.lifecycle", "boot.failed", {
          message: error && error.message ? error.message : "boot sequence failed",
          stack: error && error.stack ? error.stack : "",
        });
        perf.end(span, "error", {});

        setBoot({
          status: "error",
          error: error && error.message ? error.message : "Failed to initialize workspace",
        });
      }
    }

    runBootSequence();

    return () => {
      active = false;
      if (persistTimerRef.current) clearTimeout(persistTimerRef.current);
    };
  }, [logger, perf, requestPipeline]);

  useEffect(() => {
    requestPipeline.setBaseURL(preferences.apiBase);
  }, [preferences.apiBase, requestPipeline]);

  if (boot.status === "booting") {
    return html`
      <div className="landing" style=${{ minHeight: "100vh" }}>
        <div style=${{ height: "var(--nav-h)", borderBottom: "1px solid var(--border-subtle)", display: "flex", alignItems: "center", padding: "0 24px", background: "var(--surface-0)" }}>
          <div className="nav-logo">
            <div className="nav-logo-icon"><${Logo} /></div>
            Financial AI
          </div>
        </div>
        <section className="hero" style=${{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
          <div className="spinner" style=${{ width: "22px", height: "22px", marginBottom: "12px" }}></div>
          <h1 style=${{ fontSize: "1.8rem" }}>Initializing workspace…</h1>
          <p className="hero-sub">Restoring preferences and checking backend connectivity.</p>
        </section>
      </div>
    `;
  }

  if (boot.status === "error") {
    return html`
      <div className="landing" style=${{ minHeight: "100vh" }}>
        <section className="hero" style=${{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
          <h1 style=${{ fontSize: "1.8rem", marginBottom: "12px" }}>Workspace startup failed</h1>
          <p className="hero-sub" style=${{ marginBottom: "20px" }}>${boot.error}</p>
          <button className="btn btn-primary" onClick=${() => window.location.reload()}>Retry</button>
        </section>
      </div>
    `;
  }

  const viewEl = view === "landing"
    ? html`<${LandingView} t=${t} lang=${preferences.lang} setLang=${setLang} onEnter=${() => navigate("hub")} />`
    : view === "hub"
      ? html`<${HubView} t=${t} lang=${preferences.lang} setLang=${setLang} onBack=${() => navigate("landing")} onEnterWorkspace=${() => navigate("workspace")} />`
      : html`<${WorkspaceView}
          t=${t}
          lang=${preferences.lang}
          setLang=${setLang}
          onBack=${() => navigate("hub")}
          apiBase=${preferences.apiBase}
          selectedProvider=${preferences.provider}
          selectedModel=${preferences.model}
          selectedVectorEngine=${preferences.vectorEngine}
          onChangeApiBase=${updateApiBase}
          onChangeAnalysisSource=${updateAnalysisSource}
          onChangeVectorEngine=${updateVectorEngine}
          requestPipeline=${requestPipeline}
          logger=${logger}
          perf=${perf}
          bootHealthStatus=${bootApi.healthStatus}
          bootLlmOptions=${bootApi.llmOptions}
          bootModelCatalog=${bootApi.modelCatalog}
        />`;

  return html`
    <div>
      ${viewEl}
      ${!preferences.cookieConsent ? html`<${CookieBanner} t=${t} onAccept=${acceptCookies} onDecline=${declineCookies} />` : null}
    </div>
  `;
}

/* ─── Logo ──────────────────────────────── */
function Logo() {
  return html`
    <svg viewBox="0 0 18 18" fill="none" style=${{ width: 18, height: 18 }}>
      <rect x="1" y="1" width="6" height="6" rx="1.5" fill="white" opacity="0.9"/>
      <rect x="11" y="1" width="6" height="6" rx="1.5" fill="white" opacity="0.6"/>
      <rect x="1" y="11" width="6" height="6" rx="1.5" fill="white" opacity="0.6"/>
      <rect x="11" y="11" width="6" height="6" rx="1.5" fill="white"/>
    </svg>
  `;
}

/* ─── Lang Toggle ───────────────────────── */
const LangToggle = memo(function LangToggle({ lang, setLang }) {
  return html`
    <div className="lang-toggle">
      <button className=${"lang-btn" + (lang === "fr" ? " active" : "")} onClick=${() => setLang("fr")}>FR</button>
      <button className=${"lang-btn" + (lang === "en" ? " active" : "")} onClick=${() => setLang("en")}>EN</button>
    </div>
  `;
});

/* ─── Cookie Banner ─────────────────────── */
const CookieBanner = memo(function CookieBanner({ t, onAccept, onDecline }) {
  return html`
    <div className="cookie-banner">
      <p className="cookie-text">
        ${t.cookieText}${" "}
        <a href="/ragnarok/mentions-legales.html" target="_blank" rel="noopener">${t.cookieLink}</a>.
      </p>
      <div className="cookie-actions">
        <button className="btn btn-secondary btn-sm" onClick=${onDecline}>${t.cookieDecline}</button>
        <button className="btn btn-primary btn-sm" onClick=${onAccept}>${t.cookieAccept}</button>
      </div>
    </div>
  `;
});

/* ─── Top Nav ───────────────────────────── */
const TopNav = memo(function TopNav({ t, lang, setLang, rightSlot }) {
  return html`
    <nav className="nav">
      <div className="nav-logo">
        <div className="nav-logo-icon"><${Logo} /></div>
        Financial AI
      </div>
      <div className="nav-links">
        <a className="nav-link" href="#">${t.navProduct}</a>
        <a className="nav-link" href="#">${t.navUseCases}</a>
        <a className="nav-link nav-link-ext" href="https://baitech.studio" target="_blank" rel="noopener">Baitech Studio</a>
        <a className="nav-link nav-link-ext" href="https://linkedin.com" target="_blank" rel="noopener">LinkedIn</a>
      </div>
      <div className="nav-actions">
        <${LangToggle} lang=${lang} setLang=${setLang} />
        ${rightSlot || null}
      </div>
    </nav>
  `;
});

/* ═══════════════════════════════════════
   VIEW 1 — LANDING
═══════════════════════════════════════ */
const LandingView = memo(function LandingView({ t, lang, setLang, onEnter }) {
  return html`
    <div className="landing">
      <${TopNav} t=${t} lang=${lang} setLang=${setLang} rightSlot=${html`
        <button className="btn btn-primary btn-sm" onClick=${onEnter}>${t.tryDemo}</button>
      `} />

      <section className="hero">
        <div className="fade-up">
          <div className="hero-kicker"><span className="hero-kicker-dot"></span>${t.heroBadge}</div>
        </div>
        <h1 className="fade-up-1">
          ${t.heroH1a} ${html`<em>${lang === "fr" ? "Obtenez des " : "Get "}${t.heroEm}</em>`}
        </h1>
        <p className="hero-sub fade-up-2">${t.heroSub}</p>
        <p className="hero-sub fade-up-2" style=${{ marginTop: "-6px", opacity: 0.9 }}>${t.heroSub2}</p>
        <div className="hero-ctas fade-up-3">
          <button className="btn btn-primary btn-xl" onClick=${onEnter}>${t.cta1}</button>
          <button className="btn btn-secondary btn-xl" onClick=${onEnter}>${t.cta2}</button>
        </div>
      </section>

      <section className="metrics-section">
        <div className="metrics-grid">
          ${(Array.isArray(t.metrics) ? t.metrics : []).map((m, i) => html`
            <div key=${i} className=${"metric-card fade-up-" + (i + 2)}>
              <div className="metric-value">${m.v}<sub>${m.s}</sub></div>
              <div className="metric-label">${m.l}</div>
              <div className="metric-note">${m.n}</div>
            </div>
          `)}
        </div>
      </section>

      <section className="section section-alt">
        <div className="section-inner">
          <div className="section-label">${t.howLabel}</div>
          <h2>${t.howH2}</h2>
          <div className="steps-card">
            <div className="steps-row">
              ${(Array.isArray(t.steps) ? t.steps : []).map((s, i) => html`
                <div key=${i} className="step">
                  <div className="step-num">${s.n}</div>
                  <h3>${s.title}</h3><p>${s.body}</p>
                </div>
              `)}
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="section-inner">
          <div className="section-label">${t.forLabel}</div>
          <h2>${t.forH2}</h2>
          <div className="for-who-grid">
            ${(Array.isArray(t.forWho) ? t.forWho : []).map((w) => html`<span key=${w} className="for-who-tag">${w}</span>`)}
          </div>
        </div>
      </section>

      <section className="section section-alt">
        <div className="section-inner">
          <div className="section-label">${t.ucLabel}</div>
          <h2>${t.ucH2}</h2>
          <ul className="use-cases-list">
            ${(Array.isArray(t.uc) ? t.uc : []).map((u, i) => html`
              <li key=${i} className="use-case-item">
                <div className="use-case-icon">${u.i}</div>
                <div><div className="use-case-title">${u.t}</div><div className="use-case-desc">${u.d}</div></div>
              </li>
            `)}
          </ul>
        </div>
      </section>

      <section className="cta-band">
        <h2>${t.ctaBandH2}</h2>
        <p>${t.ctaBandSub}</p>
        <div className="hero-ctas">
          <button className="btn btn-xl btn-primary-light" onClick=${onEnter}>${t.cta1}</button>
          <button className="btn btn-xl" style=${{ color: "rgba(255,255,255,0.85)", border: "1px solid rgba(255,255,255,0.25)", background: "transparent" }} onClick=${onEnter}>${t.cta2}</button>
        </div>
      </section>

      <footer className="landing-footer">
        <span>${t.footerCopy}</span>
        <div className="footer-links">
          <a href="https://baitech.studio" target="_blank" rel="noopener">baitech.studio ↗</a>
          <a href="https://linkedin.com" target="_blank" rel="noopener">LinkedIn ↗</a>
          <a href="/ragnarok/mentions-legales.html">Mentions légales</a>
        </div>
      </footer>
    </div>
  `;
});

/* ═══════════════════════════════════════
   VIEW 2 — HUB
═══════════════════════════════════════ */
const HubView = memo(function HubView({ t, lang, setLang, onBack, onEnterWorkspace }) {
  const [dragover, setDragover] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploads, setUploads] = useState([]);
  const fileRef = useRef(null);

  const processFiles = useCallback((files) => {
    const input = Array.from(files || []);
    const pdfs = input.filter((f) => f && f.type === "application/pdf");
    if (!pdfs.length) return;

    setUploading(true);
    setTimeout(() => {
      setUploads((prev) => [
        ...pdfs.map((f) => ({ name: f.name, size: fmtSize(f.size), id: createId("upload") })),
        ...prev,
      ]);
      setUploading(false);
    }, 1000);
  }, []);

  return html`
    <div style=${{ display: "flex", flexDirection: "column", minHeight: "100vh" }}>
      <${TopNav} t=${t} lang=${lang} setLang=${setLang} rightSlot=${html`
        <button className="btn btn-ghost btn-sm" onClick=${onBack}>${t.backBtn}</button>
      `} />
      <div className="hub">
        <div className="hub-body fade-up">
          <div className="hub-head">
            <h1>${t.hubH1}</h1>
            <p>${t.hubSub}</p>
            <p style=${{ marginTop: "8px", fontSize: "0.92rem", color: "var(--text-muted)" }}>
              <strong>${t.hubPurposeLabel}:</strong> ${t.hubPurpose}
            </p>
            <div style=${{
              marginTop: "10px",
              padding: "10px 12px",
              borderRadius: "10px",
              border: "1px solid var(--line)",
              background: "var(--card-bg)",
              color: "var(--text-muted)",
              fontSize: "0.85rem",
              lineHeight: 1.45,
            }}>${t.hubTrustNotice}</div>
          </div>
          <div className="hub-cards">
            <div className="hub-card" role="button" tabIndex="0" style=${{ cursor: "pointer" }}
              onClick=${onEnterWorkspace} onKeyDown=${(e) => e.key === "Enter" && onEnterWorkspace()}>
              <div className="hub-card-header">
                <div className="hub-card-icon teal">⚡</div>
                <span className="badge badge-green">● ${lang === "fr" ? "Prêt" : "Ready"}</span>
              </div>
              <h2>${t.teslaTitle}</h2>
              <p>${t.teslaSub}</p>
              <div className="hub-card-meta">
                <span className="badge badge-gray">16 Form 10-K</span>
                <span className="badge badge-gray">60 ${lang === "fr" ? "Lettres" : "Letters"}</span>
                <span className="badge badge-gray">~9 000 pages</span>
              </div>
              <button className="btn btn-primary" style=${{ marginTop: "4px" }}>${t.teslaBtn}</button>
            </div>

            <div className="hub-card">
              <div className="hub-card-header">
                <div className="hub-card-icon blue">📄</div>
                <span className="badge badge-brand">${lang === "fr" ? "Votre corpus" : "Your corpus"}</span>
              </div>
              <h2>${t.uploadTitle}</h2>
              <p>${t.uploadSub}</p>
              <div className=${"drop-zone" + (dragover ? " dragover" : "")}
                onClick=${() => fileRef.current && fileRef.current.click()}
                onDragOver=${(e) => { e.preventDefault(); setDragover(true); }}
                onDragLeave=${() => setDragover(false)}
                onDrop=${(e) => { e.preventDefault(); setDragover(false); processFiles(e.dataTransfer.files); }}>
                <input type="file" accept=".pdf" multiple ref=${fileRef} style=${{ display: "none" }}
                  onChange=${(e) => processFiles(e.target.files)} />
                <div className="drop-zone-icon">${uploading ? "⏳" : "📂"}</div>
                <h4>${uploading ? t.extracting : t.dropText}</h4>
                <p>${uploading ? (lang === "fr" ? "Quelques secondes…" : "A few seconds…") : t.dropSub}</p>
              </div>
              <div className="upload-constraints"><span>${t.constraints}</span></div>
              ${uploads.length > 0 ? html`
                <button className="btn btn-primary" style=${{ marginTop: "4px" }} onClick=${onEnterWorkspace}>
                  ${t.uploadReady(uploads.length)}
                </button>
              ` : null}
            </div>
          </div>

          <div className="hub-history">
            <h3>${t.historyLabel}</h3>
            ${uploads.length === 0
      ? html`<div className="history-empty">${t.historyEmpty}</div>`
      : uploads.map((f) => html`
                <div key=${f.id} className="history-item" onClick=${onEnterWorkspace}>
                  <div className="history-item-icon">📄</div>
                  <div className="history-item-info">
                    <div className="history-item-name">${f.name}</div>
                    <div className="history-item-meta">${f.size}</div>
                  </div>
                  <span className="badge badge-green">${lang === "fr" ? "Prêt" : "Ready"}</span>
                </div>
              `)}
          </div>
        </div>
      </div>
    </div>
  `;
});

const WorkspaceHeader = memo(function WorkspaceHeader({ t, lang, setLang, tone, stLabel, onBack, onReset }) {
  return html`
    <nav className="workspace-nav">
      <div className="ws-nav-left">
        <button className="ws-back-btn" onClick=${onBack}>←</button>
        <div className="ws-context">
          <div className="nav-logo" style=${{ gap: "8px", fontSize: "0.95rem" }}>
            <div className="nav-logo-icon"><${Logo} /></div>Financial AI
          </div>
          <span style=${{ opacity: 0.3, margin: "0 4px" }}>/</span>
          <div className="ws-dataset-badge">⚡ Tesla 2010–2024</div>
        </div>
      </div>
      <div className="ws-nav-right">
        <${LangToggle} lang=${lang} setLang=${setLang} />
        <div className="status-indicator">
          <span className=${"status-dot " + tone}></span>${stLabel}
        </div>
        <button className="btn btn-secondary btn-sm" onClick=${onReset}>${t.wsNewAnalysis}</button>
      </div>
    </nav>
  `;
});

const WorkspaceSidebar = memo(function WorkspaceSidebar({
  t,
  lang,
  state,
  apiBase,
  apiDraft,
  onApiDraftChange,
  onSaveApi,
  providerDraft,
  modelDraft,
  vectorEngineDraft,
  onProviderSelect,
  onModelDraftChange,
  onVectorEngineChange,
  onToggleAdvanced,
  onRoleChange,
  onSourceToggle,
}) {
  const llmOptions = Array.isArray(state.api.llmOptions) ? state.api.llmOptions : [];
  const modelCatalog = state.api && state.api.modelCatalog ? state.api.modelCatalog : { primary: [], advanced: [] };
  const metrics = state.api.metrics;
  const primaryModelOptions = buildModelOptions(providerDraft, llmOptions, modelDraft, modelCatalog, "primary");
  const advancedModelOptions = buildModelOptions(providerDraft, llmOptions, modelDraft, modelCatalog, "advanced");
  const modelSelectEnabled = primaryModelOptions.length > 0;
  const advancedSelectEnabled = advancedModelOptions.length > 0;
  const vectorEngineOptions = ["optimized", "qdrant", "zilliz"];
  const safeVectorOptions = vectorEngineOptions.length > 0 ? vectorEngineOptions : ["optimized"];
  const safeVectorValue = safeVectorOptions.includes(vectorEngineDraft) ? vectorEngineDraft : safeVectorOptions[0];

  return html`
    <aside className="ws-sidebar">
      <div className="sidebar-section">
        <div className="sidebar-section-title">${t.wsSrcExplorer}</div>
        <div className="source-list">
          ${SOURCE_GROUPS.map((sg) => html`
            <label key=${sg.id} className="source-row">
              <input
                type="checkbox"
                checked=${Boolean(state.dataset.sourceFilters[sg.id])}
                onChange=${(e) => onSourceToggle(sg.id, e.target.checked)}
              />
              <div className="source-row-info">
                <div className="source-row-name">${lang === "fr" ? sg.name_fr : sg.name_en}</div>
                <div className="source-row-meta">${sg.desc}</div>
              </div>
            </label>
          `)}
        </div>
      </div>

      <div className="sidebar-section">
        <div className="sidebar-section-title">${t.wsAnalysisMode}</div>
        <select className="role-select" value=${state.preferences.analysisRole} onChange=${(e) => onRoleChange(e.target.value)}>
          ${(Array.isArray(t.wsRoles) ? t.wsRoles : []).map((r) => html`<option key=${r.v} value=${r.v}>${r.l}</option>`)}
        </select>
      </div>

      <div className="sidebar-section">
        <div className="sidebar-section-title">${t.wsLLMTitle}</div>
        <div>
          ${llmOptions.length > 0
      ? llmOptions.map((opt) => html`
                <div
                  key=${opt.provider}
                  className=${"llm-provider-option" + (providerDraft === opt.provider ? " selected" : "") + (opt.configured ? "" : " disabled")}
                  onClick=${() => {
        if (opt.configured) onProviderSelect(opt.provider);
      }}
                >
                  <div className="llm-dot"></div>
                  <div style=${{ flex: 1 }}>
                    <div className="llm-pname">${opt.provider}</div>
                    <div className="llm-pstatus">${opt.configured ? t.wsLLMConfigured : t.wsLLMNotConfigured}</div>
                  </div>
                </div>
              `)
      : html`<div style=${{ fontSize: "0.8rem", color: "var(--text-muted)" }}>${state.api.health.status === "offline" ? (lang === "fr" ? "Backend hors ligne — vérifiez l'URL ci-dessous" : "Backend offline — check URL below") : (lang === "fr" ? "Chargement…" : "Loading…")}</div>`}

          ${providerDraft
      ? html`
                <div className="model-input-row">
                  <div className="model-input-label">${t.wsModelLabel}</div>
                  <select
                    className="role-select"
                    value=${modelSelectEnabled ? (modelDraft || "") : ""}
                    onChange=${(e) => onModelDraftChange(e.target.value)}
                    disabled=${!modelSelectEnabled}
                  >
                    <option value="">${modelSelectEnabled ? t.wsModelPlaceholder : "No models available"}</option>
                    ${modelSelectEnabled ? primaryModelOptions.map((item) => html`<option key=${item.value} value=${item.value}>${item.label}</option>`) : null}
                  </select>
                </div>
              `
      : null}
        </div>
      </div>

      <div className="sidebar-section">
        <button className="advanced-toggle" onClick=${onToggleAdvanced}>
          <span className=${"adv-arrow" + (state.ui.showAdvanced ? " open" : "")}>›</span>
          ${t.wsAdvanced}
        </button>
        ${state.ui.showAdvanced
      ? html`
              <div style=${{ marginTop: "10px" }}>
                <div className="sidebar-section-title">${t.wsApiLabel}</div>
                <div className="api-config-row">
                  <input className="api-input" value=${apiDraft} onChange=${(e) => onApiDraftChange(e.target.value)} placeholder=${t.wsApiPlaceholder} />
                  <button className="btn btn-secondary btn-sm" onClick=${onSaveApi}>OK</button>
                </div>
                <div style=${{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: "4px", fontFamily: "var(--font-mono)" }}>${t.wsApiHint}</div>
                <div style=${{ fontSize: "0.72rem", color: "var(--text-muted)", marginTop: "4px", fontFamily: "var(--font-mono)" }}>Active: ${apiBase}</div>
                <div className="model-input-row">
                  <div className="model-input-label">Vector engine</div>
                  <select
                    className="role-select"
                    value=${safeVectorValue}
                    onChange=${(e) => onVectorEngineChange(e.target.value)}
                  >
                    ${safeVectorOptions.map((item) => html`<option key=${item} value=${item}>${item}</option>`)}
                  </select>
                </div>
                <div className="model-input-row">
                  <div className="model-input-label">Advanced models</div>
                  <select
                    className="role-select"
                    value=${advancedSelectEnabled ? (modelDraft || "") : ""}
                    onChange=${(e) => onModelDraftChange(e.target.value)}
                    disabled=${!advancedSelectEnabled}
                  >
                    <option value="">${advancedSelectEnabled ? "Advanced dropdown" : "No advanced models"}</option>
                    ${advancedSelectEnabled ? advancedModelOptions.map((item) => html`<option key=${item.value} value=${item.value}>${item.label}</option>`) : null}
                  </select>
                </div>
              </div>
            `
      : null}
      </div>

      ${metrics
      ? html`
            <div className="sidebar-section">
              <div className="sidebar-section-title">${t.wsRuntime}</div>
              <div className="stats-bar"><div className="stats-bar-grid">
                <div className="stats-bar-item"><div className="stats-bar-value">${fmtNum(metrics.total_queries)}</div><div className="stats-bar-label">${lang === "fr" ? "Requêtes" : "Queries"}</div></div>
                <div className="stats-bar-item"><div className="stats-bar-value">${fmtPercent(metrics.cache_hit_rate)}</div><div className="stats-bar-label">Cache hit</div></div>
                <div className="stats-bar-item"><div className="stats-bar-value">${fmtMs(metrics.p50_duration_ms)}</div><div className="stats-bar-label">P50</div></div>
                <div className="stats-bar-item"><div className="stats-bar-value">${fmtMs(metrics.p95_duration_ms)}</div><div className="stats-bar-label">P95</div></div>
              </div></div>
            </div>
          `
      : null}
    </aside>
  `;
});

const UserMessageRow = memo(function UserMessageRow({ msg, t }) {
  return html`
    <div className="message message-user">
      <div className="msg-meta">${t.wsYou} · ${fmtClock(msg.createdAt)}</div>
      <div className="msg-bubble">${msg.question}</div>
    </div>
  `;
});

const AssistantMessageRow = memo(function AssistantMessageRow({ msg, t, copiedId, onCopy, onSelectEvidence }) {
  return html`
    <div className="message message-assistant">
      <div className="msg-meta">
        ${t.wsAssistant} · ${fmtClock(msg.createdAt)}
        ${msg.durationMs ? " · " + (msg.durationMs / 1000).toFixed(2) + "s" : ""}
        ${msg.backendMetrics && msg.backendMetrics.cache_hit ? html` · <span style=${{ color: "var(--status-green)" }}>cache</span>` : null}
      </div>
      <div className="msg-bubble"><${AnswerText} text=${msg.answer} /></div>
      ${msg.sources && msg.sources.length
      ? html`<div className="inline-sources">${msg.sources.map((s, i) => html`<span key=${i} className="source-tag" onClick=${() => onSelectEvidence(msg.id)}>📄 ${shortSource(s)}</span>`)}</div>`
      : null}
      ${msg.citations && msg.citations.length
      ? html`
          <details className="citation-drawer">
            <summary>Citations (${msg.citations.length})</summary>
            <div className="citation-list">
              ${msg.citations.map((c, i) => html`
                <div key=${i} className="citation-item">
                  <div className="citation-meta">
                    <span>${c.document_id || "unknown"}</span>
                    <span>${c.page ? `p.${c.page}` : "p.?"}</span>
                    <span>${Number.isFinite(Number(c.confidence)) ? `${Math.round(Number(c.confidence) * 100)}%` : "—"}</span>
                  </div>
                  <div className="citation-snippet">${c.snippet || "No snippet."}</div>
                </div>
              `)}
            </div>
          </details>
        `
      : null}
      ${msg.metricsRows && msg.metricsRows.length ? html`<${KPITable} rows=${msg.metricsRows} t=${t} />` : null}
      <div className="msg-actions">
        <button className=${"msg-action-btn" + (copiedId === msg.id ? " copied" : "")} onClick=${() => onCopy(msg.id, msg.answer)}>
          ${copiedId === msg.id ? t.wsCopied : t.wsCopy}
        </button>
        ${msg.auditReport ? html`<${AuditBadge} report=${msg.auditReport} t=${t} />` : null}
      </div>
    </div>
  `;
});

const ChatThreadView = memo(function ChatThreadView({ t, messages, isSubmitting, copiedId, onCopy, onSelectEvidence, onSuggestionPick, listRef }) {
  return html`
    <div className="chat-thread" ref=${listRef}>
      ${messages.length === 0
      ? html`
            <div className="zero-state">
              <div className="zero-icon">✦</div>
              <h2>${t.wsZeroTitle}</h2>
              <p>${t.wsZeroSub}</p>
              <div className="suggestion-pills">
                ${(Array.isArray(t.wsSuggestions) ? t.wsSuggestions : []).map((s) => html`
                  <button key=${s} className="suggestion-pill" onClick=${() => onSuggestionPick(s)}>
                    <span>${s}</span><span className="suggestion-pill-arrow">→</span>
                  </button>
                `)}
              </div>
            </div>
          `
      : null}

      ${messages.map((msg) => msg.role === "user"
      ? html`<${UserMessageRow} key=${msg.id} msg=${msg} t=${t} />`
      : html`<${AssistantMessageRow} key=${msg.id} msg=${msg} t=${t} copiedId=${copiedId} onCopy=${onCopy} onSelectEvidence=${onSelectEvidence} />`)}

      ${isSubmitting
      ? html`
            <div className="message message-assistant">
              <div className="msg-bubble" style=${{ display: "flex", alignItems: "center", gap: "10px", maxWidth: "80%" }}>
                <div className="spinner"></div>${t.wsLoading}
              </div>
            </div>
          `
      : null}
    </div>
  `;
});

const ChatComposer = memo(function ChatComposer({ t, draft, onDraftChange, onSubmit, disabled, alert }) {
  const alertClass = alert && alert.category === "API_NOT_IMPLEMENTED_501" ? "error-helpful" : "chat-error";

  return html`
    <div className="chat-input-area">
      ${alert ? html`<div className=${alertClass}>${alert.message}</div>` : null}
      <div className="chat-input-box">
        <textarea
          placeholder=${t.wsInputPlaceholder}
          value=${draft}
          rows="2"
          onChange=${(e) => onDraftChange(e.target.value)}
          onKeyDown=${(e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          onSubmit();
        }
      }}
        ></textarea>
        <div className="chat-input-footer">
          <span className="input-hint">${t.wsInputHint}</span>
          <button className="send-btn" onClick=${onSubmit} disabled=${disabled}>
            ${disabled ? html`<div className="spinner" style=${{ borderTopColor: "white", width: 14, height: 14 }}></div>` : "→"}
            ${disabled ? t.wsSending : t.wsSendBtn}
          </button>
        </div>
      </div>
    </div>
  `;
});

const MemoEvidencePanel = memo(EvidencePanel);

/* ═══════════════════════════════════════
   VIEW 3 — WORKSPACE
═══════════════════════════════════════ */
function WorkspaceView({
  t,
  lang,
  setLang,
  onBack,
  apiBase,
  selectedProvider,
  selectedModel,
  selectedVectorEngine,
  onChangeApiBase,
  onChangeAnalysisSource,
  onChangeVectorEngine,
  requestPipeline,
  logger,
  perf,
  bootHealthStatus,
  bootLlmOptions,
  bootModelCatalog,
}) {
  const listRef = useRef(null);
  const pollTimerRef = useRef(null);
  const pollRunningRef = useRef(false);
  const unmountedRef = useRef(false);
  const querySeqRef = useRef(0);
  const activeQueryRef = useRef({ seq: 0, baseVersion: 0 });
  const copyTimerRef = useRef(null);
  const providerDebounceRef = useRef(null);
  const modelDebounceRef = useRef(null);
  const queryStatusRef = useRef("idle");
  const lastSuccessCommitSeqRef = useRef(0);
  const lastErrorCommitSeqRef = useRef(0);

  const [state, dispatch] = useReducer(
    workspaceReducer,
    createWorkspaceInitialState(bootHealthStatus, bootLlmOptions, bootModelCatalog)
  );

  const [apiDraft, setApiDraft] = useState(apiBase);
  const [providerDraft, setProviderDraft] = useState(selectedProvider || "");
  const [modelDraft, setModelDraft] = useState(selectedModel || "");
  const [vectorEngineDraft, setVectorEngineDraft] = useState(selectedVectorEngine || "optimized");

  const providerDraftRef = useRef(providerDraft);
  const modelDraftRef = useRef(modelDraft);
  const vectorEngineDraftRef = useRef(vectorEngineDraft);
  const sessionIdRef = useRef(getOrCreateSessionId());

  useEffect(() => {
    providerDraftRef.current = providerDraft;
  }, [providerDraft]);

  useEffect(() => {
    modelDraftRef.current = modelDraft;
  }, [modelDraft]);

  useEffect(() => {
    vectorEngineDraftRef.current = vectorEngineDraft;
  }, [vectorEngineDraft]);

  useEffect(() => {
    dispatch({
      type: "BOOTSTRAP_FROM_APP",
      healthStatus: bootHealthStatus,
      llmOptions: bootLlmOptions,
      modelCatalog: bootModelCatalog,
    });
  }, [bootHealthStatus, bootLlmOptions, bootModelCatalog]);

  useEffect(() => {
    setApiDraft(apiBase);
  }, [apiBase]);

  useEffect(() => {
    setProviderDraft(selectedProvider || "");
  }, [selectedProvider]);

  useEffect(() => {
    setModelDraft(selectedModel || "");
  }, [selectedModel]);

  useEffect(() => {
    setVectorEngineDraft(selectedVectorEngine || "optimized");
  }, [selectedVectorEngine]);

  const handleVectorEngineChange = useCallback((value) => {
    const next = String(value || "optimized").trim() || "optimized";
    setVectorEngineDraft(next);
    onChangeVectorEngine(next);
  }, [onChangeVectorEngine]);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [state.response.messages.length, state.query.status]);

  useEffect(() => {
    activeQueryRef.current = {
      seq: state.query.activeSeq,
      baseVersion: state.query.activeBaseVersion,
    };
  }, [state.query.activeSeq, state.query.activeBaseVersion]);

  useEffect(() => {
    queryStatusRef.current = state.query.status;
  }, [state.query.status]);

  useEffect(() => {
    const seq = Number(state.query.lastCompletedSeq || 0);
    if (!seq) return;
    if (lastSuccessCommitSeqRef.current === seq) return;

    lastSuccessCommitSeqRef.current = seq;
    const entry = markQueryDiagnostic(seq, {
      commitTs: nowIso(),
      commitPerfMs: performance.now(),
      commitState: "success",
    });
    QUERY_DIAGNOSTICS.summary.succeeded += 1;

    logger.info("query.lifecycle", "QUERY_REDUCER_COMMIT", {
      seq,
      commitState: "success",
      commitTs: entry.commitTs,
    });

    emitQueryTimeline(seq);
  }, [logger, state.query.lastCompletedSeq]);

  useEffect(() => {
    if (state.query.status !== "error") return;

    const seq = Number(state.query.activeSeq || 0);
    if (!seq) return;
    if (lastErrorCommitSeqRef.current === seq) return;

    lastErrorCommitSeqRef.current = seq;
    const entry = markQueryDiagnostic(seq, {
      commitTs: nowIso(),
      commitPerfMs: performance.now(),
      commitState: "error",
    });
    QUERY_DIAGNOSTICS.summary.failed += 1;

    logger.warn("query.lifecycle", "QUERY_REDUCER_COMMIT", {
      seq,
      commitState: "error",
      commitTs: entry.commitTs,
      category: state.query.lastError && state.query.lastError.category ? state.query.lastError.category : "UNKNOWN_RECOVERABLE",
    });

    emitQueryTimeline(seq);
  }, [logger, state.query.activeSeq, state.query.lastError, state.query.status]);

  useEffect(() => {
    return () => {
      unmountedRef.current = true;
      if (pollTimerRef.current) clearTimeout(pollTimerRef.current);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      if (providerDebounceRef.current) clearTimeout(providerDebounceRef.current);
      if (modelDebounceRef.current) clearTimeout(modelDebounceRef.current);
      requestPipeline.abortOperation("query");
      requestPipeline.abortOperation("poll-health");
      requestPipeline.abortOperation("poll-metrics");
      requestPipeline.abortOperation("poll-llm-options");
      requestPipeline.abortOperation("post-query-metrics");
    };
  }, [requestPipeline]);

  const activeAlert = useMemo(() => {
    for (let i = state.ui.alerts.length - 1; i >= 0; i -= 1) {
      if (state.ui.alerts[i] && state.ui.alerts[i].scope === "query") return state.ui.alerts[i];
    }
    return null;
  }, [state.ui.alerts]);

  const activeEvidenceMessage = useMemo(() => {
    if (state.evidence.activeMessageId) {
      const found = state.response.messages.find((item) => item.id === state.evidence.activeMessageId);
      if (found) return found;
    }
    return getLastAssistantMessage(state.response.messages);
  }, [state.evidence.activeMessageId, state.response.messages]);

  const hasSuccessfulDemoSession = useMemo(
    () => state.response.messages.some(
      (item) => item && item.role === "assistant" && String(item.text || "").trim().length > 0
    ),
    [state.response.messages]
  );

  const onRenderProfiler = useCallback((id, phase, actualDuration, baseDuration) => {
    perf.markRender(id, phase, actualDuration, baseDuration);
  }, [perf]);

  const saveApi = useCallback(() => {
    const normalized = normalizeBase(apiDraft);
    onChangeApiBase(normalized);
    setApiDraft(normalized);
    logger.info("api.base", "updated", { apiBase: normalized });
  }, [apiDraft, onChangeApiBase, logger]);

  const handleRoleChange = useCallback((role) => {
    dispatch({ type: "PREFERENCES_ROLE_CHANGED", role });
  }, []);

  const handleSourceToggle = useCallback((sourceId, checked) => {
    dispatch({ type: "DATASET_SOURCE_TOGGLED", sourceId, checked });
  }, []);

  const handleProviderSelect = useCallback((provider) => {
    const selectedAt = nowIso();
    const startedAtMs = performance.now();
    setProviderDraft(provider);
    setModelDraft("");
    QUERY_DIAGNOSTICS.providerDebounce.lastProviderSelectAt = selectedAt;
    addQueryDiagnosticNote(activeQueryRef.current.seq || 0, `provider-select:${provider}`);

    if (providerDebounceRef.current) clearTimeout(providerDebounceRef.current);
    providerDebounceRef.current = setTimeout(() => {
      onChangeAnalysisSource(provider, "");
      QUERY_DIAGNOSTICS.providerDebounce.lastProviderAppliedAt = nowIso();
      const debounceLagMs = round2(performance.now() - startedAtMs);
      logger.info("provider.switch", "provider-updated", { provider });
      logger.info("provider.switch", "provider-debounce-applied", { provider, debounceLagMs });
    }, 180);
  }, [onChangeAnalysisSource, logger]);

  const handleModelDraftChange = useCallback((value) => {
    const inputAt = nowIso();
    const startedAtMs = performance.now();
    setModelDraft(value);
    QUERY_DIAGNOSTICS.providerDebounce.lastModelInputAt = inputAt;
    addQueryDiagnosticNote(activeQueryRef.current.seq || 0, `model-input:${value || "<empty>"}`);

    if (modelDebounceRef.current) clearTimeout(modelDebounceRef.current);
    modelDebounceRef.current = setTimeout(() => {
      onChangeAnalysisSource(providerDraftRef.current, value);
      QUERY_DIAGNOSTICS.providerDebounce.lastModelAppliedAt = nowIso();
      const debounceLagMs = round2(performance.now() - startedAtMs);
      logger.info("provider.switch", "model-updated", {
        provider: providerDraftRef.current,
        model: value,
        debounceLagMs,
      });
    }, 180);
  }, [onChangeAnalysisSource, logger]);

  const runPollingCycle = useCallback(async (reason = "timer") => {
    if (unmountedRef.current) return;
    if (pollRunningRef.current) return;

    pollRunningRef.current = true;
    QUERY_DIAGNOSTICS.polling.cycles += 1;
    QUERY_DIAGNOSTICS.polling.lastCycleReason = String(reason || "timer");
    QUERY_DIAGNOSTICS.polling.lastCycleStart = nowIso();
    const queryLoadingAtPollStart = queryStatusRef.current === "loading";
    if (queryLoadingAtPollStart) {
      QUERY_DIAGNOSTICS.polling.cyclesWhileQueryLoading += 1;
      const activeSeq = Number(activeQueryRef.current.seq || 0);
      if (activeSeq > 0) {
        markQueryDiagnostic(activeSeq, { pollingOverlap: true });
        addQueryDiagnosticNote(activeSeq, `poll-overlap:${reason}`);
      }
    }

    dispatch({ type: "API_POLL_STARTED" });

    const cycleId = createId("poll");
    const span = perf.start("poll.lifecycle", { cycleId, reason });

    logger.info("poll.lifecycle", "start", {
      cycleId,
      reason,
      baseVersion: requestPipeline.getBaseVersion(),
    });

    try {
      const [healthResult, metricsResult, optionsResult] = await Promise.allSettled([
        requestPipeline.health({ operationKey: "poll-health", timeoutMs: 8000, retryCount: 0 }),
        requestPipeline.metrics({ operationKey: "poll-metrics", timeoutMs: 8000, retryCount: 0 }),
        requestPipeline.llmOptions({ operationKey: "poll-llm-options", timeoutMs: 8000, retryCount: 0 }),
      ]);

      if (healthResult.status === "fulfilled") {
        const healthPayload = healthResult.value && healthResult.value.data ? healthResult.value.data : {};
        dispatch({ type: "API_HEALTH_COMMIT", health: healthPayload });
      } else {
        const healthErr = serializeRuntimeError(healthResult.reason);
        dispatch({ type: "API_HEALTH_COMMIT", health: { status: "offline" } });
        dispatch({ type: "API_POLL_FAILED", error: healthErr });
      }

      if (metricsResult.status === "fulfilled") {
        const metricsPayload = metricsResult.value && metricsResult.value.data ? metricsResult.value.data : null;
        dispatch({ type: "API_METRICS_COMMIT", metrics: metricsPayload });
      } else {
        dispatch({ type: "API_POLL_FAILED", error: serializeRuntimeError(metricsResult.reason) });
      }

      if (optionsResult.status === "fulfilled") {
        const optionsPayload = normalizeLlmOptionsPayload(optionsResult.value && optionsResult.value.data ? optionsResult.value.data : {});
        const optionsList = Array.isArray(optionsPayload.options) ? optionsPayload.options : [];
        dispatch({
          type: "API_OPTIONS_COMMIT",
          llmOptions: optionsList,
          modelCatalog: optionsPayload.modelCatalog,
        });

        const validated = validateProviderAgainstOptions(
          providerDraftRef.current,
          modelDraftRef.current,
          optionsList,
          optionsPayload.activeProvider
        );

        if (validated.provider !== providerDraftRef.current || validated.model !== modelDraftRef.current) {
          setProviderDraft(validated.provider);
          setModelDraft(validated.model);
          onChangeAnalysisSource(validated.provider, validated.model);
        }
      } else {
        dispatch({ type: "API_POLL_FAILED", error: serializeRuntimeError(optionsResult.reason) });
      }

      logger.info("poll.lifecycle", "success", { cycleId });
      perf.end(span, "ok", { cycleId });
    } catch (error) {
      QUERY_DIAGNOSTICS.polling.lastFailure = {
        ts: nowIso(),
        message: error && error.message ? String(error.message) : "poll cycle failed",
        category: error && error.category ? String(error.category) : "UNKNOWN_RECOVERABLE",
      };
      logger.warn("poll.lifecycle", "failure", {
        cycleId,
        message: error && error.message ? error.message : "poll cycle failed",
      });
      dispatch({ type: "API_POLL_FAILED", error: serializeRuntimeError(error) });
      perf.end(span, "error", { cycleId });
    } finally {
      QUERY_DIAGNOSTICS.polling.lastCycleEnd = nowIso();
      dispatch({ type: "API_POLL_FINISHED" });
      pollRunningRef.current = false;

      if (!unmountedRef.current) {
        const delay = document.hidden ? 28000 : 12000;
        pollTimerRef.current = setTimeout(() => {
          runPollingCycle("timer");
        }, delay);
      }
    }
  }, [logger, onChangeAnalysisSource, perf, requestPipeline]);

  useEffect(() => {
    runPollingCycle("initial");

    function onVisibilityChange() {
      if (!document.hidden) {
        runPollingCycle("visibility");
      }
    }

    document.addEventListener("visibilitychange", onVisibilityChange);

    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [runPollingCycle]);

  const submitQuery = useCallback(async () => {
    const q = String(state.query.draft || "").trim();
    if (!q) return;
    if (state.query.status === "loading") return;

    const seq = querySeqRef.current + 1;
    querySeqRef.current = seq;

    const baseVersion = requestPipeline.getBaseVersion();
    const startedAtIso = nowIso();
    const startedAtPerf = performance.now();
    const userMessage = {
      id: createId("user"),
      role: "user",
      question: q,
      createdAt: new Date().toISOString(),
    };

    markQueryDiagnostic(seq, {
      seq,
      startTs: startedAtIso,
      startPerfMs: startedAtPerf,
      baseVersion,
      provider: providerDraftRef.current || "",
      model: modelDraftRef.current || "",
      pollingAtStart: pollRunningRef.current || state.api.polling,
      staleRejected: false,
      staleReason: "",
      responseTs: "",
      responsePerfMs: 0,
      commitTs: "",
      commitPerfMs: 0,
      commitState: "",
      timeoutReason: "",
      abortReason: "",
      category: "",
      traceId: "",
      status: null,
      retryCount: 0,
      attemptCount: 0,
      httpDurationMs: 0,
      httpTotalDurationMs: 0,
      timelinePrinted: false,
    });
    addQueryDiagnosticNote(seq, "query-submit-started");

    logger.info("query.lifecycle", "QUERY_SUBMIT_STARTED", {
      seq,
      baseVersion,
      questionLength: q.length,
      provider: providerDraftRef.current,
      model: modelDraftRef.current,
      startedAtIso,
    });

    dispatch({ type: "QUERY_SUBMIT_STARTED", seq, baseVersion, userMessage });
    dispatch({ type: "API_REQUEST_STARTED", seq, baseVersion });

    const span = perf.start("query.request", {
      seq,
      baseVersion,
    });

    try {
      const result = await requestPipeline.query(
        {
          session_id: sessionIdRef.current,
          question: q,
          provider: providerDraftRef.current || undefined,
          model: modelDraftRef.current || undefined,
          llm_provider: providerDraftRef.current || undefined,
          llm_model: modelDraftRef.current || undefined,
          vector_engine: vectorEngineDraftRef.current || undefined,
          include_citations: true,
          analysis_role: state.preferences.analysisRole,
        },
        {
          operationKey: "query",
          timeoutMs: 30000,
          retryCount: 1,
        }
      );

      markQueryDiagnostic(seq, {
        responseTs: nowIso(),
        responsePerfMs: performance.now(),
        traceId: result.traceId || "",
        status: Number.isFinite(result.status) ? Number(result.status) : null,
        attemptCount: Number.isFinite(result.attemptCount) ? Number(result.attemptCount) : Number(result.attempt || 1),
        retryCount: Number.isFinite(result.retryCount) ? Number(result.retryCount) : Math.max(0, Number(result.attempt || 1) - 1),
        httpDurationMs: Number.isFinite(result.durationMs) ? Number(result.durationMs) : 0,
        httpTotalDurationMs: Number.isFinite(result.totalDurationMs) ? Number(result.totalDurationMs) : Number(result.durationMs || 0),
      });
      addQueryDiagnosticNote(seq, "query-response-arrived");

      if (result.sequence !== seq || result.baseVersion !== baseVersion) {
        markQueryDiagnostic(seq, {
          staleRejected: true,
          staleRejectTs: nowIso(),
          staleReason: `response-seq=${result.sequence} response-base-version=${result.baseVersion}`,
          category: "STALE_RESPONSE",
        });
        QUERY_DIAGNOSTICS.summary.staleRejected += 1;
        addQueryDiagnosticNote(seq, "stale-guard-rejected-response");

        logger.warn("query.lifecycle", "stale-discarded", {
          seq,
          baseVersion,
          responseSeq: result.sequence,
          responseBaseVersion: result.baseVersion,
        });
        emitQueryTimeline(seq, true);
        return;
      }

      const assistantMessage = normalizeAssistantMessage(result.data || {});
      dispatch({ type: "QUERY_SUBMIT_SUCCEEDED", seq, baseVersion, message: assistantMessage });
      addQueryDiagnosticNote(seq, "query-submit-succeeded-dispatch");

      logger.info("query.lifecycle", "QUERY_SUBMIT_SUCCEEDED", {
        seq,
        baseVersion,
        responseLength: assistantMessage.answer.length,
        evidenceCount: assistantMessage.evidence.length,
        sourceCount: assistantMessage.sources.length,
        responseAtIso: ensureQueryDiagnostic(seq).responseTs,
      });

      if (assistantMessage.evidence.length === 0 && assistantMessage.sources.length === 0) {
        dispatch({
          type: "UI_ADD_ALERT",
          alert: {
            id: createId("alert"),
            scope: "query",
            category: "EMPTY_EVIDENCE",
            key: "errEmptyEvidence",
            message: t.errEmptyEvidence || t.wsEvidenceEmpty,
            technicalMessage: "No evidence items returned",
            traceId: result.traceId || "",
            status: null,
          },
        });
      }

      perf.end(span, "ok", {
        seq,
        baseVersion,
      });
    } catch (error) {
      const alert = mapRuntimeErrorForUI(error, t);
      const serialized = serializeRuntimeError(error);
      const stillCurrent = activeQueryRef.current.seq === seq && activeQueryRef.current.baseVersion === baseVersion;
      const shouldSurfaceAlert = serialized.category !== "STALE_RESPONSE" && serialized.category !== "ABORTED";

      const runtimeError = error || {};
      markQueryDiagnostic(seq, {
        responseTs: ensureQueryDiagnostic(seq).responseTs || nowIso(),
        responsePerfMs: ensureQueryDiagnostic(seq).responsePerfMs || performance.now(),
        traceId: serialized.traceId || "",
        status: Number.isFinite(serialized.status) ? Number(serialized.status) : null,
        category: serialized.category || "UNKNOWN_RECOVERABLE",
        retryCount: Number.isFinite(runtimeError.retryCount) ? Number(runtimeError.retryCount) : ensureQueryDiagnostic(seq).retryCount,
        attemptCount: Number.isFinite(runtimeError.attemptCount) ? Number(runtimeError.attemptCount) : ensureQueryDiagnostic(seq).attemptCount,
        httpDurationMs: Number.isFinite(runtimeError.durationMs) ? Number(runtimeError.durationMs) : ensureQueryDiagnostic(seq).httpDurationMs,
        httpTotalDurationMs: Number.isFinite(runtimeError.totalDurationMs) ? Number(runtimeError.totalDurationMs) : ensureQueryDiagnostic(seq).httpTotalDurationMs,
        timeoutReason: runtimeError.timeoutReason ? String(runtimeError.timeoutReason) : "",
        abortReason: runtimeError.abortReason ? String(runtimeError.abortReason) : "",
      });
      addQueryDiagnosticNote(seq, "query-submit-failed-dispatch");

      if (serialized.category === "TIMEOUT") QUERY_DIAGNOSTICS.summary.timeout += 1;
      if (serialized.category === "ABORTED") QUERY_DIAGNOSTICS.summary.aborted += 1;

      dispatch({ type: "QUERY_SUBMIT_FAILED", seq, baseVersion, error: serialized });
      if (stillCurrent && shouldSurfaceAlert) {
        dispatch({ type: "UI_ADD_ALERT", alert });
      }

      logger.warn("query.lifecycle", "QUERY_SUBMIT_FAILED", {
        seq,
        baseVersion,
        category: serialized.category,
        traceId: serialized.traceId,
        message: serialized.message,
      });

      perf.end(span, "error", {
        seq,
        baseVersion,
        category: serialized.category,
      });

      if (serialized.category === "STALE_RESPONSE" || serialized.category === "ABORTED") {
        emitQueryTimeline(seq, true);
      }
    } finally {
      logger.info("query.lifecycle", "API_METRICS_REFRESH_STARTED", { seq, baseVersion });
      dispatch({ type: "API_METRICS_REFRESH_STARTED", seq, baseVersion });

      try {
        const metricsResult = await requestPipeline.metrics({
          operationKey: "post-query-metrics",
          timeoutMs: 6500,
          retryCount: 0,
        });

        dispatch({ type: "API_METRICS_REFRESH_SUCCEEDED", seq, baseVersion, metrics: metricsResult.data || null });
      } catch (error) {
        dispatch({ type: "API_METRICS_REFRESH_FAILED", seq, baseVersion, error: serializeRuntimeError(error) });
      }

      dispatch({ type: "QUERY_IDLE", seq, baseVersion });
      logger.info("query.lifecycle", "QUERY_IDLE", { seq, baseVersion });
    }
  }, [logger, perf, requestPipeline, state.api.polling, state.preferences.analysisRole, state.query.draft, state.query.status, t]);

  const handleDraftChange = useCallback((value) => {
    dispatch({ type: "QUERY_DRAFT_UPDATED", draft: value });
    logger.debug("query.lifecycle", "QUERY_DRAFT_UPDATED", { length: String(value || "").length });
  }, [logger]);

  const handleSuggestionPick = useCallback((value) => {
    dispatch({ type: "QUERY_DRAFT_UPDATED", draft: value });
    logger.info("query.lifecycle", "QUERY_DRAFT_UPDATED", { fromSuggestion: true, length: String(value || "").length });
  }, [logger]);

  const handleCopyAnswer = useCallback(async (id, text) => {
    try {
      await navigator.clipboard.writeText(text || "");
      dispatch({ type: "UI_SET_COPIED", id });
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => {
        dispatch({ type: "UI_SET_COPIED", id: "" });
      }, 1500);
    } catch (error) {
      logger.warn("clipboard", "copy.failed", {
        message: error && error.message ? error.message : "clipboard write failed",
      });
    }
  }, [logger]);

  const handleResetAnalysis = useCallback(() => {
    requestPipeline.abortOperation("query");
    dispatch({ type: "RESET_ANALYSIS" });
  }, [requestPipeline]);

  const handleSelectEvidence = useCallback((messageId) => {
    dispatch({ type: "EVIDENCE_ACTIVE_SET", messageId });
  }, []);

  const toneState = useMemo(() => {
    if (state.query.status === "loading") return { tone: "running", stLabel: lang === "fr" ? "Analyse en cours" : "Running" };
    if (state.api.health && state.api.health.status === "ok") return { tone: "ready", stLabel: lang === "fr" ? "Système prêt" : "System ready" };
    if (state.api.health && state.api.health.status === "booting") return { tone: "booting", stLabel: lang === "fr" ? "Démarrage…" : "Booting…" };
    return { tone: "offline", stLabel: lang === "fr" ? "Backend hors ligne" : "Backend offline" };
  }, [lang, state.api.health, state.query.status]);

  const isSubmitting = state.query.status === "loading";

  return html`
    <div className="workspace-shell">
      <${WorkspaceHeader}
        t=${t}
        lang=${lang}
        setLang=${setLang}
        tone=${toneState.tone}
        stLabel=${toneState.stLabel}
        onBack=${onBack}
        onReset=${handleResetAnalysis}
      />

      <div className="workspace-body">
        <${WorkspaceSidebar}
          t=${t}
          lang=${lang}
          state=${state}
          apiBase=${apiBase}
          apiDraft=${apiDraft}
          onApiDraftChange=${setApiDraft}
          onSaveApi=${saveApi}
          providerDraft=${providerDraft}
          modelDraft=${modelDraft}
          vectorEngineDraft=${vectorEngineDraft}
          onProviderSelect=${handleProviderSelect}
          onModelDraftChange=${handleModelDraftChange}
          onVectorEngineChange=${handleVectorEngineChange}
          onToggleAdvanced=${() => dispatch({ type: "UI_TOGGLE_ADVANCED" })}
          onRoleChange=${handleRoleChange}
          onSourceToggle=${handleSourceToggle}
        />

        <section className="ws-chat">
          <${React.Profiler} id="ChatThread" onRender=${onRenderProfiler}>
            <${ChatThreadView}
              t=${t}
              messages=${state.response.messages}
              isSubmitting=${isSubmitting}
              copiedId=${state.ui.copiedId}
              onCopy=${handleCopyAnswer}
              onSelectEvidence=${handleSelectEvidence}
              onSuggestionPick=${handleSuggestionPick}
              listRef=${listRef}
            />
          </${React.Profiler}>

          ${hasSuccessfulDemoSession ? html`
            <div style=${{
              margin: "10px 16px 0",
              padding: "12px 14px",
              borderRadius: "12px",
              border: "1px solid var(--line)",
              background: "var(--card-bg)",
              color: "var(--text-muted)",
              fontSize: "0.86rem",
              lineHeight: 1.45,
            }}>
              ${t.wsConversionMessage}
            </div>
          ` : null}

          <${React.Profiler} id="ChatComposer" onRender=${onRenderProfiler}>
            <${ChatComposer}
              t=${t}
              draft=${state.query.draft}
              onDraftChange=${handleDraftChange}
              onSubmit=${submitQuery}
              disabled=${isSubmitting || !String(state.query.draft || "").trim()}
              alert=${activeAlert}
            />
          </${React.Profiler}>
        </section>

        <${React.Profiler} id="EvidencePanel" onRender=${onRenderProfiler}>
          <${MemoEvidencePanel} message=${activeEvidenceMessage} t=${t} />
        </${React.Profiler}>
      </div>
    </div>
  `;
}

/* ─── Answer Text ─────────────────────── */
function AnswerText({ text }) {
  if (!text) return html`<em>—</em>`;

  const safe = String(text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.*?)\*/g, "<em>$1</em>")
    .replace(/\n\n/g, "</p><p>")
    .replace(/\n/g, "<br/>");

  return html`<div dangerouslySetInnerHTML=${{ __html: `<p>${safe}</p>` }} />`;
}

/* ─── KPI Table ───────────────────────── */
function KPITable({ rows, t }) {
  if (!rows || rows.length === 0) return null;

  return html`
    <div className="kpi-table-wrap"><h5>${t.wsKPITitle}</h5>
      <table className="kpi-table">
        <thead><tr><th>${t.wsKPIPeriod}</th><th>${t.wsKPIMetric}</th><th>${t.wsKPIValue}</th><th>${t.wsKPISource}</th></tr></thead>
        <tbody>${rows.map((r, i) => html`<tr key=${i}><td>${r.period}</td><td>${r.metric}</td><td>${r.display}</td><td>${r.source || "—"}</td></tr>`)}</tbody>
      </table>
    </div>
  `;
}

/* ─── Audit Badge ─────────────────────── */
function AuditBadge({ report, t }) {
  if (!report || typeof report !== "object") return null;

  const level = String(report.risk_level || "low").toLowerCase();
  const cls = level === "high" ? "badge-red" : level === "medium" ? "badge-amber" : "badge-green";
  const icon = level === "high" ? "⛔" : level === "medium" ? "⚠" : "✓";
  const label = level === "high" ? t.wsConflict : level === "medium" ? t.wsAmbiguity : t.wsHighTrust;

  return html`<span className=${"badge " + cls} title=${"Score: " + (report.risk_score ?? "?") + "/100"}>${icon} ${label}</span>`;
}

/* ─── Evidence Panel ──────────────────── */
function EvidencePanel({ message, t }) {
  if (!message) {
    return html`
      <aside className="evidence-panel">
        <div className="evidence-panel-header"><h3>${t.wsEvidenceTitle}</h3></div>
        <div className="evidence-empty">
          <div className="evidence-empty-icon">🔍</div>
          <p>${t.wsEvidenceEmpty}</p>
        </div>
      </aside>
    `;
  }

  const audit = message.auditReport;
  const evidence = (Array.isArray(message.evidence) ? message.evidence : []).slice(0, 4);
  const sources = Array.isArray(message.sources) ? message.sources : [];
  const level = audit ? String(audit.risk_level || "low").toLowerCase() : "low";
  const cls = level === "high" ? "badge-red" : level === "medium" ? "badge-amber" : "badge-green";
  const icon = level === "high" ? "⛔" : level === "medium" ? "⚠" : "✓";
  const label = level === "high" ? t.wsConflict : level === "medium" ? t.wsAmbiguity : t.wsHighTrust;
  const detail = !audit
    ? t.wsHighTrustDetail
    : level === "medium"
      ? (audit.findings && audit.findings[0] && audit.findings[0].message) || t.wsHighTrustDetail
      : level === "high"
        ? (audit.findings && audit.findings[0] && audit.findings[0].message) || t.wsHighTrustDetail
        : t.wsHighTrustDetail;

  const metricsRows = Array.isArray(message.metricsRows) ? message.metricsRows : flattenMetrics(message.metricsDetails);
  const inspector = message && message.queryInspector && typeof message.queryInspector === "object"
    ? message.queryInspector
    : {};

  return html`
    <aside className="evidence-panel">
      <div className="evidence-panel-header">
        <h3>${t.wsEvidenceTitle}</h3>
        <span className=${"badge " + cls}>${icon} ${label}</span>
      </div>
      <div className="evidence-panel-body">
        <div className="audit-widget">
          <div className="audit-widget-row">
            <span className="audit-widget-label">${t.wsAuditLabel}</span>
            <span className=${"badge " + cls}>${icon} ${label}</span>
          </div>
          <p className="audit-detail">${detail}</p>
          ${audit
      ? html`<div style=${{ display: "flex", gap: "8px", flexWrap: "wrap", marginTop: "6px" }}>
                ${audit.findings_count != null ? html`<span className="badge badge-gray">Findings: ${audit.findings_count}</span>` : null}
                ${audit.risk_score != null ? html`<span className="badge badge-gray">Score: ${audit.risk_score}/100</span>` : null}
              </div>`
      : null}
        </div>

        <div className="inspector-card">
          <div className="audit-widget-label">Query Inspector</div>
          <div className="inspector-grid">
            <div className="inspector-item"><span className="inspector-key">Provider</span><span className="inspector-value">${inspector.provider || "—"}</span></div>
            <div className="inspector-item"><span className="inspector-key">Model</span><span className="inspector-value">${inspector.model || "—"}</span></div>
            <div className="inspector-item"><span className="inspector-key">Vector</span><span className="inspector-value">${inspector.vector_engine || "—"}</span></div>
            <div className="inspector-item"><span className="inspector-key">Cluster</span><span className="inspector-value">${inspector.cluster_id || "—"}</span></div>
            <div className="inspector-item"><span className="inspector-key">Retrieved</span><span className="inspector-value">${fmtNum(inspector.retrieved_documents_count)}</span></div>
            <div className="inspector-item"><span className="inspector-key">Latency</span><span className="inspector-value">${fmtMs(inspector.latency_ms)}</span></div>
            <div className="inspector-item"><span className="inspector-key">Tokens In</span><span className="inspector-value">${fmtNum(inspector.tokens_in)}</span></div>
            <div className="inspector-item"><span className="inspector-key">Tokens Out</span><span className="inspector-value">${fmtNum(inspector.tokens_out)}</span></div>
            <div className="inspector-item"><span className="inspector-key">Cost Est.</span><span className="inspector-value">${Number.isFinite(Number(inspector.cost_estimate_eur)) ? `${Number(inspector.cost_estimate_eur).toFixed(6)} EUR` : "—"}</span></div>
            <div className="inspector-item"><span className="inspector-key">Trace</span><span className="inspector-value">${inspector.trace_id || "—"}</span></div>
          </div>
        </div>

        ${evidence.length > 0
      ? html`
              <div style=${{ fontSize: "0.7rem", fontWeight: 700, letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>${t.wsPrimary}</div>
              ${evidence.map((ev, i) => html`
                <div key=${i} className="source-clip">
                  <div className="source-clip-header">
                    <span className="source-clip-doc">${shortSource(ev.source || "—")}</span>
                    <span className="source-clip-page">${ev.id ? "#" + ev.id : ""}</span>
                  </div>
                  <div className="source-clip-body">
                    ${ev.text ? html`<span dangerouslySetInnerHTML=${{ __html: "<mark>" + truncate(escHtml(ev.text), 200) + "</mark>" }} />` : html`<em>Chunk ${i + 1}</em>`}
                  </div>
                </div>
              `)}
            `
      : sources.length > 0
        ? html`
              <div style=${{ fontSize: "0.7rem", fontWeight: 700, letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>${t.wsReferenced}</div>
              ${sources.map((s, i) => html`
                <div key=${i} className="source-clip">
                  <div className="source-clip-header">
                    <span className="source-clip-doc">S${i + 1}</span>
                    <span className="source-clip-page" style=${{ maxWidth: "200px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>${s}</span>
                  </div>
                  <div className="source-clip-body"><em>Tesla corpus</em></div>
                </div>
              `)}
            `
        : html`
              <div style=${{ fontSize: "0.83rem", color: "var(--text-muted)", padding: "12px", border: "1px dashed var(--border-subtle)", borderRadius: "var(--r-md)" }}>
                ${t.errEmptyEvidence || "No source directly referenced in API payload."}
              </div>
            `}

        ${metricsRows.length > 0 ? html`<${KPITable} rows=${metricsRows} t=${t} />` : null}
      </div>
    </aside>
  `;
}

/* ─── Utilities ───────────────────────── */
function flattenMetrics(md) {
  if (!md || typeof md !== "object") return [];

  const rows = [];
  for (const [period, metrics] of Object.entries(md)) {
    const metricEntries = metrics && typeof metrics === "object" ? Object.entries(metrics) : [];
    for (const [metric, details] of metricEntries) {
      rows.push({
        period,
        metric,
        display: fmtMetric(details),
        source: (details && details.source) || "",
      });
    }
  }

  return rows;
}

function fmtMetric(details) {
  if (!details) return "";
  if (details.display) return String(details.display);

  const value = Number(details.value);
  if (!Number.isFinite(value)) return String(details.value ?? "");

  const unit = String(details.unit || "").toUpperCase();
  if (unit === "PERCENT") return `${value.toFixed(2)} %`;
  if (unit === "USD_M") return value >= 1000 ? `USD ${(value / 1000).toFixed(2)} B` : `USD ${value.toFixed(2)} M`;
  return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

function shortSource(source) {
  if (!source) return "—";
  const base = String(source).split("/").pop() || String(source);
  return base.length > 32 ? `${base.slice(0, 30)}…` : base;
}

function escHtml(value) {
  return String(value || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function truncate(value, maxLength) {
  const s = String(value || "");
  if (s.length <= maxLength) return s;
  return `${s.slice(0, maxLength - 1)}…`;
}

function normalizeBase(url) {
  const raw = String(url || "").trim().replace(/\/+$/, "");
  if (!raw) return DEFAULT_API_BASE;
  if (!/^https?:\/\//i.test(raw)) return `http://${raw}`;
  return raw;
}

function fmtClock(iso) {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch (_) {
    return "--:--";
  }
}

function fmtMs(value) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? `${n.toFixed(0)} ms` : "—";
}

function fmtNum(value) {
  const n = Number(value);
  return Number.isFinite(n) ? String(n) : "—";
}

function fmtPercent(value) {
  const n = Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(1)} %` : "—";
}

function fmtSize(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return "0 KB";
  return n < 1e6 ? `${(n / 1e3).toFixed(0)} KB` : `${(n / 1e6).toFixed(1)} MB`;
}

function onRenderBoundaryError(error, info) {
  const payload = {
    message: error && error.message ? error.message : "unknown",
    stack: error && error.stack ? error.stack : "",
    componentStack: info && info.componentStack ? info.componentStack : "",
  };

  RUNTIME_LOGGER.error("render.boundary.error", "caught", payload);
}

let VERCEL_ANALYTICS_INITIALIZED = false;

function shouldEnableVercelAnalytics() {
  const host = String(window.location.hostname || "").toLowerCase();
  if (CFG.analyticsEnabled === false) return false;
  if (host === "localhost" || host === "127.0.0.1") {
    return CFG.analyticsInLocalhost === true;
  }
  return true;
}

async function bootstrapVercelAnalytics() {
  if (VERCEL_ANALYTICS_INITIALIZED) return;
  if (!shouldEnableVercelAnalytics()) return;

  try {
    const analyticsModule = await import("https://esm.sh/@vercel/analytics@1.5.0?bundle");
    if (analyticsModule && typeof analyticsModule.inject === "function") {
      analyticsModule.inject();
      VERCEL_ANALYTICS_INITIALIZED = true;
      RUNTIME_LOGGER.info("analytics.vercel", "initialized", {
        host: String(window.location.hostname || ""),
      });
      return;
    }

    RUNTIME_LOGGER.warn("analytics.vercel", "inject-missing", {});
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error || "unknown");
    RUNTIME_LOGGER.warn("analytics.vercel", "init-failed", { message });
  }
}

bootstrapVercelAnalytics();

/* ─── Mount ───────────────────────────── */
createRoot(document.getElementById("root")).render(
  html`<${RenderBoundary} onError=${onRenderBoundaryError}><${App} /></${RenderBoundary}>`
);
