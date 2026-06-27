/* ─── ClinicalAI Frontend Application ─────────────────────────────────────────
   Vanilla JS SPA — communicates with FastAPI backend at localhost:8000
────────────────────────────────────────────────────────────────────────────── */

const API_BASE = localStorage.getItem("api_base") || "http://localhost:8000";

const state = {
  currentPage: "upload",
  lastPrediction: null,
  lastAnalysis: null,
  lastPatientId: null,
  topFeatures: [],
  reportFormat: "pdf",
  charts: {},
  csvFiles: { expression: null, mutation: null },
  validationReady: false,
  versionMode: "new",
  pendingPrediction: null,
};

// ─── Sample gene features matching the training data ─────────────────────────
const EXPRESSION_GENES = [
  "TP53","EGFR","BRCA1","KRAS","PIK3CA","MYC","RB1",
  "PTEN","AKT1","CDKN2A","MDM2","HER2","VEGFR","ALK",
  "RET","MET","FGFR1","IDH1","BRAF","NRAS",
];
const MUTATION_GENES = [
  "TP53_mut","EGFR_mut","BRCA1_mut","KRAS_mut","PIK3CA_mut",
  "MYC_amp","RB1_del","PTEN_del","AKT1_mut","CDKN2A_del",
  "HER2_amp","BRAF_mut","NRAS_mut","ALK_fusion","RET_fusion",
];

const SAMPLE_PATIENTS = [
  { id:"P001", cancer:"LUAD", stage:"II",
    expr:{TP53:2.31,EGFR:5.64,BRCA1:1.22,KRAS:3.31,PIK3CA:4.12,MYC:2.87,RB1:1.55,PTEN:3.22,AKT1:2.78,CDKN2A:1.95,MDM2:3.41,HER2:5.12,VEGFR:2.33,ALK:1.87,RET:2.44,MET:3.11,FGFR1:1.99,IDH1:1.32,BRAF:4.21,NRAS:2.65},
    mut:{TP53_mut:1,EGFR_mut:0,BRCA1_mut:0,KRAS_mut:1,PIK3CA_mut:0,MYC_amp:0,RB1_del:0,PTEN_del:0,AKT1_mut:1,CDKN2A_del:0,HER2_amp:0,BRAF_mut:1,NRAS_mut:0,ALK_fusion:0,RET_fusion:0},
  },
  { id:"P002", cancer:"BRCA", stage:"III",
    expr:{TP53:1.12,EGFR:7.83,BRCA1:0.54,KRAS:2.92,PIK3CA:3.78,MYC:1.22,RB1:0.89,PTEN:4.11,AKT1:1.33,CDKN2A:0.77,MDM2:2.11,HER2:6.44,VEGFR:1.78,ALK:0.99,RET:1.55,MET:2.44,FGFR1:0.88,IDH1:2.41,BRAF:3.55,NRAS:1.89},
    mut:{TP53_mut:0,EGFR_mut:1,BRCA1_mut:1,KRAS_mut:0,PIK3CA_mut:1,MYC_amp:1,RB1_del:0,PTEN_del:1,AKT1_mut:0,CDKN2A_del:1,HER2_amp:1,BRAF_mut:0,NRAS_mut:0,ALK_fusion:0,RET_fusion:0},
  },
];

// ─── DOM Init ─────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  buildGeneInputs();
  setupNavigation();
  checkApiHealth();
  setInterval(checkApiHealth, 15000);
});

// ─── Navigation ───────────────────────────────────────────────────────────────
const PAGE_META = {
  overview: { title:"Clinical Dashboard", sub:"Multi-patient overview — stats, cancer distribution, drug recommendations" },
  upload:   { title:"Upload Patient Data", sub:"Upload expression + mutation CSV or enter values manually" },
  predict:  { title:"Prediction Results", sub:"Drug response prediction with pathway, risk, and drug matching" },
  shap:     { title:"SHAP Explainability", sub:"Feature importance and biomarker contribution analysis" },
  patients: { title:"Patient Registry", sub:"Manage patients — open history, download reports, delete" },
  report:   { title:"Clinical Reports", sub:"Generate downloadable PDF and HTML clinical reports" },
  settings: { title:"Settings", sub:"Application configuration" },
};

function setupNavigation() {
  document.querySelectorAll(".nav-item").forEach(btn => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.page));
  });
}

function navigateTo(page) {
  // Update nav
  document.querySelectorAll(".nav-item").forEach(b => b.classList.remove("active"));
  document.getElementById(`nav-${page}`)?.classList.add("active");
  // Update pages
  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  document.getElementById(`page-${page}`)?.classList.add("active");
  // Update header
  const meta = PAGE_META[page];
  document.getElementById("page-title").textContent = meta.title;
  document.getElementById("page-sub").textContent = meta.sub;
  state.currentPage = page;

  if (page === "overview") loadDashboard();
  if (page === "patients") loadPatientsRegistry();
  if (page === "shap" && state.lastPrediction) renderShapCharts();
}

// ─── API Health ───────────────────────────────────────────────────────────────
async function checkApiHealth() {
  const dot  = document.getElementById("status-dot");
  const text = document.getElementById("status-text");
  const mbadge = document.getElementById("model-status-text");
  try {
    const r = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(3000) });
    const data = await r.json();
    dot.className = "status-dot online";
    text.textContent = "API Online";
    mbadge.textContent = data.model_loaded ? "XGBoost Ready" : "Model not loaded";
  } catch {
    dot.className = "status-dot offline";
    text.textContent = "API Offline";
    mbadge.textContent = "Disconnected";
  }
}

// ─── Gene Inputs ──────────────────────────────────────────────────────────────
function buildGeneInputs() {
  const container = document.getElementById("gene-inputs");
  container.innerHTML = "";

  // Expression genes
  const exprHeader = document.createElement("div");
  exprHeader.style.cssText = "grid-column:1/-1;font-size:.75rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:.08em;padding-bottom:.25rem;border-bottom:1px solid var(--border);margin-bottom:.25rem";
  exprHeader.textContent = "📊 Gene Expression (continuous values)";
  container.appendChild(exprHeader);

  EXPRESSION_GENES.forEach(gene => {
    const g = document.createElement("div");
    g.className = "gene-input-group";
    g.innerHTML = `
      <label class="gene-label">${gene}</label>
      <input type="number" step="0.01" class="gene-input" id="expr-${gene}" placeholder="0.00" value="" />
    `;
    container.appendChild(g);
  });

  // Mutation genes
  const mutHeader = document.createElement("div");
  mutHeader.style.cssText = "grid-column:1/-1;font-size:.75rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:.08em;padding-bottom:.25rem;border-bottom:1px solid var(--border);margin:.75rem 0 .25rem";
  mutHeader.textContent = "🧪 Mutation Flags (0 = WT, 1 = Mutated)";
  container.appendChild(mutHeader);

  MUTATION_GENES.forEach(gene => {
    const g = document.createElement("div");
    g.className = "gene-input-group";
    g.innerHTML = `
      <label class="gene-label">${gene}</label>
      <select class="gene-input mutation" id="mut-${gene}">
        <option value="0">0 — WT</option>
        <option value="1">1 — Mut</option>
      </select>
    `;
    container.appendChild(g);
  });
}

// ─── Sample Data Fill ─────────────────────────────────────────────────────────
function fillSampleData() {
  const sample = SAMPLE_PATIENTS[Math.floor(Math.random() * SAMPLE_PATIENTS.length)];
  document.getElementById("patient-id-input").value = sample.id;
  document.getElementById("cancer-type-input").value = sample.cancer;
  document.getElementById("stage-input").value = sample.stage;

  Object.entries(sample.expr).forEach(([gene, val]) => {
    const el = document.getElementById(`expr-${gene}`);
    if (el) el.value = val;
  });
  Object.entries(sample.mut).forEach(([gene, val]) => {
    const el = document.getElementById(`mut-${gene}`);
    if (el) el.value = val;
  });
  showToast(`Loaded sample patient ${sample.id}`, "info");
  runValidation();
}

// ─── Reset (V1) ───────────────────────────────────────────────────────────────
function resetAll() {
  state.csvFiles = { expression: null, mutation: null };
  state.lastPrediction = null;
  state.lastAnalysis = null;
  state.lastPatientId = null;
  state.topFeatures = [];
  state.validationReady = false;

  document.getElementById("file-expression").value = "";
  document.getElementById("file-mutation").value = "";
  document.getElementById("preview-expression").innerHTML = "";
  document.getElementById("preview-mutation").innerHTML = "";
  document.getElementById("patient-id-input").value = "P001";
  document.getElementById("cancer-type-input").value = "LUAD";
  document.getElementById("stage-input").value = "II";

  EXPRESSION_GENES.forEach(g => { const el = document.getElementById(`expr-${g}`); if (el) el.value = ""; });
  MUTATION_GENES.forEach(g => { const el = document.getElementById(`mut-${g}`); if (el) el.value = "0"; });

  toggleManualEntry(false);
  showPipelinePanel(false);
  document.getElementById("btn-predict").disabled = true;

  document.getElementById("result-hero").innerHTML = `
    <div class="result-placeholder"><div class="placeholder-icon">🔮</div><h3>No prediction yet</h3><p>Upload data and run prediction</p></div>`;
  document.getElementById("report-summary-content").innerHTML = `<p class="empty-row">Run a prediction first</p>`;

  if (state.charts.bar) { state.charts.bar.destroy(); state.charts.bar = null; }
  if (state.charts.donut) { state.charts.donut.destroy(); state.charts.donut = null; }

  renderValidationChecklist(null);
  showToast("All data cleared", "info");
}

function toggleManualEntry(disabled) {
  const card = document.getElementById("manual-entry-card");
  const grid = document.getElementById("gene-inputs");
  const sub = document.getElementById("manual-entry-sub");
  if (disabled) {
    card.classList.add("manual-disabled");
    grid.classList.add("manual-disabled");
    sub.textContent = "Disabled — CSV files loaded. Remove files or Reset to edit manually.";
  } else {
    card.classList.remove("manual-disabled");
    grid.classList.remove("manual-disabled");
    sub.textContent = "Enter values directly for a single patient prediction";
  }
}

function collectFormData() {
  const patientId = document.getElementById("patient-id-input").value.trim() || "P001";
  const cancerType = document.getElementById("cancer-type-input").value;
  const stage = document.getElementById("stage-input").value;
  const expression = {};
  const mutations = {};
  EXPRESSION_GENES.forEach(gene => {
    const el = document.getElementById(`expr-${gene}`);
    expression[gene] = el && el.value !== "" ? parseFloat(el.value) : 0.0;
  });
  MUTATION_GENES.forEach(gene => {
    const el = document.getElementById(`mut-${gene}`);
    mutations[gene] = el ? parseInt(el.value) : 0;
  });
  return { patientId, cancerType, stage, expression, mutations };
}

function renderValidationChecklist(data) {
  const el = document.getElementById("validation-checklist");
  if (!data || !data.steps) {
    el.innerHTML = `
      <div class="validation-item pending"><span class="v-icon">○</span> Expression uploaded</div>
      <div class="validation-item pending"><span class="v-icon">○</span> Mutation uploaded</div>
      <div class="validation-item pending"><span class="v-icon">○</span> Patient ID set</div>
      <div class="validation-item pending"><span class="v-icon">○</span> Genes checked</div>
      <div class="validation-item pending"><span class="v-icon">○</span> Stage checked</div>
      <div class="validation-item pending"><span class="v-icon">○</span> Ready for prediction</div>`;
    return;
  }
  el.innerHTML = data.steps.map(s => `
    <div class="validation-item ${s.passed ? "passed" : "failed"}">
      <span class="v-icon">${s.passed ? "✓" : "✗"}</span> ${s.label}${s.message ? ` — ${s.message}` : ""}
    </div>`).join("");
  state.validationReady = data.ready_for_prediction;
  document.getElementById("btn-predict").disabled = !data.ready_for_prediction;
}

async function runValidation() {
  try {
    let patientId, cancerType, stage, expression, mutations;
    const hasExprFile = !!state.csvFiles.expression;
    const hasMutFile = !!state.csvFiles.mutation;

    if (hasExprFile && hasMutFile) {
      const parsed = await parseUploadedCSV();
      patientId = parsed.resolvedId;
      expression = parsed.expression;
      mutations = parsed.mutations;
      document.getElementById("patient-id-input").value = patientId;
      state.parsedCsv = parsed;
    } else {
      ({ patientId, cancerType, stage, expression, mutations } = collectFormData());
      cancerType = cancerType || document.getElementById("cancer-type-input").value;
      stage = stage || document.getElementById("stage-input").value;
    }

    if (!cancerType) cancerType = document.getElementById("cancer-type-input").value;
    if (!stage) stage = document.getElementById("stage-input").value;

    const resp = await fetch(`${API_BASE}/validate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: patientId,
        expression,
        mutations,
        cancer_type: cancerType,
        stage,
        expression_uploaded: hasExprFile,
        mutation_uploaded: hasMutFile,
      }),
    });

    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(errText || `HTTP ${resp.status}`);
    }

    const data = await resp.json();
    renderValidationChecklist(data);
    showToast(
      data.ready_for_prediction ? "Validation passed — ready to predict" : "Complete all validation steps",
      data.ready_for_prediction ? "success" : "error"
    );
  } catch (err) {
    const msg = err.message.includes("fetch")
      ? `API offline — run start.bat then open http://localhost:8000`
      : err.message;
    showToast(`Validation: ${msg}`, "error");
    console.error("Validation error:", err);
  }
}

// ─── Prediction (Full Pipeline) ──────────────────────────────────────────────
async function runPrediction(forceMode) {
  if (!state.validationReady && !forceMode) {
    showToast("Run Validate first", "error");
    return;
  }

  let patientId, cancerType, stage;
  try {
    const payload = await getAnalysisPayload();
    patientId = payload.patientId;
    cancerType = payload.cancerType;
    stage = payload.stage;
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  if (!forceMode) {
    try {
      const check = await fetch(`${API_BASE}/validate/patient/${patientId}/exists`);
      const exists = await check.json();
      if (exists.exists) {
        state.pendingPrediction = { patientId, cancerType, stage };
        document.getElementById("dup-patient-id").textContent = patientId;
        document.getElementById("duplicate-modal").hidden = false;
        return;
      }
    } catch { /* proceed if check fails */ }
  }

  await executePrediction(patientId, cancerType, stage, state.versionMode || "new");
}

function closeDuplicateModal() {
  document.getElementById("duplicate-modal").hidden = true;
  state.pendingPrediction = null;
}

function confirmPrediction(mode) {
  const pending = state.pendingPrediction;
  if (!pending) return;

  state.versionMode = mode;
  document.getElementById("duplicate-modal").hidden = true;
  state.pendingPrediction = null;

  showToast(mode === "new" ? "Creating a new patient version..." : "Overwriting latest patient version...", "info");
  executePrediction(pending.patientId, pending.cancerType, pending.stage, mode);
}

async function executePrediction(patientId, cancerType, stage, versionMode) {
  const btn = document.getElementById("btn-predict");
  btn.innerHTML = `<span class="spinner"></span> Running pipeline...`;
  btn.disabled = true;
  showPipelinePanel(true);
  renderPipelineSteps(PIPELINE_STEP_LABELS.map(s => ({ step: s, status: "running", message: "..." })));
  document.getElementById("pipeline-panel")?.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    let data;
    if (state.csvFiles.expression && state.csvFiles.mutation) {
      data = await analyzeFromCSV(patientId, cancerType, stage, versionMode);
    } else {
      const { expression, mutations } = collectFormData();
      const resp = await fetch(`${API_BASE}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          patient_id: patientId, expression, mutations,
          cancer_type: cancerType, stage, version_mode: versionMode,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail?.error || (typeof err.detail === "string" ? err.detail : "Pipeline failed"));
      }
      data = await resp.json();
    }

    const storageStep = (data.pipeline_steps || []).find(s => s.step === "database_storage");
    if (storageStep?.status === "failed") {
      renderPipelineSteps(data.pipeline_steps || []);
      throw new Error(`Database save failed: ${storageStep.message || "unknown error"}`);
    }
    if (versionMode === "new" && !data.version_number) {
      renderPipelineSteps(data.pipeline_steps || []);
      throw new Error("Pipeline finished, but no new patient version was saved.");
    }

    state.lastAnalysis = data;
    state.lastPrediction = {
      patient_id: data.patient_id, prediction: data.prediction, label: data.label,
      confidence: data.confidence, probabilities: data.probabilities,
      top_features: data.top_features, prediction_id: data.prediction_id,
    };
    state.lastPatientId = data.patient_id;
    state.topFeatures = data.top_features || [];

    renderPipelineSteps(data.pipeline_steps || []);
    renderPredictionResult(state.lastPrediction, data.patient_id, cancerType, stage, data);
    const verMsg = data.version_number ? ` (v${data.version_number})` : "";
    showToast(`Pipeline complete for ${data.patient_id}${verMsg}`, "success");
    setTimeout(() => navigateTo("predict"), 800);
  } catch (err) {
    showToast(err.message, "error");
    renderPipelineSteps([{ step: "error", status: "failed", message: err.message }]);
  } finally {
    btn.innerHTML = "Run Prediction";
    btn.disabled = !state.validationReady;
  }
}

const PIPELINE_STEP_LABELS = [
  "validation", "quality_control", "normalization", "mutation_engineering",
  "pathway_scoring", "risk_scoring", "feature_matrix", "prediction",
  "shap_explainability", "drug_matching", "clinical_interpretation",
  "report_generation", "database_storage",
];

async function analyzeFromCSV(patientId, cancerType, stage, versionMode = "new") {
  if (!state.csvFiles.expression || !state.csvFiles.mutation) {
    throw new Error("CSV files missing — upload expression and mutation again");
  }

  const form = new FormData();
  form.append("expression_file", state.csvFiles.expression);
  form.append("mutation_file", state.csvFiles.mutation);
  form.append("patient_id", patientId);
  if (cancerType) form.append("cancer_type", cancerType);
  if (stage) form.append("stage", stage);
  form.append("version_mode", versionMode);

  const resp = await fetch(`${API_BASE}/analyze/upload`, { method: "POST", body: form });
  if (!resp.ok) {
    let msg = `Pipeline failed (HTTP ${resp.status})`;
    try {
      const err = await resp.json();
      if (typeof err.detail === "string") msg = err.detail;
      else if (err.detail?.error) msg = err.detail.error;
      else if (typeof err.detail === "object") msg = JSON.stringify(err.detail).slice(0, 120);
    } catch { /* keep default msg */ }
    throw new Error(msg);
  }
  return resp.json();
}

function showPipelinePanel(show) {
  const panel = document.getElementById("pipeline-panel");
  if (panel) panel.hidden = !show;
}

function renderPipelineSteps(steps) {
  const container = document.getElementById("pipeline-steps");
  if (!container) return;
  const labels = {
    validation: "Validation",
    quality_control: "Quality Control",
    normalization: "Normalization",
    mutation_engineering: "Mutation Engineering",
    pathway_scoring: "Pathway Scoring",
    risk_scoring: "Risk Score",
    feature_matrix: "Feature Matrix",
    prediction: "XGBoost Prediction",
    shap_explainability: "SHAP",
    drug_matching: "Drug Matching",
    clinical_interpretation: "Interpretation",
    report_generation: "Report",
    database_storage: "Database",
    error: "Error",
  };
  container.innerHTML = steps.map(s => {
    const icon = s.status === "passed" ? "✓" : s.status === "failed" ? "✗" : "⟳";
    return `<div class="pipeline-step ${s.status}">
      <span class="step-icon">${icon}</span>
      <div>
        <div>${labels[s.step] || s.step}</div>
        <div class="step-msg">${s.message || ""}</div>
      </div>
    </div>`;
  }).join("");
}

function parseCSV(text) {
  const cleaned = text.replace(/^\uFEFF/, "").trim();
  const lines = cleaned.split(/\r?\n/).filter(Boolean);
  if (!lines.length) return { headers: [], rows: [] };
  const headers = lines[0].split(",").map(h => h.trim());
  const rows = lines.slice(1).map(line => {
    const vals = line.split(",").map(v => v.trim());
    const obj = {};
    headers.forEach((h, i) => { obj[h] = vals[i] ?? ""; });
    return obj;
  });
  return { headers, rows };
}

async function parseUploadedCSV() {
  if (!state.csvFiles.expression || !state.csvFiles.mutation) {
    throw new Error("Upload both expression and mutation CSV files");
  }
  const patientId = document.getElementById("patient-id-input").value.trim() || "P001";
  const [exprText, mutText] = await Promise.all([
    state.csvFiles.expression.text(),
    state.csvFiles.mutation.text(),
  ]);
  return csvRowToDicts(exprText, mutText, patientId);
}

function csvRowToDicts(exprText, mutText, patientId) {
  const expr = parseCSV(exprText);
  const mut = parseCSV(mutText);
  if (!expr.rows.length || !mut.rows.length) {
    throw new Error("CSV files are empty — use sample files from the Upload page");
  }

  const exprRow = expr.rows.find(r => r.patient_id === patientId) || expr.rows[0];
  const mutRow = mut.rows.find(r => r.patient_id === patientId) || mut.rows[0];
  const exprPid = exprRow.patient_id || patientId;
  const mutPid = mutRow.patient_id || patientId;

  if (exprPid !== mutPid) {
    throw new Error(`Patient ID mismatch: expression=${exprPid}, mutation=${mutPid}`);
  }

  const expression = {};
  const mutations = {};
  expr.headers.forEach(h => {
    if (h !== "patient_id") expression[h] = parseFloat(exprRow[h]) || 0;
  });
  mut.headers.forEach(h => {
    if (h !== "patient_id") mutations[h] = parseInt(mutRow[h], 10) || 0;
  });

  if (Object.keys(expression).length === 0) {
    throw new Error("No gene columns found in expression CSV");
  }
  if (Object.keys(mutations).length === 0) {
    throw new Error("No mutation columns found in mutation CSV");
  }

  return { expression, mutations, resolvedId: exprPid };
}

async function getAnalysisPayload() {
  const cancerType = document.getElementById("cancer-type-input").value;
  const stage = document.getElementById("stage-input").value;
  const hasCsv = state.csvFiles.expression && state.csvFiles.mutation;

  if (hasCsv) {
    const parsed = await parseUploadedCSV();
    document.getElementById("patient-id-input").value = parsed.resolvedId;
    state.parsedCsv = parsed;
    return {
      patientId: parsed.resolvedId,
      cancerType,
      stage,
      expression: parsed.expression,
      mutations: parsed.mutations,
      fromCsv: true,
    };
  }

  const form = collectFormData();
  return { ...form, fromCsv: false };
}

function clampPct(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(100, n));
}

function formatNum(value, digits = 1) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : "--";
}

function trendClass(delta) {
  if (!Number.isFinite(delta) || Math.abs(delta) < 0.05) return "flat";
  return delta > 0 ? "up" : "down";
}

function trendText(delta, suffix = "") {
  if (!Number.isFinite(delta) || Math.abs(delta) < 0.05) return `No change${suffix}`;
  return `${delta > 0 ? "+" : ""}${delta.toFixed(1)}${suffix}`;
}

// ─── Render Prediction ────────────────────────────────────────────────────────
function renderPredictionResult(data, patientId, cancerType, stage, analysis = null) {
  const isResp = data.prediction === 1;
  const conf   = data.confidence;
  const confClass = conf >= 80 ? "high" : conf >= 60 ? "med" : "low";
  const probs  = data.probabilities;
  const now    = new Date().toLocaleString();
  const riskScore = clampPct(analysis?.risk_score);
  const riskLevel = analysis?.risk_level || "--";
  const respPct = clampPct(probs.responder);
  const nonPct = clampPct(probs.non_responder);
  const decisionMargin = Math.abs(respPct - nonPct);
  const gaugeStyle = `--risk:${riskScore};--risk-angle:${Math.round((riskScore / 100) * 180)}deg`;

  const riskBlock = analysis ? `
    <div class="info-item">
      <span class="info-item-label">Molecular Risk</span>
      <span class="info-item-value">
        ${analysis.risk_score?.toFixed(1)}/100
        <span class="risk-badge ${analysis.risk_level}">${analysis.risk_level}</span>
      </span>
    </div>
    <div class="info-item">
      <span class="info-item-label">TMB</span>
      <span class="info-item-value">${analysis.tmb ?? "—"}</span>
    </div>` : "";

  const pathwayBlock = analysis?.pathway_scores_raw ? `
    <div style="grid-column:1/-1;margin-top:.5rem">
      <h4 style="font-size:.75rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem">Pathway Activity</h4>
      <div class="pathway-grid">
        ${Object.entries(analysis.pathway_scores_raw).slice(0, 8).map(([k, v]) => `
          <div class="pathway-item">
            <div class="pw-name">${k.replace("_score", "")}</div>
            <div class="pw-score">${v.toFixed(2)}</div>
          </div>`).join("")}
      </div>
    </div>` : "";

  const drugBlock = analysis?.drugs?.length ? `
    <div style="grid-column:1/-1;margin-top:.75rem">
      <h4 style="font-size:.75rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem">Drug Recommendations</h4>
      <div class="drug-list">
        ${analysis.drugs.slice(0, 5).map(d => `
          <div class="drug-item">
            <div class="drug-name">${d.drug_name} <span style="color:var(--accent-amber);font-size:.7rem">[${d.evidence_level}]</span></div>
            <div class="drug-meta">${d.target} — ${d.mechanism}</div>
          </div>`).join("")}
      </div>
    </div>` : "";

  const interpBlock = analysis?.interpretation ? `
    <div style="grid-column:1/-1;margin-top:.75rem;padding:.85rem;background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-sm)">
      <h4 style="font-size:.75rem;color:var(--text-muted);text-transform:uppercase;margin-bottom:.5rem">Clinical Interpretation</h4>
      <p style="font-size:.85rem;line-height:1.6;color:var(--text-secondary)">${analysis.interpretation.substring(0, 500)}${analysis.interpretation.length > 500 ? "..." : ""}</p>
    </div>` : "";

  document.getElementById("result-hero").innerHTML = `
    <div class="result-panel">
      <div class="result-header">
        <div>
          <div class="result-label ${isResp ? "responder" : "non-responder"}">
            ${isResp ? "✅ Responder" : "❌ Non-Responder"}
          </div>
          <div class="result-meta">
            <span class="result-patient">Patient: <strong>${patientId}</strong> · ${cancerType || ""} · Stage ${stage || ""}</span>
            <span class="result-date">${now}</span>
          </div>
        </div>
        <div class="confidence-badge ${confClass}">
          ${conf}%
          <small>Confidence</small>
        </div>
      </div>
      <div class="result-body">
        <div class="result-insights">
          <div class="risk-gauge-card">
            <h4>Molecular Risk</h4>
            <div class="risk-gauge ${riskLevel}" style="${gaugeStyle}">
              <div class="risk-gauge-inner">
                <strong>${formatNum(riskScore, 0)}</strong>
                <span>/100</span>
              </div>
            </div>
            <div class="risk-gauge-meta">
              <span class="risk-badge ${riskLevel}">${riskLevel}</span>
              <small>${analysis ? "Pathway + mutation risk score" : "Run a full pipeline for risk"}</small>
            </div>
          </div>

          <div class="prob-section enhanced">
          <h4>Responder vs Non-Responder</h4>
          <div class="prob-split">
            <div class="prob-choice ${isResp ? "active" : ""}">
              <span>Responder</span>
              <strong>${respPct}%</strong>
            </div>
            <div class="prob-choice ${!isResp ? "active" : ""}">
              <span>Non-Responder</span>
              <strong>${nonPct}%</strong>
            </div>
          </div>
          <div class="prob-bar-row" style="display:flex;align-items:center;gap:.75rem;margin-bottom:.75rem">
            <span class="prob-label" style="width:130px;font-size:.85rem;color:var(--accent-green)">🟢 Responder</span>
            <div class="prob-track"><div class="prob-fill resp" style="width:0%" id="bar-resp"></div></div>
            <span class="prob-pct">${respPct}%</span>
          </div>
          <div class="prob-bar-row" style="display:flex;align-items:center;gap:.75rem">
            <span class="prob-label" style="width:130px;font-size:.85rem;color:var(--accent-red)">🔴 Non-Resp.</span>
            <div class="prob-track"><div class="prob-fill non" style="width:0%" id="bar-non"></div></div>
            <span class="prob-pct">${nonPct}%</span>
          </div>
          <div class="decision-margin">
            <span>Decision margin</span>
            <strong>${decisionMargin.toFixed(1)} pts</strong>
          </div>
          </div>
        </div>
        <div>
          <h4 style="font-size:.8rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:.08em;margin-bottom:1rem">Analysis Summary</h4>
          <div class="info-grid">
            <div class="info-item"><span class="info-item-label">Patient ID</span><span class="info-item-value">${patientId}</span></div>
            <div class="info-item"><span class="info-item-label">Prediction</span><span class="info-item-value" style="color:${isResp?"var(--accent-green)":"var(--accent-red)"}">${data.label}</span></div>
            <div class="info-item"><span class="info-item-label">Cancer Type</span><span class="info-item-value">${cancerType || "—"}</span></div>
            <div class="info-item"><span class="info-item-label">Stage</span><span class="info-item-value">${stage || "—"}</span></div>
            ${riskBlock}
            ${pathwayBlock}
            ${drugBlock}
            ${interpBlock}
          </div>
        </div>
      </div>
    </div>
  `;

  // Animate bars
  requestAnimationFrame(() => {
    setTimeout(() => {
      const barResp = document.getElementById("bar-resp");
      const barNon  = document.getElementById("bar-non");
      if (barResp) barResp.style.width = `${respPct}%`;
      if (barNon)  barNon.style.width  = `${nonPct}%`;
    }, 100);
  });

  // Update report summary
  updateReportSummary(data, patientId);
  // Pre-fill report patient ID
  const rpid = document.getElementById("report-patient-id");
  if (rpid) rpid.value = patientId;
}

// ─── SHAP Charts ──────────────────────────────────────────────────────────────
function renderShapCharts() {
  const features = state.topFeatures.slice(0, 12);
  if (!features.length) return;

  // Destroy old charts
  if (state.charts.bar)    { state.charts.bar.destroy();    state.charts.bar = null; }
  if (state.charts.donut)  { state.charts.donut.destroy();  state.charts.donut = null; }

  // Bar chart
  const barCtx = document.getElementById("shap-bar-chart").getContext("2d");
  const labels  = features.map(f => f.feature);
  const values  = features.map(f => f.importance);
  const maxV    = Math.max(...values);

  state.charts.bar = new Chart(barCtx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        label: "SHAP Importance",
        data: values,
        backgroundColor: values.map(v => {
          const alpha = 0.4 + (v / maxV) * 0.6;
          return `rgba(99, 102, 241, ${alpha})`;
        }),
        borderColor: "rgba(99,102,241,.9)",
        borderWidth: 1,
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: {
        label: ctx => ` Importance: ${ctx.raw.toFixed(4)}`
      }}},
      scales: {
        x: { grid: { color: "rgba(30,45,69,.6)" }, ticks: { color: "#7c8db0" } },
        y: { grid: { color: "transparent" }, ticks: { color: "#e2e8f0", font: { size: 11 } } },
      },
    },
  });

  // Doughnut
  const pred  = state.lastPrediction;
  const doCtx = document.getElementById("prob-doughnut-chart").getContext("2d");
  state.charts.donut = new Chart(doCtx, {
    type: "doughnut",
    data: {
      labels: ["Responder", "Non-Responder"],
      datasets: [{
        data: [pred.probabilities.responder, pred.probabilities.non_responder],
        backgroundColor: ["rgba(16,185,129,.75)", "rgba(239,68,68,.75)"],
        borderColor:     ["rgba(16,185,129,1)",   "rgba(239,68,68,1)"],
        borderWidth: 2,
        hoverOffset: 8,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "70%",
      plugins: {
        legend: { position: "bottom", labels: { color: "#7c8db0", padding: 16, font: { size: 12 } } },
        tooltip: { callbacks: { label: ctx => ` ${ctx.label}: ${ctx.raw}%` } },
      },
    },
  });

  // Table
  renderShapTable(features);
}

function renderShapTable(features) {
  const tbody = document.getElementById("shap-table-body");
  const maxV  = Math.max(...features.map(f => f.importance));
  tbody.innerHTML = features.map((f, i) => {
    const barW = Math.round((f.importance / maxV) * 100);
    const dir  = f.direction || (f.shap_value >= 0 ? "up" : "down");
    return `
      <tr>
        <td style="color:var(--text-muted);font-weight:600">#${i+1}</td>
        <td style="color:var(--accent-cyan);font-weight:500">${f.feature}</td>
        <td>${f.importance.toFixed(4)}</td>
        <td><span class="tag ${dir}">${dir === "up" ? "▲ Increases" : "▼ Decreases"}</span></td>
        <td>
          <div class="mini-bar-track">
            <div class="mini-bar-fill" style="width:${barW}%"></div>
          </div>
        </td>
      </tr>`;
  }).join("");
}

// ─── Patients (V2) ────────────────────────────────────────────────────────────
async function loadPatientsRegistry() {
  const container = document.getElementById("patients-list");
  container.innerHTML = `<div class="empty-row"><span class="spinner"></span> Loading...</div>`;
  try {
    const resp = await fetch(`${API_BASE}/patients/registry`);
    const data = await resp.json();
    if (!data.patients?.length) {
      container.innerHTML = `<div class="empty-row">No patients yet. Upload and run a prediction.</div>`;
      return;
    }
    container.innerHTML = data.patients.map(p => {
      const predTag = p.prediction
        ? `<span class="tag ${p.prediction === "Responder" ? "resp" : "non-resp"}">${p.prediction}</span>`
        : "—";
      return `
        <div class="patient-card">
          <div class="patient-card-main">
            <div class="patient-card-id">${p.patient_id}${p.version_count > 1 ? ` <small style="color:var(--text-muted)">v${p.latest_version}</small>` : ""}</div>
            <div class="patient-card-meta">${p.cancer_type || "—"} · Stage ${p.stage || "—"} · ${predTag}${p.risk_score != null ? ` · Risk ${p.risk_score.toFixed(0)}` : ""}</div>
          </div>
          <div class="patient-card-actions">
            <button class="btn-secondary" style="padding:.35rem .75rem;font-size:.75rem" onclick="openPatient('${p.patient_id}')">Open</button>
            <button class="btn-secondary" style="padding:.35rem .75rem;font-size:.75rem" onclick="quickReport('${p.patient_id}')">Report</button>
            <button class="btn-secondary" style="padding:.35rem .75rem;font-size:.75rem;color:var(--accent-red)" onclick="deletePatient('${p.patient_id}')">Delete</button>
          </div>
        </div>`;
    }).join("");
  } catch {
    container.innerHTML = `<div class="empty-row" style="color:var(--accent-amber)">API offline — start server with start.bat</div>`;
  }
}

function renderVersionComparison(timeline) {
  if (!timeline || timeline.length < 2) {
    return `<div class="version-compare empty">Need at least two versions for comparison.</div>`;
  }

  const previous = timeline[timeline.length - 2];
  const latest = timeline[timeline.length - 1];
  const riskDelta = (latest.risk_score ?? 0) - (previous.risk_score ?? 0);
  const respDelta = (latest.prob_responder ?? 0) - (previous.prob_responder ?? 0);
  const stageChanged = (latest.stage || "--") !== (previous.stage || "--");
  const prevMarkers = new Map((previous.biomarkers || []).map(b => [b.name, b]));
  const latestMarkers = new Map((latest.biomarkers || []).map(b => [b.name, b]));
  const gained = [...latestMarkers.keys()].filter(k => !prevMarkers.has(k));
  const lost = [...prevMarkers.keys()].filter(k => !latestMarkers.has(k));
  const kept = [...latestMarkers.keys()].filter(k => prevMarkers.has(k));
  const pathwayRows = Object.entries(latest.pathways || {})
    .filter(([, v]) => v != null)
    .slice(0, 4)
    .map(([name, value]) => {
      const oldValue = previous.pathways?.[name];
      const delta = oldValue == null ? null : Number(value) - Number(oldValue);
      return `
        <div class="compare-pathway">
          <span>${name}</span>
          <strong>${formatNum(value, 2)}</strong>
          <em class="${trendClass(delta)}">${delta == null ? "new" : trendText(delta, "")}</em>
        </div>`;
    }).join("");

  return `
    <div class="version-compare">
      <div class="compare-head">
        <div>
          <span class="compare-eyebrow">Version comparison</span>
          <strong>v${previous.version_number} to v${latest.version_number}</strong>
        </div>
        <span class="tag ${latest.prediction === "Responder" ? "resp" : "non-resp"}">${latest.prediction || "--"}</span>
      </div>
      <div class="compare-metrics">
        <div class="compare-metric"><span>Risk score</span><strong>${formatNum(previous.risk_score, 0)} to ${formatNum(latest.risk_score, 0)}</strong><em class="${trendClass(riskDelta)}">${trendText(riskDelta, " pts")}</em></div>
        <div class="compare-metric"><span>Responder probability</span><strong>${formatNum(previous.prob_responder, 1)}% to ${formatNum(latest.prob_responder, 1)}%</strong><em class="${trendClass(respDelta)}">${trendText(respDelta, " pts")}</em></div>
        <div class="compare-metric"><span>Stage</span><strong>Stage ${previous.stage || "--"} to ${latest.stage || "--"}</strong><em class="${stageChanged ? "up" : "flat"}">${stageChanged ? "Changed" : "No change"}</em></div>
      </div>
      <div class="compare-grid">
        <div>
          <h4>Biomarkers</h4>
          <div class="compare-tags">
            ${gained.map(g => `<span class="tag resp">+ ${g}</span>`).join("")}
            ${lost.map(g => `<span class="tag non-resp">- ${g}</span>`).join("")}
            ${kept.map(g => `<span class="tag">${g}</span>`).join("")}
            ${(!gained.length && !lost.length && !kept.length) ? `<span class="empty-inline">No biomarker changes</span>` : ""}
          </div>
        </div>
        <div>
          <h4>Pathway shifts</h4>
          <div class="compare-pathways">${pathwayRows || `<span class="empty-inline">No pathway data</span>`}</div>
        </div>
      </div>
    </div>`;
}

async function openPatient(patientId) {
  const card = document.getElementById("patient-detail-card");
  document.getElementById("detail-patient-id").textContent = patientId;
  card.hidden = false;
  const tl = document.getElementById("patient-timeline");
  tl.innerHTML = `<div class="empty-row">Loading history...</div>`;
  try {
    const resp = await fetch(`${API_BASE}/patients/${patientId}/history`);
    const data = await resp.json();
    if (!data.timeline?.length) {
      tl.innerHTML = `<div class="empty-row">No version history</div>`;
      return;
    }
    const comparison = renderVersionComparison(data.timeline);
    const items = data.timeline.map(t => {
      const biomarkers = (t.biomarkers || []).slice(0, 4).map(b => `
        <span class="tag">${b.name}${b.drug ? `: ${b.drug}` : ""}</span>
      `).join("");
      const pathways = Object.entries(t.pathways || {})
        .filter(([, v]) => v != null)
        .slice(0, 3)
        .map(([name, value]) => `<span>${name} ${formatNum(value, 2)}</span>`)
        .join("");
      return `
      <div class="timeline-item">
        <div class="tl-date">${t.year || ""} · Version ${t.version_number}</div>
        <div class="tl-stage">Stage ${t.stage || "—"}</div>
        <div class="tl-pred">
          Risk: ${t.risk_score != null ? t.risk_score.toFixed(0) : "—"}/100 (${t.risk_level || "—"})
          · ${t.prediction || "—"}${t.confidence ? ` (${t.confidence}%)` : ""}
        </div>
        <div class="tl-extra">
          <div class="tl-tags">${biomarkers || `<span class="empty-inline">No biomarkers</span>`}</div>
          <div class="tl-pathways">${pathways || `<span class="empty-inline">No pathways</span>`}</div>
        </div>
      </div>`;
    }).join("");
    tl.innerHTML = comparison + items;
  } catch {
    tl.innerHTML = `<div class="empty-row">Could not load history</div>`;
  }
}

async function deletePatient(patientId) {
  if (!confirm(`Delete patient ${patientId} and all versions?`)) return;
  try {
    const resp = await fetch(`${API_BASE}/patients/${patientId}`, { method: "DELETE" });
    if (!resp.ok) throw new Error("Delete failed");
    showToast(`Deleted ${patientId}`, "success");
    document.getElementById("patient-detail-card").hidden = true;
    loadPatientsRegistry();
  } catch (err) {
    showToast(err.message, "error");
  }
}

// ─── Dashboard (V3) ─────────────────────────────────────────────────────────
async function loadDashboard() {
  try {
    const resp = await fetch(`${API_BASE}/dashboard/overview`);
    const d = await resp.json();
    document.getElementById("stat-patients").textContent = d.total_patients ?? 0;
    document.getElementById("stat-responders").textContent = d.responders ?? 0;
    document.getElementById("stat-non-responders").textContent = d.non_responders ?? 0;
    document.getElementById("stat-risk").textContent = d.average_risk ?? 0;

    renderDashboardCharts(d);
    const drugsEl = document.getElementById("top-drugs-list");
    drugsEl.innerHTML = (d.top_drugs || []).slice(0, 5).map(dr => `
      <div class="drug-item"><div class="drug-name">${dr.drug}</div><div class="drug-meta">Recommended: ${dr.count} patient(s)</div></div>
    `).join("") || `<div class="empty-row">No drug data yet</div>`;
  } catch {
    showToast("Dashboard unavailable — is API running?", "error");
  }
}

function renderDashboardCharts(d) {
  if (state.charts.cancer) { state.charts.cancer.destroy(); }
  if (state.charts.stage) { state.charts.stage.destroy(); }

  const cancerCtx = document.getElementById("cancer-chart")?.getContext("2d");
  const stageCtx = document.getElementById("stage-chart")?.getContext("2d");
  if (!cancerCtx || !stageCtx) return;

  const cd = d.cancer_distribution || {};
  state.charts.cancer = new Chart(cancerCtx, {
    type: "doughnut",
    data: {
      labels: Object.keys(cd),
      datasets: [{ data: Object.values(cd), backgroundColor: ["#3b82f6","#8b5cf6","#10b981","#f59e0b"] }],
    },
    options: { plugins: { legend: { labels: { color: "#7c8db0" } } } },
  });

  const sd = d.stage_distribution || {};
  state.charts.stage = new Chart(stageCtx, {
    type: "bar",
    data: {
      labels: Object.keys(sd),
      datasets: [{ label: "Patients", data: Object.values(sd), backgroundColor: "rgba(99,102,241,.7)" }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#7c8db0" }, grid: { color: "transparent" } },
        y: { ticks: { color: "#7c8db0" }, grid: { color: "rgba(30,45,69,.6)" } },
      },
    },
  });
}

function saveSettings() {
  const url = document.getElementById("settings-api-url").value.trim();
  localStorage.setItem("api_base", url);
  showToast("Settings saved — reload page to apply API URL", "success");
}

// legacy alias
async function loadPatients() { loadPatientsRegistry(); }

function quickReport(patientId) {
  document.getElementById("report-patient-id").value = patientId;
  navigateTo("report");
}

// ─── Report ───────────────────────────────────────────────────────────────────
function setFormat(fmt) {
  state.reportFormat = fmt;
  document.querySelectorAll(".format-btn").forEach(b => b.classList.remove("active"));
  document.getElementById(`format-${fmt}`).classList.add("active");
}

async function downloadReport() {
  const patientId = document.getElementById("report-patient-id").value.trim();
  if (!patientId) { showToast("Enter a Patient ID first", "error"); return; }

  const fmt = state.reportFormat;
  const urls = [];
  if (fmt === "pdf" || fmt === "both") urls.push({ url: `${API_BASE}/report/pdf`, ext: "pdf" });
  if (fmt === "html" || fmt === "both") urls.push({ url: `${API_BASE}/report/html`, ext: "html" });

  showToast("⏳ Generating report...", "info");

  for (const { url, ext } of urls) {
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ patient_id: patientId, format: ext }),
      });
      if (!resp.ok) throw new Error(await resp.text());
      const blob = await resp.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `clinical_report_${patientId}.${ext}`;
      a.click();
      showToast(`✅ ${ext.toUpperCase()} downloaded`, "success");
    } catch (err) {
      showToast(`❌ ${err.message}`, "error");
    }
  }
}

function updateReportSummary(data, patientId) {
  const el = document.getElementById("report-summary-content");
  if (!el) return;
  const isResp = data.prediction === 1;
  el.innerHTML = `
    <div style="display:flex;flex-direction:column;gap:.75rem;padding:.5rem 0">
      <div class="info-item">
        <span class="info-item-label">Patient</span>
        <span class="info-item-value">${patientId}</span>
      </div>
      <div class="info-item">
        <span class="info-item-label">Prediction</span>
        <span class="info-item-value" style="color:${isResp?"var(--accent-green)":"var(--accent-red)"}">
          ${data.label}
        </span>
      </div>
      <div class="info-item">
        <span class="info-item-label">Confidence</span>
        <span class="info-item-value">${data.confidence}%</span>
      </div>
      ${state.topFeatures.length ? `
        <div class="info-item">
          <span class="info-item-label">Top Biomarker</span>
          <span class="info-item-value" style="color:var(--accent-cyan)">${state.topFeatures[0]?.feature}</span>
        </div>` : ""}
      <div style="margin-top:.5rem">
        <button class="btn-primary" style="width:100%" onclick="navigateTo('report')">
          📋 Generate Report
        </button>
      </div>
    </div>`;
}

// ─── Toast ────────────────────────────────────────────────────────────────────
let toastTimer;
function showToast(msg, type = "info") {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = `toast ${type} show`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 3500);
}

// ─── File Upload Handling ─────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  ["expression", "mutation"].forEach(type => {
    const input = document.getElementById(`file-${type}`);
    const preview = document.getElementById(`preview-${type}`);
    if (!input) return;
    input.addEventListener("change", async e => {
      const file = e.target.files[0];
      if (!file) return;
      state.csvFiles[type] = file;
      const reader = new FileReader();
      reader.onload = async ev => {
        const lines = ev.target.result.split("\n").slice(0, 4);
        preview.innerHTML = `✓ ${file.name} loaded<br><small style="color:var(--text-muted)">${lines[0]?.substring(0,60)}...</small>`;
        showToast(`${file.name} loaded`, "success");
        const hasBoth = state.csvFiles.expression && state.csvFiles.mutation;
        toggleManualEntry(hasBoth);
        if (hasBoth) {
          try {
            await autoFillFromCSV();
          } catch (err) {
            showToast(err.message, "error");
          }
        }
        await runValidation();
      };
      reader.readAsText(file);
    });
  });
});

async function autoFillFromCSV() {
  const parsed = await parseUploadedCSV();
  document.getElementById("patient-id-input").value = parsed.resolvedId;
  Object.entries(parsed.expression).forEach(([gene, val]) => {
    const el = document.getElementById(`expr-${gene}`);
    if (el) el.value = val;
  });
  Object.entries(parsed.mutations).forEach(([gene, val]) => {
    const el = document.getElementById(`mut-${gene}`);
    if (el) el.value = val;
  });
  showToast(`CSV parsed — Patient ${parsed.resolvedId}`, "info");
}

async function loadSampleFiles(patientId) {
  try {
    const [exprResp, mutResp] = await Promise.all([
      fetch(`samples/expression_${patientId}.csv`),
      fetch(`samples/mutation_${patientId}.csv`),
    ]);
    if (!exprResp.ok || !mutResp.ok) throw new Error("Sample files not found");

    const exprBlob = await exprResp.blob();
    const mutBlob = await mutResp.blob();
    state.csvFiles.expression = new File([exprBlob], `expression_${patientId}.csv`, { type: "text/csv" });
    state.csvFiles.mutation = new File([mutBlob], `mutation_${patientId}.csv`, { type: "text/csv" });

    document.getElementById("preview-expression").innerHTML =
      `✓ expression_${patientId}.csv loaded<br><small>Sample file</small>`;
    document.getElementById("preview-mutation").innerHTML =
      `✓ mutation_${patientId}.csv loaded<br><small>Sample file</small>`;

    document.getElementById("patient-id-input").value = patientId;
    if (patientId === "P001") {
      document.getElementById("cancer-type-input").value = "LUAD";
      document.getElementById("stage-input").value = "II";
    } else if (patientId === "P002") {
      document.getElementById("cancer-type-input").value = "BRCA";
      document.getElementById("stage-input").value = "III";
    }

    toggleManualEntry(true);
    await autoFillFromCSV();
    await runValidation();
    showToast(`Sample patient ${patientId} loaded`, "success");
  } catch (err) {
    showToast(`Sample load failed: ${err.message}`, "error");
  }
}
