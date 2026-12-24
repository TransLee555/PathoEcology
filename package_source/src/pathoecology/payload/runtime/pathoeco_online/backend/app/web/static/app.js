const state = {
  activeCaseId: null,
  bundle: null,
  viewer: null,
  originalViewer: null,
  viewerSlideId: null,
  syncingViews: false,
  sessionId: getSessionId(),
  uploadedSlideId: null,
  activeRunId: null,
  activeRunStatus: null,
  runPollTimer: null,
  pipelineStages: [],
  overlayElements: [],
  overlayRows: [],
  overlayLayer: "morphology",
  overlayValueStats: null,
  overlayCanvasRaf: null,
  termIds: [],
  axisIds: [],
  selectedSpatialContext: null,
};

const $ = (id) => document.getElementById(id);

function setSelectedSpatialContext(context) {
  state.selectedSpatialContext = context || null;
  const box = $("selectedSpatialContext");
  if (!box) return;
  if (!context) {
    box.className = "selected-spatial-context empty";
    box.innerHTML = "";
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const label = context.selected_region_id || `patch_${context.selected_patch_index}`;
  box.className = "selected-spatial-context";
  box.innerHTML = `<span><strong>Selected region:</strong> ${escapeHtml(label)}</span><button id="clearSpatialSelectionBtn" class="ghost-action" type="button">Clear selection</button>`;
  $("clearSpatialSelectionBtn").addEventListener("click", () => setSelectedSpatialContext(null));
}

function selectOverlayContext(row) {
  if (!row) return;
  const regionId = String(row.region_id || "");
  const patchMatch = regionId.match(/^patch_(\d+)$/i);
  if (patchMatch) {
    setSelectedSpatialContext({ selected_patch_index: Number(patchMatch[1]) });
  } else if (regionId) {
    setSelectedSpatialContext({ selected_region_id: regionId });
  }
}

async function fetchJson(url, options = {}) {
  const headers = {
    "Content-Type": "application/json",
    "X-PathoEco-Session": state.sessionId,
    ...(options.headers || {}),
  };
  const response = await fetch(url, {
    ...options,
    headers,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${text}`);
  }
  return response.json();
}

async function checkApi() {
  try {
    await fetchJson("/api/health");
  } catch (error) {
    $("uploadStatus").textContent = "Backend is temporarily unavailable. Please refresh later.";
  }
}

async function loadSlides() {
  const list = $("slideList");
  try {
    const data = await fetchJson("/api/slides");
    const slides = data.slides || [];
    if (!slides.length) {
      list.innerHTML = "";
      return;
    }
    list.innerHTML = slides
      .map((slide) => {
        const cls = slide.readable === "true" ? "slide-chip" : "slide-chip unreadable";
        return `<button class="${cls}" data-slide-id="${escapeHtml(slide.slide_id)}" data-case-id="${escapeHtml(slide.case_id || "")}">
          ${escapeHtml(slide.filename || slide.case_id || "slide")}
        </button>`;
      })
      .join("");
    list.querySelectorAll(".slide-chip").forEach((button) => {
      button.addEventListener("click", () => {
        $("pipelineCaseId").value = button.dataset.caseId || "";
        loadViewerForSlide(button.dataset.slideId, button.dataset.caseId || null);
      });
    });
  } catch (error) {
    list.innerHTML = `<span class="viewer-note">${escapeHtml(error.message)}</span>`;
  }
}

async function loadViewer() {
  await loadViewerForSlide(state.bundle && state.bundle.slide_id, state.activeCaseId);
}

async function loadViewerForSlide(slideId, caseId = null) {
  const status = $("viewerStatus");
  if ((caseId || null) !== state.activeCaseId || slideId !== state.viewerSlideId) {
    setSelectedSpatialContext(null);
    state.termIds = [];
    populateRegionChoices();
    state.pcepProfiles = [];
    $("overlayTermTarget").innerHTML = '<option value="">Pathways load after analysis</option>';
    $("pcepTarget").innerHTML = '<option value="">PCEP loads after analysis</option>';
    $("pcepProfile").innerHTML = "";
    $("vocabularyStatus").textContent = "";
    $("regionDetailBox").textContent = "";
    $("answerBox").textContent = "";
  }
  state.activeCaseId = caseId || null;
  clearSpatialOverlays();
  for (const key of ["viewer", "originalViewer"]) {
    if (state[key]) state[key].destroy();
    state[key] = null;
  }
  if (!slideId || typeof OpenSeadragon === "undefined") {
    status.textContent = "Slide unavailable";
    return;
  }
  try {
    const source = await fetchJson(`/api/slides/tilesource?slide_id=${encodeURIComponent(slideId)}`);
    state.viewerSlideId = slideId;
    const makeViewer = (id) => OpenSeadragon({
      id, prefixUrl: "/static/osd_images/", showNavigator: false,
      showNavigationControl: id === "originalViewer", showFullPageControl: false,
      animationTime: 0.25, blendTime: 0, minZoomImageRatio: 0.85,
      visibilityRatio: 0.8, constrainDuringPan: true,
      tileSources: {
        width: source.width, height: source.height, tileSize: source.tileSize || 256,
        minLevel: source.levelOffset + source.nativeMinLevel,
        maxLevel: source.osdMaxLevel,
        getTileUrl(level, x, y) {
          const z = Math.max(source.nativeMinLevel, Math.min(source.nativeMaxLevel, level - source.levelOffset));
          return `/api/slides/tile?slide_id=${encodeURIComponent(slideId)}&z=${z}&x=${x}&y=${y}&session_id=${encodeURIComponent(state.sessionId)}`;
        },
      },
    });
    state.originalViewer = makeViewer("originalViewer");
    state.viewer = makeViewer("wsiViewer");
    bindCanvasOverlayHandlers();
    const sync = (from, to) => {
      if (state.syncingViews || !from.world.getItemCount() || !to.world.getItemCount()) return;
      state.syncingViews = true;
      to.viewport.fitBounds(from.viewport.getBounds(true), true);
      state.syncingViews = false;
    };
    for (const event of ["animation", "animation-finish", "viewport-change"]) {
      state.originalViewer.addHandler(event, () => {
        sync(state.originalViewer, state.viewer);
        scheduleCanvasOverlayDraw();
      });
    }
    const evidenceViewer = state.viewer;
    const ready = async () => {
      if (state.viewer !== evidenceViewer || evidenceViewer.__evidenceReady) return;
      evidenceViewer.__evidenceReady = true;
      evidenceViewer.world.getItemAt(0).setOpacity(0);
      bindCanvasOverlayHandlers();
      if (caseId) {
        state.activeCaseId = caseId;
        await loadMechanismVocabulary();
        await loadSpatialOverlays();
      }
    };
    evidenceViewer.addHandler("open", ready);

    if (evidenceViewer.world.getItemCount()) ready();
    state.originalViewer.addHandler("open", () => { status.textContent = "H&E loaded"; });
    if (state.originalViewer.world.getItemCount()) status.textContent = "H&E loaded";
    $("viewerNote").textContent = "";
    $("pipelineSlideId").value = slideId;
    if (caseId) $("pipelineCaseId").value = caseId;
  } catch (error) {
    status.textContent = "Slide unavailable";
    $("viewerNote").textContent = error.message;
  }
}

function setMapMode(mode) {
  $("overlayLayer").value = mode;
  document.querySelectorAll("[data-map-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mapMode === mode));
  $("termControls").hidden = mode !== "term";
  $("pcepTarget").hidden = mode !== "pcep";
  $("pcepProfile").hidden = mode !== "pcep";
  $("heatmapCanvas").hidden = mode === "pcep";
  $("wsiViewer").style.visibility = mode === "pcep" ? "hidden" : "visible";
  $("mapHeading").textContent = {morphology:"Tissue classification", term:"Pathway map", pcep:"PCEP composition"}[mode];
  if (mode === "pcep") {
    clearOverlayLegend();
    $("viewerStatus").textContent = "PCEP composition";
    renderPcepProfile();
  } else if (state.viewer && state.activeCaseId) loadSpatialOverlays();
}

function renderPcepProfile() {
  const p = (state.pcepProfiles || []).find((item) => item.id === $("pcepTarget").value);
  $("mapSelection").textContent = p ? p.id : "";
  $("pcepProfile").innerHTML = p ? `<div class="pcep-coordinate"><span>${escapeHtml(p.id)}</span><strong>${Number(p.coordinate).toFixed(3)}</strong><small>Slide-level PCA coordinate</small></div><p class="quiet">Representative pathway loadings</p><div class="pcep-terms">` + p.terms.map((t, i) => `<button data-pcep-term="${i}"><span>${escapeHtml(termLabel(t.id))}</span><small>${escapeHtml(t.role)} · ${Number(t.coefficient).toFixed(4)}</small><b>↗</b></button>`).join("") + `</div>` : "";
  $("pcepProfile").querySelectorAll("[data-pcep-term]").forEach((button) => button.addEventListener("click", () => {
    $("overlayTermSearch").value = "";
    fillTermSelect();
    $("overlayTermTarget").value = p.terms[Number(button.dataset.pcepTerm)].id;
    setMapMode("term");
  }));
}

async function uploadSlide() {
  const input = $("slideFileInput");
  const file = input.files && input.files[0];
  const caseId = $("caseIdInput").value.trim();
  if (!file) {
    $("uploadStatus").textContent = "Please choose a WSI file first.";
    return;
  }
  const form = new FormData();
  form.append("file", file);
  if (caseId) form.append("case_id", caseId);
  $("uploadSlideBtn").disabled = true;
  $("uploadProgress").style.width = "0%";
  $("uploadStatus").textContent = `Loading locally ${file.name}... 0%`;
  try {
    const data = await uploadFileInChunks(file, caseId);
    const slideId = data.slide.slide_id;
    state.uploadedSlideId = slideId;
    rememberUploadedSlide(slideId);
    $("uploadProgress").style.width = "100%";
    $("uploadStatus").textContent = `Local copy complete. Slide ID: ${slideId}`;
    $("pipelineCaseId").value = data.slide.case_id || caseId || "";
    await loadSlides();
    await loadViewerForSlide(slideId, null);
  } catch (error) {
    $("uploadStatus").textContent = `Local copy failed: ${error.message}`;
  } finally {
    $("uploadSlideBtn").disabled = false;
  }
}

async function deleteCurrentSlide(useBeacon = false) {
  const slideId = state.uploadedSlideId || $("pipelineSlideId").value.trim();
  if (!slideId) return;
  await deleteSlideById(slideId, useBeacon);
}

async function deleteSlideById(slideId, useBeacon = false) {
  const url = `/api/slides/${encodeURIComponent(slideId)}`;
  try {
    if (useBeacon && navigator.sendBeacon) {
      const blob = new Blob([], { type: "application/octet-stream" });
      navigator.sendBeacon(`${url}/delete?session_id=${encodeURIComponent(state.sessionId)}`, blob);
      return;
    }
    const response = await fetch(url, {
      method: "DELETE",
      headers: { "X-PathoEco-Session": state.sessionId },
    });
    if (!response.ok && response.status !== 404) {
      throw new Error(await response.text());
    }
    forgetUploadedSlide(slideId);
    if (state.uploadedSlideId === slideId) state.uploadedSlideId = null;
    if ($("pipelineSlideId").value.trim() === slideId) $("pipelineSlideId").value = "";
    $("pipelineCaseId").value = "";
    $("uploadProgress").style.width = "0%";
    $("uploadStatus").textContent = "Slide removed from this session.";
    resetViewer();
    await loadSlides();
  } catch (error) {
    $("uploadStatus").textContent = "Could not remove the slide. Please try again.";
  }
}

async function uploadFileInChunks(file, caseId) {
  const chunkSize = 64 * 1024 * 1024;
  const totalChunks = Math.ceil(file.size / chunkSize);
  const uploadId = makeUploadId(file);
  let finalData = null;
  for (let i = 0; i < totalChunks; i += 1) {
    const start = i * chunkSize;
    const end = Math.min(file.size, start + chunkSize);
    const form = new FormData();
    form.append("file", file.slice(start, end), file.name);
    form.append("upload_id", uploadId);
    form.append("filename", file.name);
    form.append("chunk_index", String(i));
    form.append("total_chunks", String(totalChunks));
    form.append("session_id", state.sessionId);
    if (caseId) form.append("case_id", caseId);
    finalData = await uploadWithProgress("/api/slides/upload-chunk", form, (loaded) => {
      const totalLoaded = start + loaded;
      const pct = Math.max(0, Math.min(100, Math.round((totalLoaded / file.size) * 100)));
      $("uploadProgress").style.width = `${pct}%`;
      $("uploadStatus").textContent = `Loading locally ${file.name}... ${pct}% (${formatBytes(totalLoaded)} / ${formatBytes(file.size)}, chunk ${i + 1}/${totalChunks})`;
    });
  }
  return finalData;
}

function makeUploadId(file) {
  if (window.crypto && window.crypto.randomUUID) {
    return window.crypto.randomUUID();
  }
  return `${Date.now()}_${file.name}_${file.size}`.replace(/[^A-Za-z0-9_.-]+/g, "_");
}

function uploadWithProgress(url, form, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.setRequestHeader("X-PathoEco-Session", state.sessionId);
    xhr.upload.onprogress = (event) => onProgress(event.loaded, event.lengthComputable ? event.total : 0);
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new Error(`${xhr.status} ${xhr.statusText}: ${xhr.responseText}`));
        return;
      }
      try {
        resolve(JSON.parse(xhr.responseText));
      } catch (error) {
        reject(error);
      }
    };
    xhr.onerror = () => reject(new Error("Cannot reach the local workbench."));
    xhr.send(form);
  });
}

async function createRunPlan() {
  const slideId = $("pipelineSlideId").value.trim();
  const caseId = $("pipelineCaseId").value.trim();
  const cancerType = $("cancerTypeInput").value;
  const cancerIds = { Bowel: 0, Kidney: 1, Breast: 2, Lung: 3 };
  if (!Object.prototype.hasOwnProperty.call(cancerIds, cancerType)) {
    $("runPlanStatus").textContent = "Select the known cancer context before starting inference.";
    return;
  }
  if (!slideId) {
    $("runPlanStatus").textContent = "No slide_id set.";
    return;
  }
  const safeCase = caseId || slideId.split("/").pop().replace(/\.[^.]+$/, "");
  const payload = {
    slide_id: slideId,
    case_id: safeCase,
    cancer_type: cancerType,
    cancer_type_id: cancerIds[cancerType],
    execute: true,
  };
  $("createPlanBtn").disabled = true;
  $("runPlanStatus").textContent = "Submitting analysis to the queue...";
  try {
    const data = await fetchJson("/api/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.activeRunId = data.run_id;
    state.activeRunStatus = data.status || "queued";
    state.activeCaseId = safeCase;
    $("pipelineCaseId").value = safeCase;
    retainUploadedSlide(slideId);
    $("runPlanStatus").textContent = `${data.message || "Analysis queued."} Run: ${data.run_id}`;
    $("stopRunBtn").disabled = false;
    renderPipelineProgress(data.progress || { status: data.status || "queued", stages: state.pipelineStages });
    startRunPolling(data.run_id);
  } catch (error) {
    $("runPlanStatus").textContent = error.message;
    $("createPlanBtn").disabled = false;
  }
}

function startRunPolling(runId) {
  if (state.runPollTimer) window.clearInterval(state.runPollTimer);
  pollRun(runId);
  state.runPollTimer = window.setInterval(() => pollRun(runId), 5000);
}

async function pollRun(runId) {
  try {
    const data = await fetchJson(`/api/runs/${encodeURIComponent(runId)}`);
    const status = data.status || "unknown";
    state.activeRunStatus = status;
    $("createPlanBtn").textContent = status === "failed" ? "Continue analysis" : (status === "completed" ? "View cached analysis" : "Start analysis");
    renderPipelineProgress(data.progress || { status, stages: state.pipelineStages });
    const progress = data.progress && Number.isFinite(data.progress.percent) ? ` · ${data.progress.percent}%` : "";
    const current = data.progress && data.progress.current_stage ? ` · ${stageLabel(data.progress.current_stage)}` : "";
    $("runPlanStatus").textContent = `Run ${data.run_id}: ${status}${progress}${current}`;
    if (isTerminalRunStatus(status)) {
      window.clearInterval(state.runPollTimer);
      state.runPollTimer = null;
      $("createPlanBtn").disabled = false;
      $("stopRunBtn").disabled = true;
      if (status === "completed") {
        if (data.slide_id && $("pipelineSlideId").value.trim() !== data.slide_id) {
          $("pipelineSlideId").value = data.slide_id;
        }
        renderRunOutputs(data.outputs || {});
        if (!state.viewer && data.slide_id) {
          loadViewerForSlide(data.slide_id, data.case_id || state.activeCaseId);
        }
        if (state.viewer && state.activeCaseId) {
          loadMechanismVocabulary();
          loadSpatialOverlays();
        }
      }
    }
  } catch (error) {
    $("runPlanStatus").textContent = error.message;
  }
}

async function cancelActiveRun(useBeacon = false) {
  if (!hasActiveRun()) return;
  const runId = state.activeRunId;
  const url = `/api/runs/${encodeURIComponent(runId)}/cancel`;
  state.activeRunStatus = "canceled";
  $("stopRunBtn").disabled = true;
  $("createPlanBtn").disabled = false;
  $("runPlanStatus").textContent = `Run ${runId}: canceling`;
  if (state.runPollTimer) {
    window.clearInterval(state.runPollTimer);
    state.runPollTimer = null;
  }
  if (useBeacon && navigator.sendBeacon) {
    navigator.sendBeacon(`${url}?session_id=${encodeURIComponent(state.sessionId)}`, new Blob([], { type: "application/octet-stream" }));
    return;
  }
  try {
    const data = await fetchJson(url, { method: "POST" });
    state.activeRunStatus = data.status || "canceled";
    renderPipelineProgress(data.progress || { status: state.activeRunStatus, stages: state.pipelineStages });
    $("runPlanStatus").textContent = `Run ${runId}: ${state.activeRunStatus}`;
  } catch (error) {
    $("runPlanStatus").textContent = `Could not stop run: ${error.message}`;
  }
}

function hasActiveRun() {
  return Boolean(state.activeRunId && !isTerminalRunStatus(state.activeRunStatus));
}

function isTerminalRunStatus(status) {
  return ["completed", "failed", "canceled", "planned", "unknown"].includes(status || "");
}

function renderRunOutputs(outputs) {
  $("reportBox").className = "report-box";
  if (!outputs.report_ready && !outputs.vqa_ready) {
    $("reportBox").textContent = "Analysis completed. Output summary is being indexed.";
    return;
  }
  const summary = outputs.final_mechanism_summary || outputs.vqa_short_answer || "Mechanism report generated.";
  const gameRows = (outputs.top_game_pathways || [])
    .slice(0, 3)
    .map((row) => {
      const label = row.pathway_label || row.pathway_id || "mechanism";
      const role = row.dominant_role || "role pending";
      const score = row.evidence_confidence ?? row.global_score;
      return `<div class="metric-row"><span>${escapeHtml(label)} <em>${escapeHtml(role)}</em></span><strong>${formatValue(score)}</strong></div>`;
    })
    .join("");
  const axes = (outputs.top_axes || [])
    .map((axis) => `<div class="metric-row"><span>${escapeHtml(axis.label || axis.axis_id || "axis")}</span><strong>${formatValue(axis.score)}</strong></div>`)
    .join("");
  const tx = outputs.txgame_counts || {};
  const targets = (outputs.txgame_top_targets || [])
    .slice(0, 4)
    .map((row) => `<div class="metric-row"><span>${escapeHtml(row.gene_symbol || "target")}</span><strong>${formatValue(row.score)}</strong></div>`)
    .join("");
  const drugs = (outputs.txgame_top_drugs || [])
    .slice(0, 4)
    .map((row) => `<div class="metric-row"><span>${escapeHtml(row.drug_name || "drug")} <em>${escapeHtml(row.gene_symbol || "")}</em></span><strong>${formatValue(row.score)}</strong></div>`)
    .join("");
  const contextualDrugLinks = (outputs.txgame_contextual_drug_links || [])
    .slice(0, 3)
    .map((row) => `<div class="metric-row"><span>${escapeHtml(row.drug_name || "link")} <em>${escapeHtml(row.gene_symbol || "")}</em></span><strong>${escapeHtml(row.evidence_tier || "low tier")}</strong></div>`)
    .join("");
  const txgame = outputs.txgame_ready
    ? `<div class="metric-list">
        <div class="metric-row"><span>Evidence chains</span><strong>${escapeHtml(tx.evidence_chains ?? 0)}</strong></div>
        <div class="metric-row"><span>Candidate targets</span><strong>${escapeHtml(tx.candidate_targets ?? 0)}</strong></div>
        <div class="metric-row"><span>Reportable drug hypotheses</span><strong>${escapeHtml(tx.reportable_drug_hypotheses ?? 0)}</strong></div>
        <div class="metric-row"><span>Contextual low-tier links</span><strong>${escapeHtml(tx.contextual_drug_links ?? 0)}</strong></div>
      </div>
      ${targets ? `<p class="quiet">Top targets</p><div class="metric-list compact-list">${targets}</div>` : ""}
      ${drugs ? `<p class="quiet">Reportable drug hypotheses</p><div class="metric-list compact-list">${drugs}</div>` : `<p class="quiet">No case-specific drug hypothesis meets the current evidence criteria.</p>`}
      ${contextualDrugLinks ? `<p class="quiet">Low-tier contextual links retained for audit</p><div class="metric-list compact-list">${contextualDrugLinks}</div>` : ""}
      <p class="quiet">${escapeHtml("Target and drug research evidence.")}</p>`
    : "";
  $("reportBox").innerHTML = `
    <p>${escapeHtml(summary)}</p>
    ${outputs.summary_source ? `<p class="quiet">${escapeHtml(outputs.summary_source === "canonical_pathway_pcep_and_cached_target_evidence" ? "Summary source: inferred pathway profile, canonical PCEP coordinates and cached target evidence." : "Summary source: mechanism predictions and target and drug evidence.")}</p>` : ""}
    ${gameRows ? `<div class="metric-list">${gameRows}</div>` : ""}
    ${txgame}
    ${outputs.vqa_ready ? `<p class="quiet">${escapeHtml("Bounded VQA is available in the dialogue panel and answers from the generated case bundle.")}</p>` : ""}
  `;
}

function isLowConfidenceMechanism(axes) {
  if (!axes.length) return false;
  const top = axes[0] || {};
  const label = String(top.label || top.axis_id || "");
  const score = Number(top.score);
  return (Number.isFinite(score) && score <= 0) || /organ|physiology|context/i.test(label);
}

async function loadRegionOverlays() {
  return loadSpatialOverlays();
}

async function loadSpatialOverlays() {
  if (!state.activeCaseId && $("pipelineCaseId")) {
    state.activeCaseId = $("pipelineCaseId").value.trim() || null;
  }
  if (!state.viewer || !state.activeCaseId) return;
  if ($("overlayLayer").value === "pcep") { renderPcepProfile(); return; }
  clearSpatialOverlays();
  const layer = $("overlayLayer") ? $("overlayLayer").value : "saliency";
  const termTarget = $("overlayTermTarget") ? $("overlayTermTarget").value.trim() : "";
  const axisTarget = $("overlayAxisTarget") ? $("overlayAxisTarget").value.trim() : "";
  const params = new URLSearchParams({ layer, limit: overlayRequestLimit(layer), overlay_version: "canvas_fix1" });
  if ((layer === "axis" || layer === "combo") && axisTarget) params.set("axis", axisTarget);
  if ((layer === "term" || layer === "combo") && termTarget) params.set("term", termTarget);
  if (layer === "axis" && !axisTarget) {
    $("viewerStatus").textContent = "Axis overlay needs an axis id, e.g. CUR_AXIS_09";
    return;
  }
  if (layer === "term" && !termTarget) {
    $("viewerStatus").textContent = "Term overlay needs a term name or GO id";
    return;
  }
  if (layer === "combo" && !termTarget && !axisTarget) {
    $("viewerStatus").textContent = "Combo overlay needs a term and/or axis";
    return;
  }
  try {
    const data = await fetchJson(`/api/cases/${encodeURIComponent(state.activeCaseId)}/overlays?${params.toString()}`);
    const rows = data.overlays || [];
    const valueStats = overlayValueStats(rows, layer);
    state.overlayRows = rows;
    state.overlayLayer = layer;
    state.overlayValueStats = valueStats;
    drawCanvasOverlay();
    const n = rows.length;
    const suffix = layer === "term" ? termLabel(termTarget) : layer === "axis" ? axisTarget : layer === "combo" ? [termLabel(termTarget), axisTarget].filter(Boolean).join(" + ") : "";
    const source = rows.some((row) => row.source === "cached_tissue_classification") ? "cached tissue predictions" : rows.some((row) => row.source === "full_patch_score_cache") ? "full scores" : "top-k fallback";
    renderOverlayLegend(layer, rows, valueStats, suffix);
    $("mapSelection").textContent = suffix;
    $("viewerStatus").textContent = n ? `${layer === "morphology" ? "Tissue" : "Term"} map · ${n.toLocaleString()} patches` : "No spatial map available";
  } catch (error) {
    $("viewerStatus").textContent = `Overlay load failed: ${error.message}`;
  }
}

async function loadMechanismVocabulary() {
  if (!state.activeCaseId) return;
  try {
    const data = await fetchJson(`/api/cases/${encodeURIComponent(state.activeCaseId)}/terms`);
    state.termIds = data.term_ids || [];
    state.termLabels = Object.fromEntries((data.term_options || []).map((t) => [t.id, t.label]));
    state.axisIds = data.axis_ids || [];
    fillTermSelect();
    populateRegionChoices();
    $("overlayTermTarget").disabled = !state.termIds.length;
    const components = await fetchJson(`/api/cases/${encodeURIComponent(state.activeCaseId)}/pceps`);
    state.pcepProfiles = components.profiles || [];
    $("pcepTarget").innerHTML = state.pcepProfiles.map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.id)} · ${Number(p.coordinate).toFixed(3)}</option>`).join("");
    $("vocabularyStatus").textContent = `${state.termIds.length} pathways · ${state.pcepProfiles.length} PCEP components`;
    if ($("overlayLayer").value === "pcep") renderPcepProfile();

  } catch (error) {
    state.termIds = [];
    populateRegionChoices();
    state.axisIds = [];
    $("vocabularyStatus").textContent = `Could not load pathway choices: ${error.message}`;
  }
}

function fillTermSelect() {
  const select = $("overlayTermTarget");
  const previous = select.value;
  const query = $("overlayTermSearch").value.trim().toLowerCase();
  const matches = state.termIds.filter((id) => `${id} ${termLabel(id)}`.toLowerCase().includes(query));
  select.innerHTML = matches.map((id) => `<option value="${escapeHtml(id)}">${escapeHtml(termLabel(id))}</option>`).join("") || '<option value="">No matching pathway</option>';
  if (matches.includes(previous)) select.value = previous;
}

function termLabel(id) { return state.termLabels?.[id] || id || ""; }

function fillDatalist(id, values) {
  const node = $(id);
  if (!node) return;
  node.innerHTML = (values || [])
    .map((value) => `<option value="${escapeHtml(value)}"></option>`)
    .join("");
}

function updateDatalistMatches(inputId, listId, values, maxItems = 80) {
  const input = $(inputId);
  const query = input ? input.value.trim().toLowerCase() : "";
  const source = Array.isArray(values) ? values : [];
  if (!query) {
    fillDatalist(listId, source.slice(0, maxItems));
    return;
  }
  const prefix = [];
  const contains = [];
  for (const value of source) {
    const normalized = String(value).toLowerCase();
    if (normalized.startsWith(query)) {
      prefix.push(value);
    } else if (normalized.includes(query)) {
      contains.push(value);
    }
    if (prefix.length >= maxItems) break;
  }
  const merged = prefix.length >= maxItems ? prefix : prefix.concat(contains).slice(0, maxItems);
  fillDatalist(listId, merged);
}

async function loadRegionDetail(regionId) {
  if (!state.activeCaseId || !regionId) return;
  const box = $("regionDetailBox");
  box.className = "region-detail-box";
  box.textContent = `Loading ${regionId}...`;
  try {
    const data = await fetchJson(`/api/cases/${encodeURIComponent(state.activeCaseId)}/regions/${encodeURIComponent(regionId)}?top_n=12`);
    const region = data.region || {};
    box.innerHTML = `
      <strong>${escapeHtml(regionId)}</strong>
      <span class="quiet"> · ${escapeHtml(data.source || "evidence")} · x=${formatValue(region.grid_x)} y=${formatValue(region.grid_y)}</span>
      <div class="region-detail-grid">
        <div>
          <strong>Top terms</strong>
          <div class="ranking-list">${rankingRows(data.term_ranking || [])}</div>
        </div>
        <div>
          <strong>Tissue classification</strong>
          <div class="ranking-list">${rankingRows(data.morphology || [])}</div>
        </div>
      </div>
    `;
  } catch (error) {
    box.className = "region-detail-box empty";
    box.textContent = error.message;
  }
}

function rankingRows(rows) {
  if (!rows.length) return `<div class="quiet">No ranking available.</div>`;
  return rows
    .slice(0, 12)
    .map((row) => `<div class="ranking-row"><span title="${escapeHtml(row.id || "")}">${escapeHtml(termLabel(row.id))}</span><strong>${formatValue(Number(row.score))}</strong></div>`)
    .join("");
}

function clearSpatialOverlays() {
  if (!state.viewer || !state.overlayElements.length) {
    state.overlayElements = [];
    state.overlayRows = [];
    state.overlayValueStats = null;
    clearCanvasOverlay();
    clearOverlayLegend();
    return;
  }
  for (const element of state.overlayElements) {
    try {
      state.viewer.removeOverlay(element);
    } catch (error) {

    }
  }
  state.overlayElements = [];
  state.overlayRows = [];
  state.overlayValueStats = null;
  clearCanvasOverlay();
  clearOverlayLegend();
}

function bindCanvasOverlayHandlers() {
  if (!state.viewer || state.viewer.__pathoEcoCanvasBound) return;
  state.viewer.__pathoEcoCanvasBound = true;
  ["animation", "animation-finish", "viewport-change", "resize", "open"].forEach((eventName) => {
    state.viewer.addHandler(eventName, scheduleCanvasOverlayDraw);
  });
  state.viewer.addHandler("canvas-click", (event) => {
    const hit = findOverlayHit(event.position);
    if (hit && hit.region_id) {
      event.preventDefaultAction = true;
      selectOverlayContext(hit);
      state.selectingPatch = false;
      $("selectPatchBtn").textContent = "Select region";
      $("wsiViewer").classList.remove("selecting-region");
      loadRegionDetail(hit.region_id);
    }
  });
}

function scheduleCanvasOverlayDraw() {
  if (state.overlayCanvasRaf) return;
  state.overlayCanvasRaf = window.requestAnimationFrame(() => {
    state.overlayCanvasRaf = null;
    drawCanvasOverlay();
  });
}

function clearCanvasOverlay() {
  const canvas = $("heatmapCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (ctx) ctx.clearRect(0, 0, canvas.width || 0, canvas.height || 0);
}

function drawCanvasOverlay() {
  const canvas = $("heatmapCanvas");
  const viewerEl = $("wsiViewer");
  if (!canvas || !viewerEl || !state.viewer || !state.overlayRows.length) {
    clearCanvasOverlay();
    return;
  }
  const rect = viewerEl.getBoundingClientRect();
  const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
  const cssWidth = Math.max(1, Math.round(rect.width));
  const cssHeight = Math.max(1, Math.round(rect.height));
  if (canvas.width !== Math.round(cssWidth * dpr) || canvas.height !== Math.round(cssHeight * dpr)) {
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
  }
  canvas.style.width = `${cssWidth}px`;
  canvas.style.height = `${cssHeight}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  ctx.filter = "none";
  for (const row of state.overlayRows) {
    drawOverlayRow(ctx, row, cssWidth, cssHeight);
  }
  ctx.restore();
}

function drawOverlayRow(ctx, row, canvasWidth, canvasHeight) {
  const box = overlayPixelBox(row);
  if (!box) return;
  const { x, y, w, h } = box;
  if (x > canvasWidth || y > canvasHeight || x + w < 0 || y + h < 0) return;
  const layer = state.overlayLayer || "saliency";
  const intensity = overlayIntensity(row, layer, state.overlayValueStats);
  const rgb = overlayRgb(layer, row.color_key || row.label, intensity);
  ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.92)`;
  ctx.fillRect(x, y, Math.max(1.5, w), Math.max(1.5, h));
}

function overlayPixelBox(row) {
  const imgX = Number(row.x ?? row.left ?? row.x0);
  const imgY = Number(row.y ?? row.top ?? row.y0);
  const imgW = Number(row.w ?? row.width ?? ((row.x1 !== undefined && row.x0 !== undefined) ? row.x1 - row.x0 : NaN));
  const imgH = Number(row.h ?? row.height ?? ((row.y1 !== undefined && row.y0 !== undefined) ? row.y1 - row.y0 : NaN));
  if (![imgX, imgY, imgW, imgH].every(Number.isFinite) || imgW <= 0 || imgH <= 0 || !state.viewer) return null;
  const topLeft = state.viewer.viewport.pixelFromPoint(
    state.viewer.viewport.imageToViewportCoordinates(imgX, imgY),
    true,
  );
  const bottomRight = state.viewer.viewport.pixelFromPoint(
    state.viewer.viewport.imageToViewportCoordinates(imgX + imgW, imgY + imgH),
    true,
  );
  const x = Math.min(topLeft.x, bottomRight.x);
  const y = Math.min(topLeft.y, bottomRight.y);
  const w = Math.abs(bottomRight.x - topLeft.x);
  const h = Math.abs(bottomRight.y - topLeft.y);
  return { x, y, w: Math.max(1, w), h: Math.max(1, h) };
}

function findOverlayHit(position) {
  if (!position || !state.overlayRows.length) return null;
  let best = null;
  let bestDist = Infinity;
  for (const row of state.overlayRows) {
    const box = overlayPixelBox(row);
    if (!box) continue;
    const pad = Math.max(6, Math.min(18, Math.max(box.w, box.h) * 0.35));
    if (
      position.x >= box.x - pad &&
      position.x <= box.x + box.w + pad &&
      position.y >= box.y - pad &&
      position.y <= box.y + box.h + pad
    ) {
      const cx = box.x + box.w / 2;
      const cy = box.y + box.h / 2;
      const dist = Math.hypot(position.x - cx, position.y - cy);
      if (dist < bestDist) {
        bestDist = dist;
        best = row;
      }
    }
  }
  return best;
}

function roundRect(ctx, x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

function overlayRgb(layer, key, intensity = 0.5) {
  const normalized = String(key || "").toLowerCase();
  if (layer === "morphology") {
    if (normalized.includes("tumor")) return [179, 73, 58];
    if (normalized.includes("stroma")) return [69, 107, 78];
    if (normalized.includes("lymph") || normalized.includes("immune")) return [52, 95, 150];
    if (normalized.includes("necrosis")) return [92, 87, 76];
    if (normalized.includes("adipose")) return [212, 159, 72];
    if (normalized.includes("epithelium")) return [133, 80, 132];
    return [92, 125, 91];
  }
  return heatmapRgb(intensity);
}

function overlayAlpha(value, layer, intensity = null) {
  const normalized = Number(intensity);
  if (Number.isFinite(normalized)) {
    return Math.max(0.44, Math.min(0.92, 0.42 + normalized * 0.50));
  }
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 0.70;
  if (layer === "morphology") return Math.max(0.54, Math.min(0.88, 0.50 + numeric * 0.32));
  const scaled = 1 / (1 + Math.exp(-Math.abs(numeric)));
  return Math.max(0.48, Math.min(0.90, 0.42 + scaled * 0.42));
}

function overlayValueStats(rows, layer) {
  const values = (rows || [])
    .map((row) => overlayRawValue(row, layer))
    .filter((value) => Number.isFinite(value));
  if (!values.length) return { min: 0, max: 1 };
  const sorted = values.slice().sort((a, b) => a - b);
  const low = sorted[Math.floor((sorted.length - 1) * 0.02)];
  const high = sorted[Math.floor((sorted.length - 1) * 0.98)];
  if (!Number.isFinite(low) || !Number.isFinite(high) || Math.abs(high - low) < 1e-9) {
    return { min: Math.min(...values), max: Math.max(...values) || 1 };
  }
  return { min: low, max: high };
}

function overlayRawValue(row, layer) {
  if (Number.isFinite(Number(row.intensity))) return Number(row.intensity);
  if (layer === "saliency" && Number.isFinite(Number(row.saliency))) return Number(row.saliency);
  return Number(row.value);
}

function overlayIntensity(row, layer, stats) {
  if (Number.isFinite(Number(row.intensity))) {
    return Math.max(0, Math.min(1, Number(row.intensity)));
  }
  const value = overlayRawValue(row, layer);
  if (!Number.isFinite(value)) return 0.5;
  const min = Number(stats && stats.min);
  const max = Number(stats && stats.max);
  if (!Number.isFinite(min) || !Number.isFinite(max) || Math.abs(max - min) < 1e-9) return 0.5;
  return Math.max(0, Math.min(1, (value - min) / (max - min)));
}

function overlayPointPixelSize(intensity, layer) {
  const value = Math.max(0, Math.min(1, Number(intensity) || 0));
  const minSize = layer === "morphology" ? 8 : 7;
  const maxSize = layer === "morphology" ? 16 : 20;
  return Math.round(minSize + value * (maxSize - minSize));
}

function overlayRequestLimit(layer) {
  return "8000";
}

function overlayEdgeAlpha(intensity, layer) {
  const value = Math.max(0, Math.min(1, Number(intensity) || 0));
  if (layer === "morphology") return 0.54;
  return Math.max(0.30, Math.min(0.88, 0.26 + value * 0.62));
}

function overlayPointOpacity(intensity, layer) {
  const value = Math.max(0, Math.min(1, Number(intensity) || 0));
  if (layer === "morphology") return 0.82;
  return Math.max(0.42, Math.min(0.94, 0.38 + value * 0.56));
}

function overlaySignalClass(intensity) {
  const value = Math.max(0, Math.min(1, Number(intensity) || 0));
  if (value >= 0.82) return "signal-high";
  if (value >= 0.56) return "signal-mid";
  return "signal-low";
}

function heatmapRgb(intensity) {
  const stops = [
    { t: 0.0, rgb: [56, 88, 140] },
    { t: 0.34, rgb: [47, 143, 139] },
    { t: 0.68, rgb: [216, 189, 92] },
    { t: 1.0, rgb: [185, 76, 66] },
  ];
  const x = Math.max(0, Math.min(1, Number(intensity) || 0));
  let left = stops[0];
  let right = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i += 1) {
    if (x >= stops[i].t && x <= stops[i + 1].t) {
      left = stops[i];
      right = stops[i + 1];
      break;
    }
  }
  const span = Math.max(1e-9, right.t - left.t);
  const f = (x - left.t) / span;
  return left.rgb.map((value, i) => Math.round(value + (right.rgb[i] - value) * f));
}

function renderOverlayLegend(layer, rows, stats, suffix = "") {
  const node = $("overlayLegend");
  if (!node) return;
  if (!rows || !rows.length) {
    clearOverlayLegend();
    return;
  }
  node.className = "overlay-legend";
  if (layer === "morphology") {
    const labels = Array.from(new Set(rows.map((row) => row.label || row.color_key).filter(Boolean))).slice(0, 8);
    const categories = labels
      .map((label) => {
        const rgb = overlayRgb(layer, label, 0.6);
        return `<div class="legend-category"><span class="legend-swatch" style="--swatch-rgb:${rgb.join(", ")}"></span><span>${escapeHtml(label)}</span></div>`;
      })
      .join("");
    node.innerHTML = `
      <div class="legend-title">Tissue component <span>${escapeHtml(String(rows.length))} points</span></div>
      <div class="legend-categories">${categories}</div>
      <div class="legend-note">Color indicates the predicted tissue class.</div>
    `;
    return;
  }
  const titles = {
    saliency: "Mechanism hotspot",
    axis: "Axis heatmap",
    term: "Term heatmap",
    combo: "Term + axis heatmap",
  };
  const label = suffix || (rows[0] && rows[0].label) || "";
  node.innerHTML = `
    <div class="legend-title">${escapeHtml(titles[layer] || "Spatial heatmap")} <span>${escapeHtml(String(rows.length))} points</span></div>
    <div class="legend-ramp"></div>
    <div class="legend-scale"><span>low</span><span>normalized score</span><span>high</span></div>
    <div class="legend-note">Color represents the H&E-inferred patch score; the color scale is normalized within the selected pathway.</div>
  `;
}

function overlayLegendMetric(layer, label) {
  if (layer === "axis") return label ? `support for ${label}` : "selected mechanism-axis support";
  if (layer === "term") return label ? `support for ${label}` : "selected pathway-term support";
  if (layer === "combo") return label ? `combined support for ${label}` : "combined term/axis support";
  return "normalized saliency or routing-priority evidence";
}

function clearOverlayLegend() {
  const node = $("overlayLegend");
  if (!node) return;
  node.className = "overlay-legend empty";
  node.innerHTML = "";
}

function escapeCssClass(value) {
  return String(value || "saliency").replace(/[^A-Za-z0-9_-]/g, "_");
}

function focusQaRegion(region) {
  if (!region || !state.originalViewer) return;
  const {x, y, w, h} = region;
  if (![x,y,w,h].every((v) => Number.isFinite(Number(v))) || w <= 0 || h <= 0) return;
  const viewer = state.originalViewer;
  const pad = Math.max(w, h) * 0.6;
  const bounds = viewer.viewport.imageToViewportRectangle(Math.max(0,x-pad), Math.max(0,y-pad), w+2*pad, h+2*pad);
  viewer.viewport.fitBounds(bounds, true);
  if (state.viewer?.world.getItemCount()) state.viewer.viewport.fitBounds(viewer.viewport.getBounds(true), true);
  scheduleCanvasOverlayDraw();
  if (state.focusedEvidence) viewer.removeOverlay(state.focusedEvidence);
  const marker = document.createElement("div");
  marker.className = "evidence-focus-box";
  viewer.addOverlay({element: marker, location: viewer.viewport.imageToViewportRectangle(x,y,w,h)});
  state.focusedEvidence = marker;
  selectOverlayContext(region);
  if (region.term && state.termIds.includes(region.term)) {
    $("overlayTermSearch").value = "";
    fillTermSelect();
    $("overlayTermTarget").value = region.term;
    setMapMode("term");
  }
  $("originalViewer").scrollIntoView({block:"nearest", behavior:"smooth"});
}

async function askQuestion(question) {
  const box = $("answerBox");
  if (/[\u3400-\u9fff]/.test(question)) {
    box.textContent = "Please enter your research question in English.";
    return;
  }
  $("askBtn").disabled = true;
  $("releaseMemoryBtn").disabled = true;
  $("deleteExitBtn").disabled = true;
  box.className = "answer-box empty";
  box.textContent = "Retrieving case evidence…";
  try {
    const caseId = state.activeCaseId || $("pipelineCaseId").value.trim() || "uploaded_slide";
    const data = await fetchJson(`/api/cases/${encodeURIComponent(caseId)}/qa`, {
      method: "POST",
      body: JSON.stringify({
        question,
        return_regions: true,
        return_citations: true,
        ...(/\b(?:here|selected (?:region|patch)|this (?:region|patch))\b/i.test(question) ? (state.selectedSpatialContext || {}) : {}),
      }),
    });
    box.className = "answer-box";
    const regions = data.region_grounding || [];
    const regionCards = regions.slice(0, 12).map((row, i) => {
      const params = new URLSearchParams({slide_id: state.viewerSlideId, session_id: state.sessionId,
        x: row.x, y: row.y, w: row.w, h: row.h, size: 320});
      return `<button class="qa-region-btn" data-region-index="${i}"><img loading="lazy" src="/api/slides/region?${params}" alt="${"Evidence region"} ${i+1}"><span class="qa-region-pathway" title="${escapeHtml(row.term || "")}">${escapeHtml(termLabel(row.term))}</span><span>${"Zoom to region"} ${i+1}</span></button>`;
    }).join("");
    const sourceLinks = (data.source_links || []).map((s) => `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(s.title)}</a>`).join(" · ");
    box.innerHTML = `<div class="answer-prose">${escapeHtml(data.answer)}</div>${sourceLinks ? `<div class="answer-sources">${"Sources"}: ${sourceLinks}</div>` : ""}${regionCards ? `<div class="qa-region-gallery">${regionCards}</div>` : ""}`;
    box.querySelectorAll(".qa-region-btn").forEach((button) => {
      button.addEventListener("click", () => {
        const idx = Number(button.dataset.regionIndex);
        if (Number.isInteger(idx) && regions[idx]) focusQaRegion(regions[idx]);
      });
    });
  } catch (error) {
    box.className = "answer-box empty";
    box.textContent = error.message;
  } finally {
    $("askBtn").disabled = false;
    $("releaseMemoryBtn").disabled = false;
    $("deleteExitBtn").disabled = false;
  }
}

async function releaseQuestionMemory() {
  const status = $("sessionCleanupStatus");
  $("releaseMemoryBtn").disabled = true;
  try {
    const data = await fetchJson("/api/session/release-model", {method:"POST"});
    status.textContent = data.released ? `Qwen model released · ${(data.released_bytes / 1073741824).toFixed(1)} GiB freed. The next question reloads it.` : "No question model is loaded. Analysis files are retained.";
  } catch (error) { status.textContent = error.message; }
  finally { $("releaseMemoryBtn").disabled = false; }
}

async function deleteSessionAndExit() {
  const status = $("sessionCleanupStatus");
  $("deleteExitBtn").disabled = true;
  try {
    const plan = await fetchJson("/api/session/cleanup-preview");
    const size = (plan.bytes / 1073741824).toFixed(2);
    if (!window.confirm(`Permanently delete this session’s ${plan.uploads} upload(s), ${plan.analyses} analysis folder(s), cached results and dialogue (${size} GiB), release the question model, and exit? This cannot be undone.`)) return;
    status.textContent = "Deleting session data and releasing the question model…";
    const result = await fetchJson("/api/session/delete-and-exit", {method:"POST"});
    if (!result.deleted || !result.session_ended) throw new Error("The session cleanup did not finish.");
    if (state.runPollTimer) window.clearInterval(state.runPollTimer);
    for (const viewer of [state.viewer,state.originalViewer]) if (viewer) viewer.destroy();
    state.viewer = state.originalViewer = null;
    state.overlayRows = []; state.pcepProfiles = []; state.bundle = null;
    state.selectedSpatialContext = null; state.sessionId = null;
    clearLocalSessionRecords();
    window.location.replace("/en?session=ended");
  } catch (error) { status.textContent = `Cleanup did not complete: ${error.message}`; }
  finally { $("deleteExitBtn").disabled = false; }
}

function renderSessionEnded() {
  document.querySelector("main").innerHTML = `<section class="rail-card" style="max-width:680px;margin:12vh auto;padding:32px"><h1>Session ended</h1><p>Your session’s uploads, analyses, cached results and dialogue have been removed.</p><p>The question model has been released. You can close this page.</p><button id="newSessionBtn" class="primary-action">Start a new session</button></section>`;
  $("newSessionBtn").addEventListener("click", () => window.location.replace("/en"));
}

async function loadPipelineSpec() {
  const box = $("pipelineBox");
  try {
    const spec = await fetchJson("/api/pipeline/spec");
    state.pipelineStages = spec.stages || [];
    renderPipelineProgress({ status: "waiting", percent: 0, stages: state.pipelineStages });
  } catch (error) {
    box.textContent = error.message;
  }
}

function renderPipelineProgress(progress) {
  const box = $("pipelineBox");
  const stages = progress.stages && progress.stages.length ? progress.stages : state.pipelineStages;
  const percent = Number.isFinite(progress.percent) ? Math.max(0, Math.min(100, progress.percent)) : inferProgressPercent(stages);
  const status = progress.status || "waiting";
  box.innerHTML = `
    <div class="pipeline-progress-head">
      <span>${escapeHtml(statusLabel(status))}</span>
      <strong>${percent}%</strong>
    </div>
    <div class="pipeline-progress-track">
      <div class="pipeline-progress-fill" style="width:${percent}%"></div>
    </div>
    <div class="pipeline-stage-list">
      ${stages
        .map((stage, i) => {
          const stageStatus = stage.status || "waiting";
          return `<div class="pipeline-stage stage-${escapeHtml(stageStatus)}">
            <span class="stage-index">${stageStatusIcon(stageStatus, i + 1)}</span>
            <div>
              <div class="stage-title-row">
                <strong>${escapeHtml(stage.label || stage.id)}</strong>
                <span>${escapeHtml(stageStatusDetail(stage))}</span>
              </div>
              <p>${escapeHtml(stage.purpose || "")}</p>
              ${stageStatus === "failed" && stage.error_reason ? `<p role="alert">${escapeHtml(stage.error_reason)}</p>` : ""}
            </div>
          </div>`;
        })
        .join("")}
    </div>
  `;
}

function inferProgressPercent(stages) {
  if (!stages || !stages.length) return 0;
  const done = stages.filter((stage) => stage.status === "completed").length;
  return Math.round((done / stages.length) * 100);
}

function stageStatusIcon(status, index) {
  if (status === "completed") return "✓";
  if (status === "running") return "…";
  if (status === "failed") return "!";
  if (status === "canceled") return "×";
  return String(index);
}

function statusLabel(status) {
  const labels = {
    completed: "completed",
    failed: "failed",
    canceled: "canceled",
    planned: "planned",
    queued: "queued",
    running: "running",
    waiting: "waiting",
  };
  return labels[status] || status || "waiting";
}

function stageStatusDetail(stage) {
  const base = statusLabel(stage.status || "waiting");
  if (stage.status === "running" && Number.isFinite(stage.stage_percent)) {
    return `${base} ${Math.round(stage.stage_percent)}%`;
  }
  return base;
}

function stageLabel(stageId) {
  const match = state.pipelineStages.find((stage) => stage.id === stageId);
  return match ? match.label : stageId;
}

function formatValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") return Math.abs(value) >= 100 ? value.toFixed(0) : value.toFixed(3);
  if (Array.isArray(value)) return value.slice(0, 3).join(", ");
  return String(value);
}

function formatBytes(value) {
  if (!Number.isFinite(value)) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

$("askBtn").addEventListener("click", () => askQuestion($("questionInput").value));
$("releaseMemoryBtn").addEventListener("click", releaseQuestionMemory);
$("deleteExitBtn").addEventListener("click", deleteSessionAndExit);

$("clearSlideBtn").addEventListener("click", () => {
  $("slideFileInput").value = "";
  deleteCurrentSlide(false);
});
$("uploadSlideBtn").addEventListener("click", uploadSlide);
$("createPlanBtn").addEventListener("click", createRunPlan);
$("stopRunBtn").addEventListener("click", () => cancelActiveRun(false));
$("loadOverlayBtn").addEventListener("click", loadSpatialOverlays);
$("overlayLayer").addEventListener("change", () => setMapMode($("overlayLayer").value));
document.querySelectorAll("[data-map-mode]").forEach((b) => b.addEventListener("click", () => setMapMode(b.dataset.mapMode)));
$("selectPatchBtn").addEventListener("click", () => {
  state.selectingPatch = !state.selectingPatch;
  if (state.selectingPatch && $("overlayLayer").value === "pcep") setMapMode("morphology");
  $("wsiViewer").classList.toggle("selecting-region", state.selectingPatch);
  $("selectPatchBtn").textContent = state.selectingPatch ? "Cancel selection" : "Select region";
  if (state.selectingPatch) $("viewerStatus").textContent = "Click a patch in the right-hand map";
});
$("resetViewsBtn").addEventListener("click", () => {
  for (const viewer of [state.originalViewer, state.viewer]) if (viewer) viewer.viewport.goHome();
  if (state.focusedEvidence && state.originalViewer) state.originalViewer.removeOverlay(state.focusedEvidence);
  state.focusedEvidence = null;
});
$("overlayTermSearch").addEventListener("input", fillTermSelect);
$("overlayTermTarget").addEventListener("change", () => setMapMode("term"));
$("pcepTarget").addEventListener("change", renderPcepProfile);
setMapMode("morphology");
window.addEventListener("pagehide", () => {
  if (!state.sessionId) return;

  const ids = new Set(getUploadedSlides());
  if (state.uploadedSlideId) ids.add(state.uploadedSlideId);
  const currentSlideId = $("pipelineSlideId").value.trim();
  if (currentSlideId) ids.add(currentSlideId);
  const retained = new Set(getRetainedSlides());
  ids.forEach((slideId) => {
    if (!retained.has(slideId)) deleteSlideById(slideId, true);
  });
});

function resetViewer() {
  if (state.viewer) {
    clearSpatialOverlays();
    state.viewer.destroy();
    state.viewer = null;
  }
  $("wsiViewer").innerHTML = "";
}

function getSessionId() {
  if (new URLSearchParams(window.location.search).get("session") === "ended") { clearLocalSessionRecords(); return null; }
  const key = "pathoeco_session_id";
  try {
    const existing = window.sessionStorage.getItem(key);
    if (existing) return existing;
    const value = window.crypto && window.crypto.randomUUID ? window.crypto.randomUUID() : `${Date.now()}_${Math.random()}`;
    window.sessionStorage.setItem(key, value);
    return value;
  } catch (error) {
    return `${Date.now()}_${Math.random()}`;
  }
}

function clearLocalSessionRecords() {
  for (const name of ["sessionStorage","localStorage"]) {
    try {
      const storage=window[name];
      for (const key of Object.keys(storage)) if (key.startsWith("pathoeco_")) storage.removeItem(key);
    } catch (_) { /* Storage disabled by the browser. */ }
  }
}

function getUploadedSlides() {
  try {
    return JSON.parse(window.sessionStorage.getItem("pathoeco_uploaded_slides") || "[]");
  } catch (error) {
    return [];
  }
}

function rememberUploadedSlide(slideId) {
  try {
    const ids = new Set(getUploadedSlides());
    ids.add(slideId);
    window.sessionStorage.setItem("pathoeco_uploaded_slides", JSON.stringify([...ids]));
  } catch (error) {

  }
}

function forgetUploadedSlide(slideId) {
  try {
    const ids = getUploadedSlides().filter((item) => item !== slideId);
    window.sessionStorage.setItem("pathoeco_uploaded_slides", JSON.stringify(ids));
    const retained = getRetainedSlides().filter((item) => item !== slideId);
    window.sessionStorage.setItem("pathoeco_retained_slides", JSON.stringify(retained));
  } catch (error) {

  }
}

function getRetainedSlides() {
  try {
    return JSON.parse(window.sessionStorage.getItem("pathoeco_retained_slides") || "[]");
  } catch (error) {
    return [];
  }
}

function retainUploadedSlide(slideId) {
  try {
    const ids = new Set(getRetainedSlides());
    ids.add(slideId);
    window.sessionStorage.setItem("pathoeco_retained_slides", JSON.stringify([...ids]));
  } catch (error) {

  }
}

async function restoreRecentRun() {
  try {
    const data = await fetchJson("/api/runs");
    const runs = [...(data.runs || [])].sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
    if (!runs.length) return;
    const run = runs[0];
    state.activeRunId = run.run_id;
    state.activeRunStatus = run.status;
    state.activeCaseId = run.case_id;
    $("pipelineCaseId").value = run.case_id || "";
    $("pipelineSlideId").value = run.slide_id || "";
    if (run.cancer_type) $("cancerTypeInput").value = run.cancer_type;
    retainUploadedSlide(run.slide_id);
    $("createPlanBtn").disabled = !isTerminalRunStatus(run.status);
    $("stopRunBtn").disabled = isTerminalRunStatus(run.status);
    await loadViewerForSlide(run.slide_id, run.case_id);
    startRunPolling(run.run_id);
  } catch (error) {
    $("runPlanStatus").textContent = `Could not restore the saved analysis: ${error.message}`;
  }
}

(async () => {
  if (!state.sessionId) { renderSessionEnded(); return; }
  await Promise.all([checkApi(), loadSlides(), loadPipelineSpec()]);
  await restoreRecentRun();
})();

function resetComparison() {
  state.comparison = null;
  $("regionCSV").disabled = true;
  $("regionResult").textContent = "Select three different spatial pathways.";
}
function populateRegionChoices() {
  resetComparison();
  ["A","B","C"].forEach((key, i) => {
    const select = $("region" + key);
    select.replaceChildren(...state.termIds.map(id => new Option(termLabel(id), id)));
    select.selectedIndex = i < state.termIds.length ? i : -1;
  });
}
$("hotspots").addEventListener("input", resetComparison);
$("regionCompare").onclick = async () => {
  resetComparison();
  const caseId = state.activeCaseId;
  const terms = ["A","B","C"].map(id => $("region" + id).value);
  if (!caseId || !terms.every(Boolean) || new Set(terms).size !== 3) return;
  const percent = $("regionPct").value;
  if (!$("regionPct").reportValidity() || !percent) return;
  const mode = $("regionMode").value;
  const query = new URLSearchParams({term_a:terms[0],term_b:terms[1],term_c:terms[2],percent,mode});
  const token = {};
  state.comparison = token;
  const result = $("regionResult");
  result.textContent = "Comparing spatial ranks…";
  try {
    const data = await fetchJson("/api/cases/" + encodeURIComponent(caseId) + "/hotspots?" + query);
    if (state.comparison !== token || state.activeCaseId !== caseId) return;
    result.textContent = data.rows.length + " of " + data.n + " patches selected (top " + data.k + " per pathway). ";
    for (const [id,x,y,x2,y2] of data.rows.slice(0,12)) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = "#" + id;
      button.onclick = () => focusQaRegion({x,y,w:x2-x,h:y2-y,region_id:"patch_"+id});
      result.append(button);
    }
    $("regionCSV").disabled = !data.rows.length;
    $("regionCSV").onclick = () => {
      if (state.comparison !== token || state.activeCaseId !== caseId) return;
      const header = [...data.columns, "top_percent","selection","term_A","term_B","term_C"];
      const rows = data.rows.map(row => [...row, percent, mode, ...data.terms]);
      const quote = v => '"' + String(v).replace(/^[=+@-]/,"'$&").replaceAll('"','""') + '"';
      const csv = [header,...rows].map(row => row.map(quote).join(",")).join("\r\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
      a.download = "selected-patches.csv";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    };
  } catch (err) {
    if (state.comparison === token) result.textContent = err.message;
  }
};

$("modelBrowser").addEventListener("click", event => {
  event.preventDefault();
  const frame = $("modelView");
  frame.onload = () => frame.contentWindow.postMessage({
    type: "local-slide", session: state.sessionId,
    slide: $("pipelineSlideId").value.trim() || state.viewerSlideId,
    tissue: $("cancerTypeInput").value
  }, location.origin);
  frame.src = "/static/clinical26.html";
  $("modelDialog").showModal();
});
$("modelDialog").addEventListener("close", () => {
  $("modelView").onload = null;
  $("modelView").src = "about:blank";
});
