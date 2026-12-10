const els = {
  serverStatus: document.getElementById("server-status"),
  statusText: document.getElementById("status-text"),
  footerMeta: document.getElementById("footer-model-meta"),
  tabUpload: document.getElementById("tab-upload"),
  tabCamera: document.getElementById("tab-camera"),
  uploadPane: document.getElementById("upload-pane"),
  cameraPane: document.getElementById("camera-pane"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  mobileCameraInput: document.getElementById("mobile-camera-input"),
  lanUrlBadge: document.getElementById("lan-url-badge"),
  cameraVideo: document.getElementById("camera-video"),
  cameraCanvas: document.getElementById("camera-canvas"),
  cameraHint: document.getElementById("camera-hint"),
  btnStartCamera: document.getElementById("btn-start-camera"),
  btnCaptureLeaf: document.getElementById("btn-capture-leaf"),
  btnStopCamera: document.getElementById("btn-stop-camera"),
  samplesGrid: document.getElementById("samples-grid"),
  emptyResult: document.getElementById("empty-result"),
  loadingResult: document.getElementById("loading-result"),
  activeResult: document.getElementById("active-result"),
  resultSubtitle: document.getElementById("result-subtitle"),
  latencyBadge: document.getElementById("latency-badge"),
  verdictBanner: document.getElementById("verdict-banner"),
  verdictSeverity: document.getElementById("verdict-severity"),
  verdictCategory: document.getElementById("verdict-category"),
  verdictClass: document.getElementById("verdict-class"),
  verdictScientific: document.getElementById("verdict-scientific"),
  verdictConfidence: document.getElementById("verdict-confidence"),
  voiceStatusText: document.getElementById("voice-status-text"),
  chkAutoSpeak: document.getElementById("chk-auto-speak"),
  selectDefaultLang: document.getElementById("select-default-lang"),
  btnSpeakKn: document.getElementById("btn-speak-kn"),
  btnSpeakHi: document.getElementById("btn-speak-hi"),
  btnSpeakEn: document.getElementById("btn-speak-en"),
  btnStopVoice: document.getElementById("btn-stop-voice"),
  selectVoiceEngine: document.getElementById("select-voice-engine"),
  selectVoiceSpeed: document.getElementById("select-voice-speed"),
  voiceAudioPlayer: document.getElementById("voice-audio-player"),
  voiceScriptTitle: document.getElementById("voice-script-title"),
  voiceScriptSummary: document.getElementById("voice-script-summary"),
  voiceScriptAction: document.getElementById("voice-script-action"),
  previewOriginal: document.getElementById("preview-original"),
  previewOverlay: document.getElementById("preview-overlay"),
  probBars: document.getElementById("prob-bars"),
  pathologyMetrics: document.getElementById("pathology-metrics"),
  listSymptoms: document.getElementById("list-symptoms"),
  listActions: document.getElementById("list-actions"),
  listPrevention: document.getElementById("list-prevention"),
  batchInput: document.getElementById("batch-input"),
  batchSummary: document.getElementById("batch-summary"),
  batchTableWrap: document.getElementById("batch-table-wrap"),
  batchTbody: document.getElementById("batch-tbody"),
  taxonomyGrid: document.getElementById("taxonomy-grid"),
  historyEmpty: document.getElementById("history-empty"),
  historyList: document.getElementById("history-list"),
  btnExportHistory: document.getElementById("btn-export-history"),
  btnClearHistory: document.getElementById("btn-clear-history"),
};

let mediaStream = null;
let cachedHistory = [];
let latestDiagnosis = null;
let activeTranscriptLang = "kn";
let browserVoices = [];

function refreshBrowserVoices() {
  if ("speechSynthesis" in window) {
    browserVoices = window.speechSynthesis.getVoices() || [];
  }
}

if ("speechSynthesis" in window) {
  refreshBrowserVoices();
  window.speechSynthesis.onvoiceschanged = refreshBrowserVoices;
}

function pickBrowserVoice(langCode) {
  refreshBrowserVoices();
  const target = langCode.toLowerCase();
  const exact = browserVoices.find((v) => v.lang.toLowerCase() === target);
  if (exact) return exact;
  const prefix = target.split("-")[0] + "-";
  return browserVoices.find((v) => v.lang.toLowerCase().startsWith(prefix)) || null;
}

function stopVoicePlayback() {
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  els.voiceAudioPlayer.pause();
  els.voiceAudioPlayer.currentTime = 0;
}

function updateTranscriptBox(lang) {
  activeTranscriptLang = lang;
  document.querySelectorAll(".mini-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.vlang === lang);
  });
  const advisories = latestDiagnosis?.voice_advisories;
  if (!advisories || !advisories[lang]) return;
  const item = advisories[lang];
  els.voiceScriptTitle.textContent = `${item.disease_label} • ${item.severity_label}`;
  els.voiceScriptSummary.textContent = item.summary;
  els.voiceScriptAction.textContent = `Action: ${item.action}`;
}

async function speakAdvisory(lang) {
  if (!latestDiagnosis) return;
  stopVoicePlayback();
  updateTranscriptBox(lang);

  const advisories = latestDiagnosis.voice_advisories;
  const entry = advisories?.[lang];
  if (!entry) return;

  const engineMode = els.selectVoiceEngine.value;
  const speed = parseFloat(els.selectVoiceSpeed.value || "1.0");

  // Default: play authentic pre-built native Kannada / Hindi / English MP3 audio
  if (engineMode === "native_audio") {
    const prebuiltUrl = latestDiagnosis.voice_audio_urls?.[lang];
    if (prebuiltUrl) {
      try {
        els.voiceAudioPlayer.src = prebuiltUrl;
        els.voiceAudioPlayer.playbackRate = speed;
        els.voiceAudioPlayer.classList.remove("hidden");
        await els.voiceAudioPlayer.play();
        els.voiceStatusText.textContent = `Playing native ${entry.native_label} (${entry.label}) audio`;
        return;
      } catch {
        // Fall through to /api/speak if direct audio URL playback fails
      }
    }
    await playLocalServerAudio(lang, speed);
    return;
  }

  const nativeVoice = pickBrowserVoice(entry.bcp47);
  if ("speechSynthesis" in window && nativeVoice) {
    const utter = new SpeechSynthesisUtterance(entry.spoken_native);
    utter.voice = nativeVoice;
    utter.lang = nativeVoice.lang;
    utter.rate = speed;
    els.voiceAudioPlayer.classList.add("hidden");
    els.voiceStatusText.textContent = `Speaking ${entry.native_label} via browser voice (${nativeVoice.name})`;
    utter.onend = () => {
      els.voiceStatusText.textContent = `Finished ${entry.native_label} voice output.`;
    };
    utter.onerror = () => {
      playLocalServerAudio(lang, speed);
    };
    window.speechSynthesis.speak(utter);
    return;
  }

  await playLocalServerAudio(lang, speed);
}

async function playLocalServerAudio(lang, speed = 1.0) {
  if (!latestDiagnosis) return;
  const sapiRate = speed < 0.95 ? -2 : speed > 1.05 ? 2 : 0;
  els.voiceStatusText.textContent = "Loading local native audio…";
  try {
    const res = await apiFetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        class_name: latestDiagnosis.predicted_class,
        confidence_pct: latestDiagnosis.confidence_pct,
        lang,
        rate: sapiRate,
      }),
    });
    els.voiceAudioPlayer.src = res.audio_data_url;
    els.voiceAudioPlayer.playbackRate = speed;
    els.voiceAudioPlayer.classList.remove("hidden");
    await els.voiceAudioPlayer.play();
    els.voiceStatusText.textContent = `Playing ${lang.toUpperCase()} (${res.voice_name})`;
  } catch (err) {
    els.voiceStatusText.textContent = `Voice error: ${err.message}`;
  }
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

function setLoading(isLoading) {
  els.emptyResult.classList.add("hidden");
  if (isLoading) {
    els.activeResult.classList.add("hidden");
    els.loadingResult.classList.remove("hidden");
  } else {
    els.loadingResult.classList.add("hidden");
  }
}

function fillList(ul, items) {
  ul.innerHTML = "";
  items.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    ul.appendChild(li);
  });
}

function renderDiagnosis(data, previewSrc) {
  latestDiagnosis = data;
  setLoading(false);
  els.activeResult.classList.remove("hidden");

  const info = data.disease_info;
  els.resultSubtitle.textContent = `Analyzed: ${data.filename || "leaf image"}`;
  els.latencyBadge.textContent = `${data.inference_time_ms} ms`;
  els.latencyBadge.classList.remove("hidden");

  els.verdictBanner.style.borderLeftColor = info.badge_color;
  els.verdictSeverity.style.backgroundColor = info.badge_color;
  els.verdictSeverity.textContent = `Severity: ${info.severity_level}`;
  els.verdictCategory.textContent = info.category;
  els.verdictClass.textContent = data.predicted_class;
  els.verdictScientific.textContent = info.scientific_name;
  els.verdictConfidence.textContent = `${data.confidence_pct.toFixed(1)}%`;

  els.previewOriginal.src = previewSrc;
  els.previewOverlay.src = data.diagnostic_overlay;

  // Probability bars
  els.probBars.innerHTML = "";
  data.probabilities.forEach((row) => {
    const wrapper = document.createElement("div");
    wrapper.className = "prob-row";

    const label = document.createElement("span");
    label.className = "prob-label";
    label.textContent = row.class_name;

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.width = `${Math.max(row.probability, 1.5)}%`;
    fill.style.backgroundColor = row.badge_color;
    track.appendChild(fill);

    const val = document.createElement("span");
    val.className = "prob-val";
    val.textContent = `${row.probability.toFixed(1)}%`;

    wrapper.append(label, track, val);
    els.probBars.appendChild(wrapper);
  });

  // Pathology telemetry
  const m = data.pathology_metrics;
  const metricDefs = [
    ["Healthy Green", `${m.healthy_green_pct}%`],
    ["Yellow Chlorosis", `${m.chlorosis_yellow_pct}%`],
    ["Dark Necrosis", `${m.necrosis_dark_pct}%`],
    ["Water-Soaked", `${m.water_soaked_pct}%`],
    ["Excess Green (ExG)", `${m.excess_green_index}`],
    ["Pinpoint Spots", `${m.small_spot_count}`],
    ["Large Lesion Share", `${m.large_lesion_share_pct}%`],
    ["Leaf Coverage", `${m.leaf_coverage_pct}%`],
  ];
  els.pathologyMetrics.innerHTML = "";
  metricDefs.forEach(([title, value]) => {
    const chip = document.createElement("div");
    chip.className = "metric-chip";
    const s = document.createElement("span");
    s.textContent = title;
    const st = document.createElement("strong");
    st.textContent = value;
    chip.append(s, st);
    els.pathologyMetrics.appendChild(chip);
  });

  fillList(els.listSymptoms, info.visual_symptoms);
  fillList(els.listActions, info.recommended_actions);
  fillList(els.listPrevention, info.prevention);

  updateTranscriptBox(activeTranscriptLang || els.selectDefaultLang.value || "kn");
  if (els.chkAutoSpeak.checked) {
    speakAdvisory(els.selectDefaultLang.value || "kn");
  }

  loadHistory();
}

async function classifyFile(file) {
  if (!file) return;
  const previewUrl = URL.createObjectURL(file);
  setLoading(true);
  try {
    const formData = new FormData();
    formData.append("file", file);
    const data = await apiFetch("/api/predict", { method: "POST", body: formData });
    renderDiagnosis(data, previewUrl);
  } catch (err) {
    setLoading(false);
    els.emptyResult.classList.remove("hidden");
    alert(`Classification failed: ${err.message}`);
  }
}

async function classifyBase64(dataUrl, filename = "camera_leaf.png") {
  setLoading(true);
  try {
    const data = await apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: dataUrl, filename }),
    });
    renderDiagnosis(data, dataUrl);
  } catch (err) {
    setLoading(false);
    els.emptyResult.classList.remove("hidden");
    alert(`Classification failed: ${err.message}`);
  }
}

async function classifySample(sample) {
  document.querySelectorAll(".sample-tile").forEach((el) => {
    el.classList.toggle("active", el.dataset.sampleId === sample.id);
  });
  setLoading(true);
  try {
    const data = await apiFetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: sample.id }),
    });
    renderDiagnosis(data, sample.image_url);
  } catch (err) {
    setLoading(false);
    els.emptyResult.classList.remove("hidden");
    alert(`Sample prediction failed: ${err.message}`);
  }
}

async function loadHealthAndOverview() {
  try {
    const [health, overview, samplesData] = await Promise.all([
      apiFetch("/api/health"),
      apiFetch("/api/overview"),
      apiFetch("/api/samples"),
    ]);

    els.serverStatus.classList.add("online");
    const acc = health.model_metadata?.validation_accuracy_pct;
    els.statusText.textContent = acc
      ? `Model Ready • Val Acc ${acc}% (${health.device.toUpperCase()})`
      : `Model Ready (${health.device.toUpperCase()})`;
    els.footerMeta.textContent = health.model_metadata?.architecture || "PyTorch PlantDiseaseNet";
    if (health.lan_url) {
      els.lanUrlBadge.textContent = `Phone Wi-Fi URL: ${health.lan_url}`;
      els.lanUrlBadge.classList.remove("hidden");
    }

    // Render 5 sample buttons
    els.samplesGrid.innerHTML = "";
    samplesData.samples.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-tile";
      btn.dataset.sampleId = sample.id;

      const img = document.createElement("img");
      img.src = sample.image_url;
      img.alt = `${sample.class_name} leaf sample`;

      const lbl = document.createElement("span");
      lbl.textContent = sample.class_name;

      btn.append(img, lbl);
      btn.addEventListener("click", () => classifySample(sample));
      els.samplesGrid.appendChild(btn);
    });

    // Render taxonomy reference cards
    els.taxonomyGrid.innerHTML = "";
    overview.classes.forEach((cname) => {
      const info = overview.disease_catalog[cname];
      const card = document.createElement("article");
      card.className = "tax-card";
      card.style.borderTopColor = info.badge_color;

      const title = document.createElement("h3");
      title.textContent = info.name;

      const sci = document.createElement("div");
      sci.className = "tax-sci";
      sci.textContent = `${info.scientific_name} • ${info.severity_level}`;

      const sum = document.createElement("p");
      sum.className = "tax-summary";
      sum.textContent = info.summary;

      const crops = document.createElement("div");
      crops.className = "tax-crops";
      crops.textContent = `Crops: ${info.affected_crops.join(", ")}`;

      card.append(title, sci, sum, crops);
      els.taxonomyGrid.appendChild(card);
    });
  } catch (err) {
    els.serverStatus.classList.add("error");
    els.statusText.textContent = "Backend offline";
  }
}

async function loadHistory() {
  try {
    const data = await apiFetch("/api/history");
    cachedHistory = data.history || [];
    els.historyList.innerHTML = "";
    if (cachedHistory.length === 0) {
      els.historyEmpty.classList.remove("hidden");
      return;
    }
    els.historyEmpty.classList.add("hidden");

    cachedHistory.forEach((item) => {
      const card = document.createElement("div");
      card.className = "history-item";
      card.style.borderLeft = `4px solid ${item.badge_color}`;

      const img = document.createElement("img");
      img.src = item.thumbnail;
      img.alt = item.predicted_class;

      const meta = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = `${item.predicted_class} (${item.confidence_pct}%)`;
      const fname = document.createElement("span");
      fname.textContent = item.filename;
      const dt = document.createElement("span");
      dt.textContent = `${new Date(item.timestamp).toLocaleString()} • ${item.inference_time_ms} ms`;

      meta.append(title, fname, dt);
      card.append(img, meta);
      els.historyList.appendChild(card);
    });
  } catch {
    // Non-fatal
  }
}

// Mode switching
els.tabUpload.addEventListener("click", () => {
  els.tabUpload.classList.add("active");
  els.tabCamera.classList.remove("active");
  els.uploadPane.classList.remove("hidden");
  els.cameraPane.classList.add("hidden");
});

els.tabCamera.addEventListener("click", () => {
  els.tabCamera.classList.add("active");
  els.tabUpload.classList.remove("active");
  els.cameraPane.classList.remove("hidden");
  els.uploadPane.classList.add("hidden");
});

// File upload, mobile camera input & Drag/Drop
els.fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) classifyFile(file);
  e.target.value = "";
});

els.mobileCameraInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) classifyFile(file);
  e.target.value = "";
});

["dragenter", "dragover"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  });
});

els.dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) classifyFile(file);
});

// Camera controls
function stopCamera() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  els.cameraVideo.srcObject = null;
  els.cameraHint.classList.remove("hidden");
  els.btnCaptureLeaf.disabled = true;
  els.btnStopCamera.disabled = true;
}

els.btnStartCamera.addEventListener("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    alert("Live webcam stream requires HTTPS or localhost on phones. Use the 'Take Leaf Photo (Phone Camera)' button in the Upload tab instead.");
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    els.cameraVideo.srcObject = mediaStream;
    els.cameraHint.classList.add("hidden");
    els.btnCaptureLeaf.disabled = false;
    els.btnStopCamera.disabled = false;
  } catch (err) {
    alert(`Could not access camera: ${err.message}`);
  }
});

els.btnStopCamera.addEventListener("click", stopCamera);

els.btnCaptureLeaf.addEventListener("click", () => {
  const video = els.cameraVideo;
  if (!video.videoWidth || !video.videoHeight) return;
  const canvas = els.cameraCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const dataUrl = canvas.toDataURL("image/png");
  classifyBase64(dataUrl, "camera_capture.png");
});

// Batch scouting
els.batchInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  e.target.value = "";
  if (!files.length) return;

  const formData = new FormData();
  files.forEach((f) => formData.append("files", f));

  try {
    const data = await apiFetch("/api/predict-batch", { method: "POST", body: formData });
    els.batchSummary.innerHTML = "";
    Object.entries(data.class_summary).forEach(([cname, count]) => {
      const pill = document.createElement("span");
      pill.className = "batch-pill";
      pill.textContent = `${cname}: ${count}`;
      els.batchSummary.appendChild(pill);
    });
    els.batchSummary.classList.remove("hidden");

    els.batchTbody.innerHTML = "";
    data.results.forEach((row) => {
      const tr = document.createElement("tr");
      if (row.status !== "ok") {
        tr.innerHTML = `<td></td><td colspan="6"></td>`;
        tr.children[0].textContent = row.filename;
        tr.children[1].textContent = `Error: ${row.error}`;
      } else {
        const vals = [
          row.filename,
          row.predicted_class,
          `${row.confidence_pct}%`,
          row.severity_level,
          `${row.pathology_metrics.healthy_green_pct}%`,
          `${row.pathology_metrics.necrosis_dark_pct}%`,
          `${row.pathology_metrics.small_spot_count}`,
        ];
        vals.forEach((v) => {
          const td = document.createElement("td");
          td.textContent = v;
          tr.appendChild(td);
        });
      }
      els.batchTbody.appendChild(tr);
    });
    els.batchTableWrap.classList.remove("hidden");
  } catch (err) {
    alert(`Batch scan failed: ${err.message}`);
  }
});

// History controls
els.btnClearHistory.addEventListener("click", async () => {
  await apiFetch("/api/history", { method: "DELETE" });
  loadHistory();
});

els.btnExportHistory.addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(cachedHistory, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "plantvillage_scan_history.json";
  a.click();
});

// Voice controls
els.btnSpeakKn.addEventListener("click", () => speakAdvisory("kn"));
els.btnSpeakHi.addEventListener("click", () => speakAdvisory("hi"));
els.btnSpeakEn.addEventListener("click", () => speakAdvisory("en"));
els.btnStopVoice.addEventListener("click", () => {
  stopVoicePlayback();
  els.voiceStatusText.textContent = "Voice playback stopped.";
});

document.querySelectorAll(".mini-tab").forEach((btn) => {
  btn.addEventListener("click", () => updateTranscriptBox(btn.dataset.vlang));
});

// Initialize
loadHealthAndOverview();
loadHistory();
