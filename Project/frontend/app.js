/* Frontend Controller for Conversational Vietnamese TTS */

const DEFAULT_LOCAL_API = "http://127.0.0.1:8000";
const DEFAULT_CLOUD_API = "https://nhphuc210-vn-conv-tts.hf.space";
const STORAGE_KEY = "conv_tts_api_base_url";

function resolveInitialApiUrl() {
  const params = new URLSearchParams(window.location.search);
  const queryApi = params.get("api");
  if (queryApi) return queryApi.replace(/\/+$/, "");

  const saved = localStorage.getItem(STORAGE_KEY);
  // Nếu trang chạy trên HTTPS (Vercel) nhưng localStorage vẫn lưu http://127.0.0.1 cũ thì tự nâng lên Cloud API
  if (saved) {
    const cleaned = saved.replace(/\/+$/, "");
    const isLocalHost = window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost";
    if (isLocalHost || !cleaned.startsWith("http://127.0.0.1")) {
      return cleaned;
    }
  }
  // Nếu được phục vụ trực tiếp từ FastAPI cục bộ (port 8000) thì dùng cùng origin
  if (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") {
    if (window.location.port === "8000") {
      return window.location.origin;
    }
    return DEFAULT_LOCAL_API;
  }
  return DEFAULT_CLOUD_API;
}

let apiBaseUrl = resolveInitialApiUrl();
let selectedAct = "question";
let singleF0Chart = null;
let tripletOverlayChart = null;
let lastSingleObjectUrl = null;
let lastTripletObjectUrls = [];

// ==================== HELPERS ====================

function showToast(msg, durationMs = 3500) {
  const toast = document.getElementById("toast");
  toast.textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), durationMs);
}

function base64ToBlobUrl(b64, mime = "audio/wav") {
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: mime });
  return { url: URL.createObjectURL(blob), arrayBuffer: bytes.buffer };
}

function clusterColor(val) {
  // Ánh xạ cụm 1 (xanh lạnh trầm) -> 8 (tím trung tính) -> 15 (đỏ ấm bổng)
  if (val === 0) return "#94a3b8";
  const ratio = Math.max(0, Math.min(1, (val - 1) / 14));
  const hue = Math.round(215 - ratio * 205); // 215 (blue) -> 10 (red)
  return `hsl(${hue}, 78%, 46%)`;
}

function renderTokenPills(containerId, values, phonemes = null, maxShow = 22) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  if (!values || values.length === 0) {
    container.innerHTML = '<span class="muted">Không có dữ liệu nhãn</span>';
    return;
  }

  const limit = Math.min(values.length, maxShow);
  for (let i = 0; i < limit; i++) {
    const v = values[i];
    const pill = document.createElement("span");
    pill.className = "token-pill";
    pill.style.background = clusterColor(v);
    if (phonemes && phonemes[i]) {
      pill.innerHTML = `<span>${v}</span><small>${phonemes[i]}</small>`;
    } else {
      pill.textContent = String(v);
    }
    container.appendChild(pill);
  }

  if (values.length > maxShow) {
    const more = document.createElement("span");
    more.className = "muted";
    more.style.alignSelf = "center";
    more.textContent = `+${values.length - maxShow} âm vị`;
    container.appendChild(more);
  }
}

async function drawWaveformFromArrayBuffer(arrayBuffer, canvasId) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const audioCtx = new AudioCtx();
    const decoded = await audioCtx.decodeAudioData(arrayBuffer.slice(0));
    const data = decoded.getChannelData(0);
    const step = Math.max(1, Math.floor(data.length / w));
    const amp = h / 2;

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(0, amp);
    ctx.lineTo(w, amp);
    ctx.stroke();

    ctx.fillStyle = "#2563eb";
    for (let x = 0; x < w; x++) {
      let min = 1.0, max = -1.0;
      const start = x * step;
      for (let j = 0; j < step && start + j < data.length; j++) {
        const v = data[start + j];
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const yTop = (1 + min) * amp;
      const barH = Math.max(1, (max - min) * amp);
      ctx.fillRect(x, yTop, 1.2, barH);
    }
    await audioCtx.close();
  } catch (err) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.fillText("Không thể giải mã dạng sóng trong trình duyệt", 14, h / 2);
  }
}

// ==================== API HEALTH CHECK ====================

async function checkApiHealth() {
  const badge = document.getElementById("apiStatusBadge");
  const textEl = document.getElementById("apiStatusText");
  badge.className = "status-pill status-checking";
  textEl.textContent = "Đang kết nối API...";

  try {
    const res = await fetch(`${apiBaseUrl}/health`, { method: "GET" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    badge.className = "status-pill status-online";
    textEl.textContent = data.neural_prosody_predictor_loaded
      ? "API Sẵn sàng • PyTorch Predictor ON"
      : "API Sẵn sàng (DSP Mode)";

    if (Array.isArray(data.available_voices) && data.available_voices.length > 0) {
      ["singleVoice", "tripletVoice"].forEach((selId) => {
        const sel = document.getElementById(selId);
        const prev = sel.value;
        sel.innerHTML = "";
        data.available_voices.forEach((v) => {
          const opt = document.createElement("option");
          opt.value = String(v.id);
          opt.textContent = v.label;
          sel.appendChild(opt);
        });
        if ([...sel.options].some((o) => o.value === prev)) {
          sel.value = prev;
        }
      });
    }
  } catch (err) {
    badge.className = "status-pill status-offline";
    textEl.textContent = "Chưa kết nối Backend";
  }
}

// ==================== TAB 1: SINGLE SYNTHESIS ====================

function setSelectedAct(act) {
  selectedAct = act;
  document.querySelectorAll("#actSelector .act-card").forEach((card) => {
    card.classList.toggle("active", card.dataset.act === act);
  });
}

async function handleAutoDetect() {
  const text = document.getElementById("singleText").value.trim();
  if (!text) {
    showToast("⚠️ Vui lòng nhập văn bản trước khi nhận diện.");
    return;
  }

  try {
    const res = await fetch(`${apiBaseUrl}/api/v1/classify-sentence`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setSelectedAct(data.sentence_type);

    const banner = document.getElementById("detectBanner");
    banner.textContent = data.explanation;
    banner.classList.remove("hidden");
  } catch (err) {
    showToast(`❌ Không gọi được API nhận diện (${err.message}). Kiểm tra Backend đang chạy tại ${apiBaseUrl}`);
  }
}

function renderSingleF0Chart(contour, act) {
  const ctx = document.getElementById("singleF0Chart").getContext("2d");
  if (singleF0Chart) singleF0Chart.destroy();

  const colorMap = {
    question: "#db2777",
    confirmation: "#2563eb",
    repetition: "#ea580c",
    neutral: "#475569",
  };
  const stroke = colorMap[act] || "#2563eb";

  singleF0Chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: contour.times_sec.map((t) => `${t.toFixed(2)}s`),
      datasets: [
        {
          label: "Cao độ F0 (Hz)",
          data: contour.f0_hz,
          borderColor: stroke,
          backgroundColor: `${stroke}22`,
          borderWidth: 2.5,
          pointRadius: 2.2,
          tension: 0.25,
          spanGaps: false,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: true, position: "top" },
      },
      scales: {
        y: {
          title: { display: true, text: "Tần số (Hz)" },
          suggestedMin: 100,
        },
        x: {
          ticks: { maxTicksLimit: 10 },
        },
      },
    },
  });
}

async function handleSingleSynthesize() {
  const text = document.getElementById("singleText").value.trim();
  if (!text) {
    showToast("⚠️ Vui lòng nhập câu tiếng Việt.");
    return;
  }

  const btn = document.getElementById("singleSynthBtn");
  btn.disabled = true;
  btn.textContent = "⏳ Đang tổng hợp & phân tích F0...";

  try {
    const payload = {
      text,
      sentence_type: selectedAct,
      speaker_id: parseInt(document.getElementById("singleVoice").value, 10),
      pitch_shift: parseFloat(document.getElementById("pitchShiftSlider").value),
      speed: parseFloat(document.getElementById("speedSlider").value),
      pitch_range: parseFloat(document.getElementById("rangeSlider").value),
      return_base64: true,
    };

    const res = await fetch(`${apiBaseUrl}/api/v1/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errTxt = await res.text();
      throw new Error(`HTTP ${res.status}: ${errTxt}`);
    }

    const data = await res.json();
    document.getElementById("singleEmptyState").classList.add("hidden");
    document.getElementById("singleResultArea").classList.remove("hidden");

    if (data.audio_base64) {
      if (lastSingleObjectUrl) URL.revokeObjectURL(lastSingleObjectUrl);
      const { url, arrayBuffer } = base64ToBlobUrl(data.audio_base64);
      lastSingleObjectUrl = url;

      const audioEl = document.getElementById("singleAudioPlayer");
      audioEl.src = url;
      audioEl.play().catch(() => {});

      const dlBtn = document.getElementById("singleDownloadBtn");
      dlBtn.href = url;
      dlBtn.download = `tts_${data.sentence_type}.wav`;
      dlBtn.classList.remove("disabled");

      drawWaveformFromArrayBuffer(arrayBuffer, "singleWaveformCanvas");
    }

    const am = data.acoustic_metrics;
    document.getElementById("kpiMeanF0").textContent = `${am.mean_f0_hz} Hz`;
    document.getElementById("kpiHeadF0").textContent = `${am.head_f0_hz} Hz`;
    document.getElementById("kpiTailF0").textContent = `${am.tail_f0_hz} Hz`;
    document.getElementById("kpiRtf").textContent = `${data.duration_sec}s / ${data.rtf}`;

    renderSingleF0Chart(data.f0_contour, data.sentence_type);
    renderTokenPills("acousticTokensRow", am.acoustic_f0_tokens_15);

    const np = data.neural_prosody_prediction;
    const npSec = document.getElementById("neuralTokensSection");
    if (np && np.f0) {
      npSec.classList.remove("hidden");
      document.getElementById("neuralPhonemeCount").textContent = `${np.phonemes.length} âm vị`;
      renderTokenPills("neuralF0TokensRow", np.f0, np.phonemes, 20);
      renderTokenPills("neuralDurTokensRow", np.dur, np.phonemes, 20);
    } else {
      npSec.classList.add("hidden");
    }
  } catch (err) {
    showToast(`❌ Lỗi tổng hợp: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "🚀 Tổng hợp Tiếng nói & Phân tích Ngữ điệu";
  }
}

// ==================== TAB 2: TRIPLET COMPARISON ====================

function renderTripletOverlayChart(variants) {
  const ctx = document.getElementById("tripletOverlayChart").getContext("2d");
  if (tripletOverlayChart) tripletOverlayChart.destroy();

  const meta = {
    neutral: { label: "Trung tính (Baseline)", color: "#64748b", dash: [6, 4] },
    question: { label: "❓ Câu hỏi", color: "#db2777", dash: [] },
    confirmation: { label: "✅ Câu xác nhận", color: "#2563eb", dash: [] },
    repetition: { label: "🔄 Câu nhắc lại", color: "#ea580c", dash: [] },
  };

  const labels = (variants.neutral?.f0_contour?.norm_pct || []).map((p) => `${p}%`);
  const datasets = ["neutral", "question", "confirmation", "repetition"].map((key) => {
    const v = variants[key];
    return {
      label: meta[key].label,
      data: v?.f0_contour?.f0_hz || [],
      borderColor: meta[key].color,
      borderDash: meta[key].dash,
      borderWidth: key === "neutral" ? 1.8 : 2.5,
      pointRadius: 1.5,
      tension: 0.25,
      spanGaps: false,
    };
  });

  tripletOverlayChart = new Chart(ctx, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      plugins: { legend: { position: "top" } },
      scales: {
        x: {
          title: { display: true, text: "Tiến trình câu (%)" },
          ticks: { maxTicksLimit: 10 },
        },
        y: {
          title: { display: true, text: "Cao độ F0 (Hz)" },
          suggestedMin: 100,
        },
      },
    },
  });
}

async function handleTripletCompare() {
  const text = document.getElementById("tripletText").value.trim();
  if (!text) {
    showToast("⚠️ Vui lòng nhập văn bản cần đối chiếu.");
    return;
  }

  const btn = document.getElementById("tripletSynthBtn");
  btn.disabled = true;
  btn.textContent = "⏳ Đang sinh 4 biến thể...";

  try {
    const payload = {
      text,
      speaker_id: parseInt(document.getElementById("tripletVoice").value, 10),
      pitch_range: parseFloat(document.getElementById("tripletRange").value),
      speed: 1.0,
      return_base64: true,
    };

    const res = await fetch(`${apiBaseUrl}/api/v1/tts-triplet`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const errTxt = await res.text();
      throw new Error(`HTTP ${res.status}: ${errTxt}`);
    }

    const data = await res.json();
    document.getElementById("tripletResultsArea").classList.remove("hidden");

    lastTripletObjectUrls.forEach((u) => URL.revokeObjectURL(u));
    lastTripletObjectUrls = [];

    const cardOrder = [
      { key: "neutral", title: "⚪ Trung tính", cls: "border-neutral" },
      { key: "question", title: "❓ Câu hỏi", cls: "border-question" },
      { key: "confirmation", title: "✅ Câu xác nhận", cls: "border-confirmation" },
      { key: "repetition", title: "🔄 Câu nhắc lại", cls: "border-repetition" },
    ];

    const grid = document.getElementById("tripletCardsGrid");
    const tbody = document.getElementById("tripletTableBody");
    grid.innerHTML = "";
    tbody.innerHTML = "";

    for (const item of cardOrder) {
      const v = data.variants[item.key];
      const am = v.acoustic_metrics;
      const { url } = base64ToBlobUrl(v.audio_base64);
      lastTripletObjectUrls.push(url);

      const dHeadStr = am.delta_head_hz >= 0 ? `+${am.delta_head_hz}` : `${am.delta_head_hz}`;
      const dTailStr = am.delta_tail_hz >= 0 ? `+${am.delta_tail_hz}` : `${am.delta_tail_hz}`;

      const card = document.createElement("div");
      card.className = `triplet-card ${item.cls}`;
      card.innerHTML = `
        <div class="triplet-card-head">
          <strong>${item.title}</strong>
          <a class="btn-outline-sm" href="${url}" download="triplet_${item.key}.wav">⬇️ WAV</a>
        </div>
        <audio controls src="${url}"></audio>
        <div class="triplet-mini-stats">
          <span>Thời lượng: <b>${v.duration_sec}s</b> • F0 TB: <b>${am.mean_f0_hz} Hz</b></span>
          <span>Đầu câu: <b>${am.head_f0_hz} Hz</b> (${dHeadStr})</span>
          <span>Đuôi câu: <b>${am.tail_f0_hz} Hz</b> (${dTailStr})</span>
        </div>
      `;
      grid.appendChild(card);

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${item.title}</strong></td>
        <td>${v.duration_sec}s</td>
        <td>${am.mean_f0_hz} Hz</td>
        <td>${am.head_f0_hz} Hz <small>(${dHeadStr})</small></td>
        <td>${am.tail_f0_hz} Hz <small>(${dTailStr})</small></td>
      `;
      tbody.appendChild(tr);
    }

    renderTripletOverlayChart(data.variants);
  } catch (err) {
    showToast(`❌ Lỗi so sánh bộ ba: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ So sánh cả 3 Ngữ điệu";
  }
}

// ==================== INITIALIZATION ====================

document.addEventListener("DOMContentLoaded", () => {
  const apiInput = document.getElementById("apiBaseUrlInput");
  apiInput.value = apiBaseUrl;

  checkApiHealth();

  document.getElementById("toggleApiConfigBtn").addEventListener("click", () => {
    document.getElementById("apiConfigPanel").classList.toggle("hidden");
  });

  document.getElementById("saveApiUrlBtn").addEventListener("click", () => {
    const val = apiInput.value.trim().replace(/\/+$/, "");
    if (!val) return;
    apiBaseUrl = val;
    localStorage.setItem(STORAGE_KEY, val);
    checkApiHealth();
    showToast(`Đã cập nhật API URL: ${val}`);
  });

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Dialogue act cards
  document.querySelectorAll("#actSelector .act-card").forEach((card) => {
    card.addEventListener("click", () => setSelectedAct(card.dataset.act));
  });

  // Sliders live display
  const pitchSlider = document.getElementById("pitchShiftSlider");
  pitchSlider.addEventListener("input", () => {
    const v = parseFloat(pitchSlider.value);
    document.getElementById("pitchShiftVal").textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)} st`;
  });

  const speedSlider = document.getElementById("speedSlider");
  speedSlider.addEventListener("input", () => {
    document.getElementById("speedVal").textContent = `${parseFloat(speedSlider.value).toFixed(2)}x`;
  });

  const rangeSlider = document.getElementById("rangeSlider");
  rangeSlider.addEventListener("input", () => {
    document.getElementById("rangeVal").textContent = `${parseFloat(rangeSlider.value).toFixed(2)}x`;
  });

  const tripletRange = document.getElementById("tripletRange");
  tripletRange.addEventListener("input", () => {
    document.getElementById("tripletRangeVal").textContent = `${parseFloat(tripletRange.value).toFixed(2)}x`;
  });

  // Preset chips
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("singleText").value = chip.dataset.text;
      setSelectedAct(chip.dataset.act);
    });
  });

  document.querySelectorAll(".triplet-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("tripletText").value = chip.dataset.text;
    });
  });

  // Action buttons
  document.getElementById("autoDetectBtn").addEventListener("click", handleAutoDetect);
  document.getElementById("singleSynthBtn").addEventListener("click", handleSingleSynthesize);
  document.getElementById("tripletSynthBtn").addEventListener("click", handleTripletCompare);
});

