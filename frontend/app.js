const MAX_POINTS = 1000; // ~4 seconds @ 250 Hz
const CAL_MARGIN = 46;   // Left margin reserved for 1.0 mV calibration pulse

const leads = { lead1: [], lead2: [], lead3: [] };
const canvases = {
  lead1: document.getElementById("canvasLead1"),
  lead2: document.getElementById("canvasLead2"),
  lead3: document.getElementById("canvasLead3"),
};

// Crisp ink colors (dark navy for primary Lead II, slate ink for I & III)
const traceColors = {
  lead1: "#272b33",
  lead2: "#111317",
  lead3: "#3a404a",
};

const traceWidths = {
  lead1: 1.35,
  lead2: 1.75,
  lead3: 1.35,
};

const connBadge = document.getElementById("connBadge");
const bpmValue = document.getElementById("bpmValue");
const predLabel = document.getElementById("predLabel");
const predDesc = document.getElementById("predDesc");
const confValue = document.getElementById("confValue");
const modeValue = document.getElementById("modeValue");
const logBody = document.getElementById("logBody");
const pauseBtn = document.getElementById("pauseBtn");
const reportBtn = document.getElementById("reportBtn");
const clearLogBtn = document.getElementById("clearLogBtn");

let paused = false;
let lastLogTime = 0;
const sessionLog = [];

function resizeCanvases() {
  Object.values(canvases).forEach((canvas) => {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  });
}

window.addEventListener("resize", resizeCanvases);
resizeCanvases();

function drawThermalGrid(ctx, w, h) {
  // Minor 1mm grid (8px)
  ctx.strokeStyle = "#f4dede";
  ctx.lineWidth = 0.7;
  ctx.beginPath();
  for (let x = 0; x <= w; x += 8) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = 0; y <= h; y += 8) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  // Major 5mm grid (40px)
  ctx.strokeStyle = "#eabdbd";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= w; x += 40) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = 0; y <= h; y += 40) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();
}

function drawCalibrationPulse(ctx, h) {
  const baseY = h * 0.62;
  const pulseH = 32; // Representative 1.0 mV calibration mark
  ctx.strokeStyle = "#16181d";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(8, baseY);
  ctx.lineTo(14, baseY);
  ctx.lineTo(14, baseY - pulseH);
  ctx.lineTo(30, baseY - pulseH);
  ctx.lineTo(30, baseY);
  ctx.lineTo(38, baseY);
  ctx.stroke();
}

function drawLead(key) {
  const canvas = canvases[key];
  const ctx = canvas.getContext("2d");
  const w = canvas.getBoundingClientRect().width;
  const h = canvas.getBoundingClientRect().height;
  const data = leads[key];

  ctx.clearRect(0, 0, w, h);
  drawThermalGrid(ctx, w, h);
  drawCalibrationPulse(ctx, h);

  if (data.length < 2) return;

  let minVal = Math.min(...data);
  let maxVal = Math.max(...data);
  if (maxVal - minVal < 1.5) {
    const mid = (maxVal + minVal) / 2;
    minVal = mid - 0.75;
    maxVal = mid + 0.75;
  }
  const pad = (maxVal - minVal) * 0.14;
  minVal -= pad;
  maxVal += pad;

  const plotW = w - CAL_MARGIN;
  ctx.strokeStyle = traceColors[key];
  ctx.lineWidth = traceWidths[key];
  ctx.lineJoin = "round";
  ctx.beginPath();
  for (let i = 0; i < data.length; i++) {
    const x = CAL_MARGIN + (i / (MAX_POINTS - 1)) * plotW;
    const y = h - ((data[i] - minVal) / (maxVal - minVal)) * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function appendLog(entry) {
  sessionLog.push(entry);
  if (logBody.querySelector(".empty-row")) {
    logBody.innerHTML = "";
  }
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${entry.time}</td>
    <td>${entry.bpm}</td>
    <td><span class="code-box code-${entry.label}" style="width:22px;height:22px;font-size:0.75rem;">${entry.label}</span></td>
    <td>${entry.desc.toUpperCase()}</td>
    <td>${entry.confidence}%</td>
  `;
  logBody.prepend(tr);
  while (logBody.rows.length > 20) {
    logBody.deleteRow(logBody.rows.length - 1);
  }
}

function connectWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${protocol}://${window.location.host}/ws/ecg`);

  ws.onopen = () => {
    connBadge.innerHTML = `<span class="dot"></span>LIVE`;
    connBadge.className = "status-text status-online";
  };

  ws.onclose = () => {
    connBadge.innerHTML = `<span class="dot"></span>OFFLINE`;
    connBadge.className = "status-text status-offline";
    setTimeout(connectWebSocket, 2000);
  };

  ws.onmessage = (event) => {
    if (paused) return;
    const msg = JSON.parse(event.data);

    ["lead1", "lead2", "lead3"].forEach((key) => {
      leads[key].push(...msg[key]);
      if (leads[key].length > MAX_POINTS) {
        leads[key].splice(0, leads[key].length - MAX_POINTS);
      }
      drawLead(key);
    });

    modeValue.textContent = msg.mode;
    const a = msg.analysis;
    if (a) {
      bpmValue.textContent = a.bpm > 0 ? a.bpm : "--";
      predLabel.textContent = a.label;
      predLabel.className = `code-box code-${a.label}`;
      predDesc.textContent = a.desc.toUpperCase();
      confValue.textContent = a.confidence > 0 ? a.confidence : "--";

      const now = Date.now();
      if (a.bpm > 0 && now - lastLogTime >= 2000) {
        lastLogTime = now;
        appendLog({
          time: new Date().toLocaleTimeString(),
          bpm: a.bpm,
          label: a.label,
          desc: a.desc,
          confidence: a.confidence,
        });
      }
    }
  };
}

pauseBtn.addEventListener("click", () => {
  paused = !paused;
  pauseBtn.textContent = paused ? "RESUME" : "PAUSE";
});

clearLogBtn.addEventListener("click", () => {
  sessionLog.length = 0;
  logBody.innerHTML = `<tr><td colspan="5" class="empty-row">No readings logged yet.</td></tr>`;
});

reportBtn.addEventListener("click", () => {
  if (sessionLog.length === 0) {
    alert("No readings logged yet to generate a report.");
    return;
  }
  const counts = {};
  let bpmSum = 0;
  sessionLog.forEach((e) => {
    counts[e.label] = (counts[e.label] || 0) + 1;
    bpmSum += e.bpm;
  });
  const avgBpm = Math.round(bpmSum / sessionLog.length);
  const summaryLines = [
    "SMART PORTABLE 3-LEAD ECG — BRIEF SESSION REPORT",
    `Generated: ${new Date().toLocaleString()}`,
    `Input Source: ${modeValue.textContent}`,
    `Total Logged Readings: ${sessionLog.length}`,
    `Average Heart Rate: ${avgBpm} BPM`,
    "",
    "Classification Breakdown:",
    ...Object.entries(counts).map(([k, v]) => `  Class ${k}: ${v} reading(s)`),
    "",
    "Recent Log (Time | BPM | Class | Description | Confidence):",
    ...sessionLog.map((e) => `  ${e.time} | ${e.bpm} | ${e.label} | ${e.desc} | ${e.confidence}%`),
    "",
    "Note: Research/educational prototype. Not a medical diagnosis.",
  ];
  const blob = new Blob([summaryLines.join("\n")], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `ecg_report_${Date.now()}.txt`;
  a.click();
  URL.revokeObjectURL(url);
});

connectWebSocket();