const canvas = document.getElementById("graphCanvas");
const ctx = canvas.getContext("2d");

const fitBtn = document.getElementById("fitBtn");
const clearBtn = document.getElementById("clearBtn");
const undoBtn = document.getElementById("undoBtn");
const sampleBtn = document.getElementById("sampleBtn");
const liveFitToggle = document.getElementById("liveFitToggle");

const equationText = document.getElementById("equationText");
const modelText = document.getElementById("modelText");
const scoreText = document.getElementById("scoreText");
const pointCount = document.getElementById("pointCount");
const strokeCount = document.getElementById("strokeCount");
const rmsError = document.getElementById("rmsError");

let strokes = [];
let drawing = false;
let currentStroke = [];
let fitted = null;

const graph = {
  xMin: -10,
  xMax: 10,
  yMin: -10,
  yMax: 10
};

function toGraphX(px) {
  return graph.xMin + (px / canvas.width) * (graph.xMax - graph.xMin);
}

function toGraphY(py) {
  return graph.yMax - (py / canvas.height) * (graph.yMax - graph.yMin);
}

function toCanvasX(x) {
  return ((x - graph.xMin) / (graph.xMax - graph.xMin)) * canvas.width;
}

function toCanvasY(y) {
  return ((graph.yMax - y) / (graph.yMax - graph.yMin)) * canvas.height;
}

function setGraphBoundsFromPoints(points) {
  if (!points.length) return;
  const xs = points.map(p => p.x);
  const ys = points.map(p => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  const padX = Math.max((maxX - minX) * 0.2, 2);
  const padY = Math.max((maxY - minY) * 0.2, 2);

  graph.xMin = minX - padX;
  graph.xMax = maxX + padX;
  graph.yMin = minY - padY;
  graph.yMax = maxY + padY;

  if (graph.xMax - graph.xMin < 2) {
    graph.xMin -= 1;
    graph.xMax += 1;
  }
  if (graph.yMax - graph.yMin < 2) {
    graph.yMin -= 1;
    graph.yMax += 1;
  }
}

function resizeCanvasForDPR() {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(900, rect.width);
  const height = Math.max(560, Math.round(width * 0.62));

  canvas.style.height = `${height}px`;
  canvas.style.width = "100%";
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function getCanvasSize() {
  return {
    width: canvas.width / (window.devicePixelRatio || 1),
    height: canvas.height / (window.devicePixelRatio || 1)
  };
}

function allPoints() {
  return strokes.flatMap(stroke => stroke.map(p => ({ x: p.x, y: p.y })));
}

function drawGrid(width, height) {
  ctx.save();
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  const stepX = width / 10;
  const stepY = height / 10;

  ctx.strokeStyle = "rgba(30, 45, 80, 0.08)";
  ctx.lineWidth = 1;

  for (let x = 0; x <= width; x += stepX) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }

  for (let y = 0; y <= height; y += stepY) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  const x0 = toCanvasX(0);
  const y0 = toCanvasY(0);

  ctx.strokeStyle = "#203055";
  ctx.lineWidth = 2;

  ctx.beginPath();
  ctx.moveTo(0, y0);
  ctx.lineTo(width, y0);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x0, 0);
  ctx.lineTo(x0, height);
  ctx.stroke();

  ctx.fillStyle = "#5b6b89";
  ctx.font = "12px Inter, sans-serif";
  ctx.fillText(`${graph.xMin.toFixed(0)}`, 8, y0 - 8);
  ctx.fillText(`${graph.xMax.toFixed(0)}`, width - 48, y0 - 8);
  ctx.fillText(`${graph.yMax.toFixed(0)}`, x0 + 8, 16);
  ctx.fillText(`${graph.yMin.toFixed(0)}`, x0 + 8, height - 10);

  ctx.restore();
}

function drawStroke(stroke, color = "#0d1731", thickness = 3) {
  if (stroke.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = thickness;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(toCanvasX(stroke[0].x), toCanvasY(stroke[0].y));
  for (let i = 1; i < stroke.length; i++) {
    ctx.lineTo(toCanvasX(stroke[i].x), toCanvasY(stroke[i].y));
  }
  ctx.stroke();
  ctx.restore();
}

function drawPrediction(model) {
  if (!model || typeof model.predict !== "function") return;
  const { width, height } = getCanvasSize();
  const samples = 250;

  ctx.save();
  ctx.strokeStyle = "#ff5d7a";
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();

  let started = false;
  for (let i = 0; i < samples; i++) {
    const x = graph.xMin + (i / (samples - 1)) * (graph.xMax - graph.xMin);
    const y = model.predict(x);
    if (!Number.isFinite(y)) {
      started = false;
      continue;
    }
    const cx = toCanvasX(x);
    const cy = toCanvasY(y);

    if (!started) {
      ctx.moveTo(cx, cy);
      started = true;
    } else {
      ctx.lineTo(cx, cy);
    }
  }
  ctx.stroke();
  ctx.restore();
}

function render() {
  const { width, height } = getCanvasSize();

  const points = allPoints();
  if (points.length) {
    setGraphBoundsFromPoints(points);
  }

  drawGrid(width, height);

  for (const stroke of strokes) {
    drawStroke(stroke);
  }

  if (currentStroke.length > 1) {
    drawStroke(currentStroke, "#0b1020", 3.5);
  }

  if (fitted && fitted.predict) {
    drawPrediction(fitted);
  }

  updateStats();
}

function updateStats() {
  const points = allPoints();
  pointCount.textContent = String(points.length);
  strokeCount.textContent = String(strokes.length);

  if (!fitted) {
    equationText.textContent = points.length ? "Press “Find Equation” to fit." : "Draw something to begin.";
    modelText.textContent = "—";
    scoreText.textContent = "—";
    rmsError.textContent = "—";
    return;
  }

  equationText.textContent = fitted.equation;
  modelText.textContent = fitted.type;
  scoreText.textContent = Number.isFinite(fitted.error) ? fitted.error.toFixed(4) : "—";
  rmsError.textContent = Number.isFinite(fitted.error) ? fitted.error.toFixed(4) : "—";
}

function fitCurrentDrawing() {
  const points = allPoints();
  fitted = Regression.fitBest(points);
  render();
}

function addPointFromEvent(e) {
  const rect = canvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * canvas.width / (window.devicePixelRatio || 1);
  const y = ((e.clientY - rect.top) / rect.height) * canvas.height / (window.devicePixelRatio || 1);
  const { width, height } = getCanvasSize();
  const px = x;
  const py = y;

  const gx = toGraphX(px);
  const gy = toGraphY(py);

  if (!currentStroke.length) {
    currentStroke.push({ x: gx, y: gy });
    return;
  }

  const last = currentStroke[currentStroke.length - 1];
  const dx = gx - last.x;
  const dy = gy - last.y;
  if (Math.hypot(dx, dy) < 0.03) return;

  currentStroke.push({ x: gx, y: gy });
}

canvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  drawing = true;
  canvas.setPointerCapture(e.pointerId);
  currentStroke = [];
  fitted = null;
  addPointFromEvent(e);
  render();
});

canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  addPointFromEvent(e);
  if (liveFitToggle.checked) {
    fitCurrentDrawing();
  } else {
    render();
  }
});

canvas.addEventListener("pointerup", () => {
  if (!drawing) return;
  drawing = false;
  if (currentStroke.length > 1) {
    strokes.push(currentStroke.slice());
  }
  currentStroke = [];
  if (liveFitToggle.checked) {
    fitCurrentDrawing();
  } else {
    render();
  }
});

canvas.addEventListener("pointercancel", () => {
  drawing = false;
  currentStroke = [];
  render();
});

fitBtn.addEventListener("click", fitCurrentDrawing);

clearBtn.addEventListener("click", () => {
  strokes = [];
  currentStroke = [];
  fitted = null;
  graph.xMin = -10;
  graph.xMax = 10;
  graph.yMin = -10;
  graph.yMax = 10;
  render();
});

undoBtn.addEventListener("click", () => {
  if (strokes.length) {
    strokes.pop();
    fitted = null;
    render();
  }
});

sampleBtn.addEventListener("click", () => {
  strokes = [];
  fitted = null;

  const sample = [];
  for (let x = -9; x <= 9; x += 0.15) {
    sample.push({ x, y: 0.08 * x * x - 1.6 * x + 1.5 });
  }
  strokes.push(sample);
  render();
  fitCurrentDrawing();
});

window.addEventListener("resize", () => {
  resizeCanvasForDPR();
  render();
});

resizeCanvasForDPR();
render();
