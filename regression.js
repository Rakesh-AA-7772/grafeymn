// Regression helpers for Graph2Equation
// Fits multiple model types and returns the best one by RMS error.

const Regression = (() => {
  const EPS = 1e-9;

  function mean(values) {
    if (!values.length) return 0;
    return values.reduce((a, b) => a + b, 0) / values.length;
  }

  function rmsError(points, predict) {
    if (!points.length) return Infinity;
    let sum = 0;
    for (const p of points) {
      const y = predict(p.x);
      const e = p.y - y;
      sum += e * e;
    }
    return Math.sqrt(sum / points.length);
  }

  function formatNumber(n, digits = 4) {
    if (!Number.isFinite(n)) return "NaN";
    const abs = Math.abs(n);
    if (abs !== 0 && (abs >= 1e5 || abs < 1e-4)) {
      return n.toExponential(3);
    }
    return Number(n.toFixed(digits)).toString();
  }

  function makeLinearEquation(m, b) {
    const sign = b >= 0 ? "+" : "-";
    return `y = ${formatNumber(m)}x ${sign} ${formatNumber(Math.abs(b))}`;
  }

  function makeQuadraticEquation(a, b, c) {
    const signB = b >= 0 ? "+" : "-";
    const signC = c >= 0 ? "+" : "-";
    return `y = ${formatNumber(a)}x² ${signB} ${formatNumber(Math.abs(b))}x ${signC} ${formatNumber(Math.abs(c))}`;
  }

  function makeCubicEquation(a, b, c, d) {
    const signB = b >= 0 ? "+" : "-";
    const signC = c >= 0 ? "+" : "-";
    const signD = d >= 0 ? "+" : "-";
    return `y = ${formatNumber(a)}x³ ${signB} ${formatNumber(Math.abs(b))}x² ${signC} ${formatNumber(Math.abs(c))}x ${signD} ${formatNumber(Math.abs(d))}`;
  }

  function makeExponentialEquation(a, b) {
    return `y = ${formatNumber(a)}·e^{${formatNumber(b)}x}`;
  }

  function makeLogEquation(a, b, c) {
    return `y = ${formatNumber(a)}·ln(x ${b >= 0 ? "+" : "-"} ${formatNumber(Math.abs(b))}) ${c >= 0 ? "+" : "-"} ${formatNumber(Math.abs(c))}`;
  }

  function makeSineEquation(A, B, C, D) {
    return `y = ${formatNumber(A)}·sin(${formatNumber(B)}x ${C >= 0 ? "+" : "-"} ${formatNumber(Math.abs(C))}) ${D >= 0 ? "+" : "-"} ${formatNumber(Math.abs(D))}`;
  }

  function gaussianSolve(matrix, vector) {
    const n = matrix.length;
    const A = matrix.map((row, i) => row.slice().concat(vector[i]));

    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let row = col + 1; row < n; row++) {
        if (Math.abs(A[row][col]) > Math.abs(A[pivot][col])) pivot = row;
      }

      if (Math.abs(A[pivot][col]) < EPS) {
        return null;
      }

      [A[col], A[pivot]] = [A[pivot], A[col]];

      const div = A[col][col];
      for (let j = col; j <= n; j++) A[col][j] /= div;

      for (let row = 0; row < n; row++) {
        if (row === col) continue;
        const factor = A[row][col];
        for (let j = col; j <= n; j++) {
          A[row][j] -= factor * A[col][j];
        }
      }
    }

    return A.map(row => row[n]);
  }

  function fitPolynomial(points, degree) {
    const n = degree + 1;
    const matrix = Array.from({ length: n }, () => Array(n).fill(0));
    const vector = Array(n).fill(0);

    for (const p of points) {
      const powers = Array(n * 2).fill(0);
      powers[0] = 1;
      for (let i = 1; i < powers.length; i++) powers[i] = powers[i - 1] * p.x;

      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          matrix[r][c] += powers[r + c];
        }
        vector[r] += p.y * powers[r];
      }
    }

    const coeffs = gaussianSolve(matrix, vector);
    if (!coeffs) return null;

    const predict = (x) => coeffs.reduce((acc, c, i) => acc + c * Math.pow(x, i), 0);
    const error = rmsError(points, predict);
    return { type: degree === 1 ? "linear" : degree === 2 ? "quadratic" : "cubic", coeffs, predict, error };
  }

  function fitLinear(points) {
    return fitPolynomial(points, 1);
  }

  function fitQuadratic(points) {
    return fitPolynomial(points, 2);
  }

  function fitCubic(points) {
    return fitPolynomial(points, 3);
  }

  function fitExponential(points) {
    const filtered = points.filter(p => p.y > 0);
    if (filtered.length < 3) return null;

    const xs = filtered.map(p => p.x);
    const ly = filtered.map(p => Math.log(p.y));

    const mx = mean(xs);
    const my = mean(ly);

    let num = 0;
    let den = 0;
    for (let i = 0; i < filtered.length; i++) {
      const dx = xs[i] - mx;
      num += dx * (ly[i] - my);
      den += dx * dx;
    }

    if (Math.abs(den) < EPS) return null;

    const b = num / den;
    const lnA = my - b * mx;
    const a = Math.exp(lnA);
    const predict = (x) => a * Math.exp(b * x);
    const error = rmsError(filtered, predict);
    return { type: "exponential", coeffs: [a, b], predict, error };
  }

  function fitLogarithmic(points) {
    const candidates = [];
    const xs = points.map(p => p.x);
    const minX = Math.min(...xs);
    for (let shift = Math.floor(-minX + 1); shift <= Math.floor(-minX + 25); shift++) {
      const filtered = points.filter(p => p.x + shift > 0);
      if (filtered.length < 3) continue;

      const lx = filtered.map(p => Math.log(p.x + shift));
      const ys = filtered.map(p => p.y);

      const mx = mean(lx);
      const my = mean(ys);

      let num = 0;
      let den = 0;
      for (let i = 0; i < filtered.length; i++) {
        const dx = lx[i] - mx;
        num += dx * (ys[i] - my);
        den += dx * dx;
      }

      if (Math.abs(den) < EPS) continue;

      const a = num / den;
      const c = my - a * mx;
      const predict = (x) => {
        const v = x + shift;
        if (v <= 0) return NaN;
        return a * Math.log(v) + c;
      };

      const error = rmsError(filtered, predict);
      candidates.push({ type: "logarithmic", coeffs: [a, shift, c], predict, error });
    }

    if (!candidates.length) return null;
    candidates.sort((p, q) => p.error - q.error);
    return candidates[0];
  }

  function estimateSine(points) {
    if (points.length < 8) return null;

    const xs = points.map(p => p.x);
    const ys = points.map(p => p.y);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const D = mean(ys);
    const A0 = Math.max((maxY - minY) / 2, 1);

    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const span = Math.max(xMax - xMin, 1);

    let best = null;

    for (let B = 0.05; B <= 4; B += 0.05) {
      for (let C = -Math.PI; C <= Math.PI; C += 0.2) {
        let sSin = 0, sCos = 0, sSinSin = 0, sCosCos = 0, sSinCos = 0, sYSin = 0, sYCos = 0;
        for (const p of points) {
          const t = B * p.x + C;
          const st = Math.sin(t);
          const ct = Math.cos(t);
          const y = p.y - D;
          sSin += st;
          sCos += ct;
          sSinSin += st * st;
          sCosCos += ct * ct;
          sSinCos += st * ct;
          sYSin += y * st;
          sYCos += y * ct;
        }

        const det = sSinSin * sCosCos - sSinCos * sSinCos;
        if (Math.abs(det) < EPS) continue;

        const alpha = (sYSin * sCosCos - sYCos * sSinCos) / det;
        const beta = (sSinSin * sYCos - sSinCos * sYSin) / det;
        const A = Math.sqrt(alpha * alpha + beta * beta);
        if (!Number.isFinite(A)) continue;

        const phi = Math.atan2(beta, alpha);
        const predict = (x) => A * Math.sin(B * x + C + phi) + D;
        const error = rmsError(points, predict);

        if (!best || error < best.error) {
          best = { type: "sine", coeffs: [A, B, C + phi, D], predict, error };
        }
      }
    }

    if (!best) return null;
    return best;
  }

  function fitBest(points) {
    if (!points || points.length < 2) {
      return {
        type: "none",
        equation: "Draw more points to fit a curve.",
        error: Infinity,
        predict: null,
        coeffs: []
      };
    }

    const models = [
      fitLinear(points),
      fitQuadratic(points),
      fitCubic(points),
      fitExponential(points),
      fitLogarithmic(points),
      estimateSine(points)
    ].filter(Boolean);

    if (!models.length) {
      return {
        type: "none",
        equation: "No stable equation found.",
        error: Infinity,
        predict: null,
        coeffs: []
      };
    }

    models.sort((a, b) => a.error - b.error);
    const best = models[0];

    let equation = "y = ?";
    switch (best.type) {
      case "linear":
        equation = makeLinearEquation(best.coeffs[1], best.coeffs[0]);
        break;
      case "quadratic":
        equation = makeQuadraticEquation(best.coeffs[2], best.coeffs[1], best.coeffs[0]);
        break;
      case "cubic":
        equation = makeCubicEquation(best.coeffs[3], best.coeffs[2], best.coeffs[1], best.coeffs[0]);
        break;
      case "exponential":
        equation = makeExponentialEquation(best.coeffs[0], best.coeffs[1]);
        break;
      case "logarithmic":
        equation = makeLogEquation(best.coeffs[0], best.coeffs[1], best.coeffs[2]);
        break;
      case "sine":
        equation = makeSineEquation(best.coeffs[0], best.coeffs[1], best.coeffs[2], best.coeffs[3]);
        break;
    }

    return {
      type: best.type,
      equation,
      error: best.error,
      predict: best.predict,
      coeffs: best.coeffs
    };
  }

  return {
    fitBest,
    rmsError,
    formatNumber
  };
})();
