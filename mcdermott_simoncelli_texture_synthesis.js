'use strict';

const {
  analyzeWithFilterBank,
  fftReal,
  fftInPlace
} = require('./mcdermott_simoncelli_filterbank');

function meanOf(x) {
  let sum = 0;
  for (let i = 0; i < x.length; i++) {
    sum += x[i];
  }
  return sum / x.length;
}

function stdOf(x, mean = meanOf(x)) {
  let sum = 0;
  for (let i = 0; i < x.length; i++) {
    const d = x[i] - mean;
    sum += d * d;
  }
  return Math.sqrt(sum / x.length);
}

function normalizeMeanStdInPlace(x, targetMean, targetStd, eps = 1e-12) {
  const currentMean = meanOf(x);
  const currentStd = Math.max(stdOf(x, currentMean), eps);
  const scale = targetStd / currentStd;
  for (let i = 0; i < x.length; i++) {
    x[i] = (x[i] - currentMean) * scale + targetMean;
  }
}

function cloneMatrix(m) {
  const out = new Array(m.length);
  for (let i = 0; i < m.length; i++) {
    out[i] = Float64Array.from(m[i]);
  }
  return out;
}

function covarianceFromRows(rows, means = null) {
  const b = rows.length;
  const n = rows[0].length;
  const mu = means || rows.map((r) => meanOf(r));
  const cov = new Array(b);

  for (let i = 0; i < b; i++) {
    cov[i] = new Float64Array(b);
    for (let j = 0; j <= i; j++) {
      let s = 0;
      const ri = rows[i];
      const rj = rows[j];
      const mi = mu[i];
      const mj = mu[j];
      for (let t = 0; t < n; t++) {
        s += (ri[t] - mi) * (rj[t] - mj);
      }
      const v = s / n;
      cov[i][j] = v;
      cov[j] = cov[j] || new Float64Array(b);
      cov[j][i] = v;
    }
  }
  return cov;
}

function covarianceToCorrelation(cov) {
  const n = cov.length;
  const corr = new Array(n);
  const std = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    std[i] = Math.sqrt(Math.max(cov[i][i], 0));
  }

  for (let i = 0; i < n; i++) {
    corr[i] = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      const denom = std[i] * std[j];
      corr[i][j] = denom > 0 ? cov[i][j] / denom : 0;
    }
  }
  return corr;
}

function choleskyWithJitter(matrix, initialJitter = 1e-8, maxRetries = 8) {
  const n = matrix.length;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const jitter = initialJitter * Math.pow(10, attempt);
    const L = new Array(n);
    for (let i = 0; i < n; i++) {
      L[i] = new Float64Array(n);
    }

    let ok = true;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = matrix[i][j];
        if (i === j) {
          sum += jitter;
        }
        for (let k = 0; k < j; k++) {
          sum -= L[i][k] * L[j][k];
        }
        if (i === j) {
          if (sum <= 0 || !Number.isFinite(sum)) {
            ok = false;
            break;
          }
          L[i][j] = Math.sqrt(sum);
        } else {
          L[i][j] = sum / L[j][j];
        }
      }
      if (!ok) {
        break;
      }
    }

    if (ok) {
      return L;
    }
  }

  throw new Error('Failed Cholesky decomposition, covariance may be too ill-conditioned');
}

function invertLowerTriangular(L) {
  const n = L.length;
  const inv = new Array(n);
  for (let i = 0; i < n; i++) {
    inv[i] = new Float64Array(n);
  }

  for (let col = 0; col < n; col++) {
    for (let row = 0; row < n; row++) {
      let sum = row === col ? 1 : 0;
      for (let k = 0; k < row; k++) {
        sum -= L[row][k] * inv[k][col];
      }
      inv[row][col] = sum / L[row][row];
    }
  }

  return inv;
}

function matMul(A, B) {
  const n = A.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const aik = A[i][k];
      if (aik === 0) {
        continue;
      }
      for (let j = 0; j < n; j++) {
        out[i][j] += aik * B[k][j];
      }
    }
  }
  return out;
}

function computeCovarianceTransform(currentCov, targetCov, jitter = 1e-8) {
  const Lcur = choleskyWithJitter(currentCov, jitter);
  const Ltgt = choleskyWithJitter(targetCov, jitter);
  const LcurInv = invertLowerTriangular(Lcur);
  return matMul(Ltgt, LcurInv);
}

function analyticEnvelope(signal) {
  const n = signal.length;
  const { real, imag } = fftReal(signal);

  for (let k = 1; k < n / 2; k++) {
    real[k] *= 2;
    imag[k] *= 2;
  }

  for (let k = n / 2 + 1; k < n; k++) {
    real[k] = 0;
    imag[k] = 0;
  }

  fftInPlace(real, imag, true);

  const env = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    env[i] = Math.hypot(real[i], imag[i]);
  }
  return env;
}

function sumRows(rows) {
  const n = rows[0].length;
  const out = new Float64Array(n);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    for (let t = 0; t < n; t++) {
      out[t] += row[t];
    }
  }
  return out;
}

function sortedCopy(x) {
  const out = Array.from(x);
  out.sort((a, b) => a - b);
  return out;
}

function matchHistogram(signal, targetSorted) {
  const n = signal.length;
  if (targetSorted.length !== n) {
    throw new Error('targetSorted must have the same length as signal');
  }

  const idx = new Array(n);
  for (let i = 0; i < n; i++) {
    idx[i] = i;
  }
  idx.sort((a, b) => signal[a] - signal[b]);

  const out = new Float64Array(n);
  for (let rank = 0; rank < n; rank++) {
    out[idx[rank]] = targetSorted[rank];
  }
  return out;
}

function centerRows(rows, means) {
  const out = new Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const centered = new Float64Array(row.length);
    const mu = means[i];
    for (let t = 0; t < row.length; t++) {
      centered[t] = row[t] - mu;
    }
    out[i] = centered;
  }
  return out;
}

function applyRowTransform(centeredRows, transform, addMeans) {
  const b = centeredRows.length;
  const n = centeredRows[0].length;
  const out = new Array(b);

  for (let i = 0; i < b; i++) {
    out[i] = new Float64Array(n);
    for (let j = 0; j < b; j++) {
      const a = transform[i][j];
      if (a === 0) {
        continue;
      }
      const src = centeredRows[j];
      const dst = out[i];
      for (let t = 0; t < n; t++) {
        dst[t] += a * src[t];
      }
    }

    const m = addMeans[i];
    const dst = out[i];
    for (let t = 0; t < n; t++) {
      dst[t] += m;
    }
  }

  return out;
}

function rmseRelative(a, b, eps = 1e-12) {
  if (a.length !== b.length) {
    throw new Error('rmseRelative: length mismatch');
  }
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const denom = Math.max(Math.abs(b[i]), eps);
    const d = (a[i] - b[i]) / denom;
    s += d * d;
  }
  return Math.sqrt(s / a.length);
}

function matrixAbsRmse(a, b) {
  if (a.length !== b.length) {
    throw new Error('matrixAbsRmse: size mismatch');
  }
  const n = a.length;
  let s = 0;
  let c = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const d = a[i][j] - b[i][j];
      s += d * d;
      c++;
    }
  }
  return Math.sqrt(s / c);
}

function randomMulberry32(seed) {
  let t = seed >>> 0;
  return function rand() {
    t += 0x6D2B79F5;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function randomNormalFactory(seed) {
  const rand = randomMulberry32(seed);
  let spare = null;

  return function randomNormal() {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }

    let u = 0;
    let v = 0;
    while (u === 0) {
      u = rand();
    }
    while (v === 0) {
      v = rand();
    }

    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2 * Math.PI * v);
    const z1 = mag * Math.sin(2 * Math.PI * v);
    spare = z1;
    return z0;
  };
}

function computeTextureStats(signal, bank, options = {}) {
  if (signal.length !== bank.fftSize) {
    throw new Error('signal length must match bank.fftSize');
  }

  const includeSortedSamples = options.includeSortedSamples !== false;
  const subbands = analyzeWithFilterBank(signal, bank);
  const envelopes = subbands.map((band) => analyticEnvelope(band));

  const subbandStd = new Float64Array(subbands.length);
  for (let i = 0; i < subbands.length; i++) {
    subbandStd[i] = stdOf(subbands[i]);
  }

  const envelopeMean = new Float64Array(envelopes.length);
  const envelopeStd = new Float64Array(envelopes.length);
  for (let i = 0; i < envelopes.length; i++) {
    envelopeMean[i] = meanOf(envelopes[i]);
    envelopeStd[i] = stdOf(envelopes[i], envelopeMean[i]);
  }

  const envelopeCovariance = covarianceFromRows(envelopes, envelopeMean);
  const envelopeCorrelation = covarianceToCorrelation(envelopeCovariance);

  const signalMean = meanOf(signal);
  const signalStd = stdOf(signal, signalMean);

  return {
    signalMean,
    signalStd,
    subbandStd,
    envelopeMean,
    envelopeStd,
    envelopeCovariance,
    envelopeCorrelation,
    sortedSamples: includeSortedSamples ? sortedCopy(signal) : null
  };
}

function textureLoss(currentStats, targetStats) {
  const signalStdLoss = Math.abs(currentStats.signalStd - targetStats.signalStd) /
    Math.max(Math.abs(targetStats.signalStd), 1e-12);

  const subbandLoss = rmseRelative(currentStats.subbandStd, targetStats.subbandStd);
  const envMeanLoss = rmseRelative(currentStats.envelopeMean, targetStats.envelopeMean);
  const envStdLoss = rmseRelative(currentStats.envelopeStd, targetStats.envelopeStd);
  const envCorrLoss = matrixAbsRmse(currentStats.envelopeCorrelation, targetStats.envelopeCorrelation);

  return {
    signalStdLoss,
    subbandLoss,
    envMeanLoss,
    envStdLoss,
    envCorrLoss,
    total: 0.15 * signalStdLoss + 0.25 * subbandLoss + 0.20 * envMeanLoss + 0.20 * envStdLoss + 0.20 * envCorrLoss
  };
}

function synthesizeTexture({
  bank,
  targetSignal = null,
  targetStats = null,
  iterations = 80,
  seed = 0,
  subbandStep = 0.5,
  envelopeStep = 0.5,
  envelopeMeanStep = 0.5,
  envelopeFloor = 1e-8,
  covarianceJitter = 1e-8,
  matchTargetHistogram = true,
  progress = null,
  tolerance = 5e-3
}) {
  if (!bank) {
    throw new Error('bank is required');
  }

  const stats = targetStats || (targetSignal ? computeTextureStats(targetSignal, bank) : null);
  if (!stats) {
    throw new Error('Provide either targetSignal or targetStats');
  }

  const n = bank.fftSize;
  const randomNormal = randomNormalFactory(seed);

  let signal = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    signal[i] = randomNormal();
  }
  normalizeMeanStdInPlace(signal, stats.signalMean, stats.signalStd);

  const history = [];

  for (let iter = 0; iter < iterations; iter++) {
    const subbands = analyzeWithFilterBank(signal, bank);

    // Match per-subband standard deviation.
    for (let b = 0; b < subbands.length; b++) {
      const currentStd = Math.max(stdOf(subbands[b]), 1e-12);
      const targetStd = stats.subbandStd[b];
      const scale = Math.pow(targetStd / currentStd, subbandStep);
      const band = subbands[b];
      for (let t = 0; t < n; t++) {
        band[t] *= scale;
      }
    }

    const currentEnvelopes = subbands.map((band) => analyticEnvelope(band));
    const currentMeans = new Float64Array(currentEnvelopes.length);
    for (let b = 0; b < currentEnvelopes.length; b++) {
      currentMeans[b] = meanOf(currentEnvelopes[b]);
    }

    const centered = centerRows(currentEnvelopes, currentMeans);
    let targetEnvelopes = null;
    try {
      const currentCov = covarianceFromRows(currentEnvelopes, currentMeans);
      const transform = computeCovarianceTransform(currentCov, stats.envelopeCovariance, covarianceJitter);
      targetEnvelopes = applyRowTransform(centered, transform, stats.envelopeMean);
    } catch (_) {
      // If covariance matching is numerically unstable, skip this projection for the iteration.
      targetEnvelopes = currentEnvelopes.map((env) => Float64Array.from(env));
    }

    // Keep envelopes non-negative and close to target means.
    for (let b = 0; b < targetEnvelopes.length; b++) {
      const env = targetEnvelopes[b];
      const src = currentEnvelopes[b];
      for (let t = 0; t < env.length; t++) {
        env[t] = src[t] + envelopeStep * (env[t] - src[t]);
        if (!Number.isFinite(env[t]) || env[t] < envelopeFloor) {
          env[t] = envelopeFloor;
        }
      }
      const m = Math.max(meanOf(env), envelopeFloor);
      const scale = Math.pow(stats.envelopeMean[b] / m, envelopeMeanStep);
      for (let t = 0; t < env.length; t++) {
        env[t] *= scale;
      }
    }

    // Remodulate each subband by envelope ratio.
    for (let b = 0; b < subbands.length; b++) {
      const band = subbands[b];
      const srcEnv = currentEnvelopes[b];
      const dstEnv = targetEnvelopes[b];
      for (let t = 0; t < n; t++) {
        band[t] *= dstEnv[t] / (srcEnv[t] + envelopeFloor);
      }
    }

    // Re-apply subband variance targets after envelope remodulation.
    for (let b = 0; b < subbands.length; b++) {
      const currentStd = Math.max(stdOf(subbands[b]), 1e-12);
      const targetStd = stats.subbandStd[b];
      const scale = Math.pow(targetStd / currentStd, subbandStep);
      const band = subbands[b];
      for (let t = 0; t < n; t++) {
        band[t] *= scale;
      }
    }

    signal = sumRows(subbands);
    normalizeMeanStdInPlace(signal, stats.signalMean, stats.signalStd);

    const currentStats = computeTextureStats(signal, bank, { includeSortedSamples: false });
    const loss = textureLoss(currentStats, stats);
    history.push(loss);

    if (typeof progress === 'function') {
      progress({
        iteration: iter + 1,
        iterations,
        loss
      });
    }

    if (loss.total <= tolerance) {
      break;
    }
  }

  if (matchTargetHistogram && stats.sortedSamples) {
    signal = matchHistogram(signal, stats.sortedSamples);
  }

  const finalStats = computeTextureStats(signal, bank, { includeSortedSamples: false });
  const finalLoss = textureLoss(finalStats, stats);

  return {
    signal,
    targetStats: stats,
    finalStats,
    history,
    finalLoss
  };
}

module.exports = {
  computeTextureStats,
  textureLoss,
  synthesizeTexture,
  analyticEnvelope,
  matchHistogram,
  covarianceFromRows,
  computeCovarianceTransform,
  choleskyWithJitter,
  invertLowerTriangular,
  matMul,
  cloneMatrix
};
