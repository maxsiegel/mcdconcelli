'use strict';

/**
 * McDermott-Simoncelli-style cosine filter bank on the ERB scale.
 *
 * This module provides:
 * 1) ERB-spaced cosine filter construction in the frequency domain.
 * 2) FFT/IFFT utilities (radix-2, in-place, dependency-free).
 * 3) Analysis helper to filter a real signal into subband waveforms.
 *
 * Notes:
 * - fftSize must be a power of two.
 * - Filters are linear-phase (real, zero-phase magnitude masks).
 * - The bank returns lowpass + N bandpass + highpass filters.
 */

function hzToErb(hz) {
  return 21.4 * Math.log10(4.37e-3 * hz + 1.0);
}

function erbToHz(erb) {
  return (Math.pow(10, erb / 21.4) - 1.0) / 4.37e-3;
}

function isPowerOfTwo(n) {
  return n > 0 && (n & (n - 1)) === 0;
}

function linspace(start, end, count) {
  if (count < 2) {
    return [start];
  }
  const out = new Float64Array(count);
  const step = (end - start) / (count - 1);
  for (let i = 0; i < count; i++) {
    out[i] = start + i * step;
  }
  return out;
}

function fftInPlace(real, imag, inverse = false) {
  const n = real.length;
  if (imag.length !== n) {
    throw new Error('real and imag must have same length');
  }
  if (!isPowerOfTwo(n)) {
    throw new Error('FFT length must be a power of two');
  }

  // Bit-reversal permutation.
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = real[i];
      const ti = imag[i];
      real[i] = real[j];
      imag[i] = imag[j];
      real[j] = tr;
      imag[j] = ti;
    }
  }

  // Cooley-Tukey butterflies.
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI / len) * sign;
    const wlenCos = Math.cos(ang);
    const wlenSin = Math.sin(ang);

    for (let i = 0; i < n; i += len) {
      let wCos = 1;
      let wSin = 0;
      for (let k = 0; k < len / 2; k++) {
        const uR = real[i + k];
        const uI = imag[i + k];

        const vR = real[i + k + len / 2] * wCos - imag[i + k + len / 2] * wSin;
        const vI = real[i + k + len / 2] * wSin + imag[i + k + len / 2] * wCos;

        real[i + k] = uR + vR;
        imag[i + k] = uI + vI;
        real[i + k + len / 2] = uR - vR;
        imag[i + k + len / 2] = uI - vI;

        const nextCos = wCos * wlenCos - wSin * wlenSin;
        const nextSin = wCos * wlenSin + wSin * wlenCos;
        wCos = nextCos;
        wSin = nextSin;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      real[i] /= n;
      imag[i] /= n;
    }
  }
}

function fftReal(signal) {
  const n = signal.length;
  if (!isPowerOfTwo(n)) {
    throw new Error('signal length must be a power of two');
  }
  const real = Float64Array.from(signal);
  const imag = new Float64Array(n);
  fftInPlace(real, imag, false);
  return { real, imag };
}

function ifftToReal(real, imag) {
  const outR = Float64Array.from(real);
  const outI = Float64Array.from(imag);
  fftInPlace(outR, outI, true);
  return outR;
}

function createMcdermottSimoncelliFilterBank({
  sampleRate,
  fftSize,
  numBands,
  lowHz = 20,
  highHz = sampleRate / 2
}) {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new Error('sampleRate must be > 0');
  }
  if (!Number.isInteger(fftSize) || !isPowerOfTwo(fftSize)) {
    throw new Error('fftSize must be an integer power of two');
  }
  if (!Number.isInteger(numBands) || numBands < 1) {
    throw new Error('numBands must be an integer >= 1');
  }

  const nyquist = sampleRate / 2;
  const clampedLowHz = Math.max(1e-6, lowHz);
  const clampedHighHz = Math.min(highHz, nyquist);

  if (!(clampedLowHz < clampedHighHz)) {
    throw new Error('lowHz must be less than highHz');
  }

  const positiveBins = fftSize / 2 + 1;
  const frequenciesHz = new Float64Array(positiveBins);
  const frequenciesErb = new Float64Array(positiveBins);

  for (let k = 0; k < positiveBins; k++) {
    const f = (k * sampleRate) / fftSize;
    frequenciesHz[k] = f;
    frequenciesErb[k] = hzToErb(f);
  }

  // N+2 points define N+1 intervals; with cosine overlap this yields:
  // lowpass + N bandpass + highpass.
  const cutoffErb = linspace(hzToErb(clampedLowHz), hzToErb(clampedHighHz), numBands + 2);

  const bandpassFilters = [];
  for (let b = 0; b < numBands; b++) {
    const left = cutoffErb[b];
    const center = cutoffErb[b + 1];
    const right = cutoffErb[b + 2];
    const halfWidth = (right - left) / 2;

    const filter = new Float64Array(positiveBins);
    for (let k = 0; k < positiveBins; k++) {
      const x = frequenciesErb[k];
      if (x >= left && x <= right) {
        const normalized = (x - center) / halfWidth;
        filter[k] = Math.cos((Math.PI / 2) * normalized);
      }
    }
    bandpassFilters.push(filter);
  }

  const lowpass = new Float64Array(positiveBins);
  const highpass = new Float64Array(positiveBins);
  const firstBand = bandpassFilters[0];
  const lastBand = bandpassFilters[bandpassFilters.length - 1];

  // Complementary lowpass under first crossover.
  const lowCrossover = cutoffErb[1];
  for (let k = 0; k < positiveBins; k++) {
    if (frequenciesErb[k] <= lowCrossover) {
      const p = firstBand[k];
      lowpass[k] = Math.sqrt(Math.max(0, 1 - p * p));
    }
  }

  // Complementary highpass above last crossover.
  const highCrossover = cutoffErb[cutoffErb.length - 2];
  for (let k = 0; k < positiveBins; k++) {
    if (frequenciesErb[k] >= highCrossover) {
      const p = lastBand[k];
      highpass[k] = Math.sqrt(Math.max(0, 1 - p * p));
    }
  }

  const allFilters = [lowpass, ...bandpassFilters, highpass];

  const centerFrequenciesHz = new Float64Array(numBands);
  for (let i = 0; i < numBands; i++) {
    centerFrequenciesHz[i] = erbToHz(cutoffErb[i + 1]);
  }

  return {
    sampleRate,
    fftSize,
    numBands,
    lowHz: clampedLowHz,
    highHz: clampedHighHz,
    frequenciesHz,
    cutoffHz: Float64Array.from(cutoffErb, erbToHz),
    centerFrequenciesHz,
    lowpass,
    bandpassFilters,
    highpass,
    allFilters
  };
}

function applyFilterToSpectrum(Xr, Xi, positiveFilter) {
  const n = Xr.length;
  const positiveBins = positiveFilter.length;
  if (positiveBins !== n / 2 + 1) {
    throw new Error('filter length must equal fftSize/2 + 1');
  }

  const Yr = new Float64Array(n);
  const Yi = new Float64Array(n);

  // Positive frequencies (including DC and Nyquist).
  for (let k = 0; k < positiveBins; k++) {
    const g = positiveFilter[k];
    Yr[k] = Xr[k] * g;
    Yi[k] = Xi[k] * g;
  }

  // Negative frequencies by Hermitian symmetry for real signals.
  for (let k = 1; k < positiveBins - 1; k++) {
    const mirror = n - k;
    Yr[mirror] = Yr[k];
    Yi[mirror] = -Yi[k];
  }

  return { Yr, Yi };
}

function analyzeWithFilterBank(signal, bank) {
  if (signal.length !== bank.fftSize) {
    throw new Error('signal length must match bank.fftSize');
  }

  const { real: Xr, imag: Xi } = fftReal(signal);
  const subbands = [];

  for (let i = 0; i < bank.allFilters.length; i++) {
    const { Yr, Yi } = applyFilterToSpectrum(Xr, Xi, bank.allFilters[i]);
    subbands.push(ifftToReal(Yr, Yi));
  }

  return subbands;
}

module.exports = {
  hzToErb,
  erbToHz,
  createMcdermottSimoncelliFilterBank,
  analyzeWithFilterBank,
  fftReal,
  ifftToReal,
  fftInPlace
};
