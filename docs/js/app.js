import { createMcdermottSimoncelliFilterBank } from './mcdermott_simoncelli_filterbank.js';
import { synthesizeTexture } from './mcdermott_simoncelli_texture_synthesis.js';

const EXAMPLE_SOUNDS = [
  {
    id: 'rain',
    name: 'Rain (Wikimedia Commons)',
    file: './assets/audio/rain.ogg',
    database: 'Wikimedia Commons',
    databaseUrl: 'https://commons.wikimedia.org',
    recordingPage: 'https://commons.wikimedia.org/wiki/File:Rain.ogg',
    creator: 'ジダネ',
    license: 'Public domain (PD-self)',
    licenseUrl: 'https://commons.wikimedia.org/wiki/Help:Public_domain'
  },
  {
    id: 'bird',
    name: 'Bird singing (Wikimedia Commons)',
    file: './assets/audio/bird_singing.ogg',
    database: 'Wikimedia Commons',
    databaseUrl: 'https://commons.wikimedia.org',
    recordingPage: 'https://commons.wikimedia.org/wiki/File:Bird_singing.ogg',
    creator: 'jc',
    license: 'Public domain (PD-author)',
    licenseUrl: 'https://commons.wikimedia.org/wiki/Help:Public_domain'
  },
  {
    id: 'wind-gust',
    name: 'Wind Gust (Openverse / Freesound)',
    file: './assets/audio/wind_gust.mp3',
    database: 'Openverse (provider: Freesound)',
    databaseUrl: 'https://api.openverse.org/v1/audio/',
    recordingPage: 'https://freesound.org/people/crashoverride6/sounds/146932',
    creator: 'crashoverride6',
    license: 'CC0 1.0',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/'
  },
  {
    id: 'cave-fire',
    name: 'Cave Fire (Openverse / Freesound)',
    file: './assets/audio/cave_fire.mp3',
    database: 'Openverse (provider: Freesound)',
    databaseUrl: 'https://api.openverse.org/v1/audio/',
    recordingPage: 'https://freesound.org/people/barrygusey/sounds/134907',
    creator: 'barrygusey',
    license: 'CC0 1.0',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/'
  }
];

const ui = {
  soundSelect: document.getElementById('sound-select'),
  soundMeta: document.getElementById('sound-meta'),
  fftSize: document.getElementById('fft-size'),
  numBands: document.getElementById('num-bands'),
  iterations: document.getElementById('iterations'),
  loadBtn: document.getElementById('load-btn'),
  playSourceBtn: document.getElementById('play-source-btn'),
  synthesizeBtn: document.getElementById('synthesize-btn'),
  playTextureBtn: document.getElementById('play-texture-btn'),
  downloadBtn: document.getElementById('download-btn'),
  status: document.getElementById('status'),
  sourceCanvas: document.getElementById('source-canvas'),
  textureCanvas: document.getElementById('texture-canvas'),
  attributionList: document.getElementById('attribution-list')
};

let audioContext = null;
let currentNode = null;

const state = {
  loadedSound: null,
  sourceBuffer: null,
  sourceSegment: null,
  textureSignal: null,
  textureSampleRate: null
};

function getAudioContext() {
  if (!audioContext) {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) {
      throw new Error('Web Audio API is not supported in this browser.');
    }
    audioContext = new Ctor();
  }
  return audioContext;
}

function setStatus(message) {
  ui.status.textContent = message;
}

function clampInt(value, min, max) {
  return Math.max(min, Math.min(max, Math.round(value)));
}

function selectedDescriptor() {
  const id = ui.soundSelect.value;
  return EXAMPLE_SOUNDS.find((s) => s.id === id) || EXAMPLE_SOUNDS[0];
}

function renderSelectedMeta() {
  const sound = selectedDescriptor();
  ui.soundMeta.innerHTML =
    `Database: <a href="${sound.databaseUrl}" target="_blank" rel="noreferrer">${sound.database}</a><br>` +
    `Creator: ${sound.creator}<br>` +
    `License: <a href="${sound.licenseUrl}" target="_blank" rel="noreferrer">${sound.license}</a><br>` +
    `Source file: <a href="${sound.recordingPage}" target="_blank" rel="noreferrer">view record</a>`;
}

function drawWaveform(canvas, signal, color) {
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = '#eef3f1';
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = '#c4d1d2';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!signal || signal.length === 0) {
    return;
  }

  const step = signal.length / w;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    const idx = Math.min(signal.length - 1, Math.floor(x * step));
    const y = (1 - (signal[idx] * 0.5 + 0.5)) * h;
    if (x === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
}

function extractMonoSegment(buffer, fftSize) {
  const channels = buffer.numberOfChannels;
  const length = buffer.length;

  if (length === 0) {
    throw new Error('Audio file is empty.');
  }

  const channelData = [];
  for (let c = 0; c < channels; c++) {
    channelData.push(buffer.getChannelData(c));
  }

  const out = new Float64Array(fftSize);
  const start = length > fftSize ? Math.floor((length - fftSize) / 2) : 0;

  for (let i = 0; i < fftSize; i++) {
    const srcIdx = length > fftSize ? start + i : (i % length);
    let v = 0;
    for (let c = 0; c < channels; c++) {
      v += channelData[c][srcIdx];
    }
    out[i] = v / channels;
  }

  let mean = 0;
  for (let i = 0; i < out.length; i++) {
    mean += out[i];
  }
  mean /= out.length;

  let peak = 0;
  for (let i = 0; i < out.length; i++) {
    out[i] -= mean;
    peak = Math.max(peak, Math.abs(out[i]));
  }

  const scale = peak > 0 ? 0.95 / peak : 1;
  for (let i = 0; i < out.length; i++) {
    out[i] *= scale;
  }

  return out;
}

function normalizedFloat32(signal) {
  let peak = 0;
  for (let i = 0; i < signal.length; i++) {
    peak = Math.max(peak, Math.abs(signal[i]));
  }
  const scale = peak > 0 ? 0.95 / peak : 1;
  const out = new Float32Array(signal.length);
  for (let i = 0; i < signal.length; i++) {
    out[i] = signal[i] * scale;
  }
  return out;
}

function makeAudioBuffer(signal, sampleRate) {
  const ctx = getAudioContext();
  const normalized = normalizedFloat32(signal);
  const buffer = ctx.createBuffer(1, normalized.length, sampleRate);
  buffer.getChannelData(0).set(normalized);
  return buffer;
}

function playAudioBuffer(buffer) {
  const ctx = getAudioContext();
  if (currentNode) {
    try {
      currentNode.stop();
    } catch (_) {
      // no-op
    }
    currentNode.disconnect();
    currentNode = null;
  }

  const node = ctx.createBufferSource();
  node.buffer = buffer;
  node.connect(ctx.destination);
  node.start();
  currentNode = node;
}

async function loadSelectedSound() {
  const sound = selectedDescriptor();
  const fftSize = clampInt(Number(ui.fftSize.value), 1024, 65536);

  setStatus('Loading and decoding source audio...');

  const ctx = getAudioContext();
  await ctx.resume();

  const response = await fetch(sound.file);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${sound.file}: ${response.status}`);
  }

  const encoded = await response.arrayBuffer();
  const decoded = await ctx.decodeAudioData(encoded.slice(0));

  state.loadedSound = sound;
  state.sourceBuffer = decoded;
  state.sourceSegment = extractMonoSegment(decoded, fftSize);
  state.textureSignal = null;
  state.textureSampleRate = null;

  drawWaveform(ui.sourceCanvas, state.sourceSegment, '#12617f');
  drawWaveform(ui.textureCanvas, null, '#bc3f11');

  ui.playSourceBtn.disabled = false;
  ui.synthesizeBtn.disabled = false;
  ui.playTextureBtn.disabled = true;
  ui.downloadBtn.disabled = true;

  const duration = (state.sourceSegment.length / decoded.sampleRate).toFixed(2);
  setStatus(`Loaded ${sound.name}. Using a ${duration}s segment at ${decoded.sampleRate} Hz.`);
}

async function synthesizeCurrentTexture() {
  if (!state.sourceBuffer || !state.sourceSegment) {
    throw new Error('Load a source sound first.');
  }

  ui.synthesizeBtn.disabled = true;
  ui.playTextureBtn.disabled = true;
  ui.downloadBtn.disabled = true;

  const fftSize = clampInt(Number(ui.fftSize.value), 1024, 65536);
  const numBands = clampInt(Number(ui.numBands.value), 6, 32);
  const iterations = clampInt(Number(ui.iterations.value), 5, 200);

  if (state.sourceSegment.length !== fftSize) {
    state.sourceSegment = extractMonoSegment(state.sourceBuffer, fftSize);
    drawWaveform(ui.sourceCanvas, state.sourceSegment, '#12617f');
  }

  const sr = state.sourceBuffer.sampleRate;
  const highHz = Math.min(sr / 2 - 1, 16000);

  setStatus('Running texture synthesis... this can take a few seconds.');

  await new Promise((resolve) => setTimeout(resolve, 25));

  const bank = createMcdermottSimoncelliFilterBank({
    sampleRate: sr,
    fftSize,
    numBands,
    lowHz: 40,
    highHz
  });

  const result = synthesizeTexture({
    bank,
    targetSignal: state.sourceSegment,
    iterations,
    seed: 42,
    matchTargetHistogram: true,
    progress: ({ iteration, iterations: total }) => {
      if (iteration === 1 || iteration % 10 === 0 || iteration === total) {
        setStatus(`Synthesizing texture: iteration ${iteration}/${total}...`);
      }
    }
  });

  state.textureSignal = result.signal;
  state.textureSampleRate = sr;

  drawWaveform(ui.textureCanvas, state.textureSignal, '#bc3f11');

  ui.playTextureBtn.disabled = false;
  ui.downloadBtn.disabled = false;
  ui.synthesizeBtn.disabled = false;

  setStatus(
    `Done. Final loss ${result.finalLoss.total.toFixed(4)} ` +
    `(subband ${result.finalLoss.subbandLoss.toFixed(4)}, env corr ${result.finalLoss.envCorrLoss.toFixed(4)}).`
  );
}

function encodeWav16(signal, sampleRate) {
  const normalized = normalizedFloat32(signal);
  const bytesPerSample = 2;
  const dataSize = normalized.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  function writeString(offset, text) {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  }

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < normalized.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, normalized[i]));
    const pcm = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    view.setInt16(offset, pcm, true);
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

function downloadTexture() {
  if (!state.textureSignal || !state.textureSampleRate) {
    return;
  }

  const blob = encodeWav16(state.textureSignal, state.textureSampleRate);
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${state.loadedSound.id}_texture.wav`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function renderAttributions() {
  ui.attributionList.innerHTML = '';
  for (const sound of EXAMPLE_SOUNDS) {
    const li = document.createElement('li');
    li.innerHTML =
      `<strong>${sound.name}</strong> by ${sound.creator}. ` +
      `Database: <a href="${sound.databaseUrl}" target="_blank" rel="noreferrer">${sound.database}</a>. ` +
      `Record: <a href="${sound.recordingPage}" target="_blank" rel="noreferrer">source page</a>. ` +
      `License: <a href="${sound.licenseUrl}" target="_blank" rel="noreferrer">${sound.license}</a>.`;
    ui.attributionList.appendChild(li);
  }
}

function init() {
  for (const sound of EXAMPLE_SOUNDS) {
    const option = document.createElement('option');
    option.value = sound.id;
    option.textContent = sound.name;
    ui.soundSelect.appendChild(option);
  }

  renderSelectedMeta();
  renderAttributions();
  drawWaveform(ui.sourceCanvas, null, '#12617f');
  drawWaveform(ui.textureCanvas, null, '#bc3f11');

  ui.soundSelect.addEventListener('change', () => {
    renderSelectedMeta();
    state.loadedSound = null;
    state.sourceBuffer = null;
    state.sourceSegment = null;
    state.textureSignal = null;
    state.textureSampleRate = null;
    ui.playSourceBtn.disabled = true;
    ui.synthesizeBtn.disabled = true;
    ui.playTextureBtn.disabled = true;
    ui.downloadBtn.disabled = true;
    drawWaveform(ui.sourceCanvas, null, '#12617f');
    drawWaveform(ui.textureCanvas, null, '#bc3f11');
    setStatus('Sound changed. Click Load Source to decode the selected file.');
  });

  ui.loadBtn.addEventListener('click', async () => {
    try {
      await loadSelectedSound();
    } catch (err) {
      setStatus(`Load error: ${err.message}`);
      console.error(err);
    }
  });

  ui.playSourceBtn.addEventListener('click', async () => {
    try {
      if (!state.sourceSegment || !state.sourceBuffer) {
        return;
      }
      const fftSize = clampInt(Number(ui.fftSize.value), 1024, 65536);
      if (state.sourceSegment.length !== fftSize) {
        state.sourceSegment = extractMonoSegment(state.sourceBuffer, fftSize);
        drawWaveform(ui.sourceCanvas, state.sourceSegment, '#12617f');
      }
      await getAudioContext().resume();
      playAudioBuffer(makeAudioBuffer(state.sourceSegment, state.sourceBuffer.sampleRate));
    } catch (err) {
      setStatus(`Playback error: ${err.message}`);
      console.error(err);
    }
  });

  ui.synthesizeBtn.addEventListener('click', async () => {
    try {
      await synthesizeCurrentTexture();
    } catch (err) {
      ui.synthesizeBtn.disabled = false;
      setStatus(`Synthesis error: ${err.message}`);
      console.error(err);
    }
  });

  ui.playTextureBtn.addEventListener('click', async () => {
    try {
      if (!state.textureSignal || !state.textureSampleRate) {
        return;
      }
      await getAudioContext().resume();
      playAudioBuffer(makeAudioBuffer(state.textureSignal, state.textureSampleRate));
    } catch (err) {
      setStatus(`Playback error: ${err.message}`);
      console.error(err);
    }
  });

  ui.downloadBtn.addEventListener('click', () => {
    try {
      downloadTexture();
    } catch (err) {
      setStatus(`Download error: ${err.message}`);
      console.error(err);
    }
  });
}

init();
