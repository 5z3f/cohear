// the cohear server page; everything goes through the API in tools/server/README.md
const $ = (id) => document.getElementById(id);
const rate = 16000;

const state = {
  mode: 'live',
  // what the model controls are set to, and the loaded model they were last synced with
  choice: { device: 'cpu', precision: 'bf16' },
  synced: null,
  languages: [],
  busy: false,
  run: 0,
  stop: null,
};

const sleep = (t) => new Promise((resolve) => setTimeout(resolve, t));
const ms = (seconds) => (seconds < 1 ? Math.round(seconds * 1000) + ' ms' : seconds.toFixed(2) + ' s');
const size = (bytes) => (bytes >= 1073741824 ? (bytes / 1073741824).toFixed(1) + ' GB' : Math.round(bytes / 1048576) + ' MB');
const deviceName = (device) => (device === 'cuda' ? 'GPU' : 'CPU');

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const type = response.headers.get('content-type') || '';
  const body = response.status === 204 ? null : type.includes('json') ? await response.json() : await response.text();
  if (!response.ok) throw new Error(body && body.error ? body.error.message : response.status + ' ' + response.statusText);
  return body;
}

// a copy of one of the page's icons (the templates at the end of index.html)
function icon(name, className) {
  const svg = document.getElementById('icon-' + name).content.firstElementChild.cloneNode(true);
  if (className) svg.classList.add(className);
  return svg;
}

function setButton(button, iconName, text, spinning = false) {
  button.replaceChildren(icon(iconName, spinning ? 'spin' : ''), Object.assign(document.createElement('span'), { textContent: text }));
}

// -- theme: dark unless light was picked --

function applyTheme(theme) {
  document.documentElement.classList.toggle('dark', theme === 'dark');
  const button = $('theme');
  button.replaceChildren(icon(theme === 'dark' ? 'moon' : 'sun'));
  button.setAttribute('aria-label', theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme');
}
applyTheme(localStorage.getItem('cohear-theme') || 'dark');
$('theme').onclick = () => {
  const next = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
  localStorage.setItem('cohear-theme', next);
  applyTheme(next);
};

// -- header, metrics and model panel, refreshed every second --

function stateFact(level, text) {
  const span = document.createElement('span');
  const dot = document.createElement('span');
  dot.className = 'dot ' + level;
  span.append(dot, text);
  return span;
}

function showHealth(h) {
  const loading = h.status === 'loading';
  $('load').disabled = loading;
  if (loading) setButton($('load'), 'loader-circle', 'Loading ' + h.loading.name.replace('cohere-transcribe-', ''), true);
  else setButton($('load'), 'box', 'Load model');
  $('load-error').hidden = !h.load_error;
  $('load-error').textContent = h.load_error ? 'The last load failed: ' + h.load_error : '';

  // the model, with a dot for its state: green in use, amber loading, red none
  const shown = loading ? h.loading : h.model;
  const facts = [shown ? stateFact(loading ? 'warn' : 'ok', shown.name) : stateFact('bad', 'No model')];
  if (shown) {
    const span = document.createElement('span');
    span.append(icon(shown.device === 'cuda' ? 'gpu' : 'cpu'), deviceName(shown.device) + ', ' + shown.precision);
    facts.push(span);
  }
  $('facts').replaceChildren(...facts);

  if (!h.model) {
    $('details').replaceChildren();
    return;
  }
  const rows = [
    ['Runs on', h.model.backend.replace(/^cuda, /, '').replace(/^cpu, /, 'CPU, ')],
    ['Encoder', h.model.encoder_layers + ' layers, ' + h.model.encoder_hidden + ' wide'],
    ['Decoder', h.model.decoder_layers + ' layers'],
    ['Loaded in', h.model.load_seconds.toFixed(1) + ' s'],
  ];
  $('details').replaceChildren(...rows.flatMap(([k, v]) => [
    Object.assign(document.createElement('dt'), { textContent: k }),
    Object.assign(document.createElement('dd'), { textContent: v }),
  ]));

  // the controls follow a newly loaded model, and otherwise stay where they were set
  const key = h.model.name + '/' + h.model.device + '/' + h.model.precision;
  if (state.synced !== key && $('model').options.length) {
    state.synced = key;
    $('model').value = h.model.name;
    choose('device', h.model.device);
    choose('precision', h.model.precision);
  }
  if (state.languages.join() !== h.model.languages.join()) {
    state.languages = h.model.languages;
    for (const select of document.querySelectorAll('.languages')) {
      const keep = select.value;
      select.replaceChildren(new Option('Detect language', ''));
      for (const code of state.languages) select.add(new Option(code, code));
      select.value = state.languages.includes(keep) ? keep : '';
    }
    guessLanguage();
  }
}

function showMetrics(m) {
  const files = m.files;
  const live = m.live;
  $('speed').textContent = files.count ? files.speed.toFixed(0) + 'x' : '-';
  $('speed-sub').textContent = files.count
    ? 'real time, ' + files.count + (files.count === 1 ? ' file, ' : ' files, ') + files.audio_seconds.toFixed(0) + ' s of audio'
    : 'real time, once a file is transcribed';
  $('latency').textContent = live.passes ? ms(live.pass_p50_seconds) : '-';
  $('latency-sub').textContent = live.passes
    ? 'per live pass, p95 ' + ms(live.pass_p95_seconds) + (live.streams ? ', ' + live.max_lag_seconds.toFixed(1) + ' s behind' : '')
    : 'per live pass, once a stream runs';
  const gpu = m.memory.gpu_bytes;
  $('memory').textContent = size(gpu || m.memory.process_bytes);
  $('memory-sub').textContent = gpu ? 'on the GPU, ' + size(m.memory.process_bytes) + ' in RAM' : 'in RAM';
}

async function poll() {
  while (true) {
    try {
      showHealth(await api('/v1/health'));
      showMetrics(await api('/v1/metrics'));
    } catch (e) {
      $('facts').replaceChildren(stateFact('bad', 'Offline'));
    }
    await sleep(1000);
  }
}

function choose(name, value) {
  state.choice[name] = value;
  for (const b of document.querySelectorAll('[data-' + name + ']')) b.setAttribute('aria-checked', b.dataset[name] === value);
}
for (const b of document.querySelectorAll('[data-device]')) b.onclick = () => choose('device', b.dataset.device);
for (const b of document.querySelectorAll('[data-precision]')) b.onclick = () => choose('precision', b.dataset.precision);

$('load').onclick = async () => {
  try {
    showHealth(await api('/v1/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: $('model').value, ...state.choice }),
    }));
  } catch (e) {
    $('load-error').hidden = false;
    $('load-error').textContent = e.message;
  }
};

async function loadModels() {
  const list = await api('/v1/models');
  $('model').replaceChildren(...list.models.map((m) =>
    new Option(m.name.replace('cohere-transcribe-', '') + ' (' + size(m.bytes) + ')', m.name)));
  state.synced = null;
  showHealth(list);
}

// -- the transcript --

const joiner = () => {
  const code = state.mode === 'live' ? $('live-language').value : $('file-language').value;
  return code === 'zh' || code === 'ja' ? '' : ' ';
};

function showText(settled, tentative) {
  $('settled').textContent = settled;
  $('tentative').textContent = settled && tentative ? joiner() + tentative : tentative;
  const empty = !settled && !tentative;
  $('text').hidden = empty;
  $('placeholder').hidden = !empty;
}

function showFootnote(pairs) {
  $('footnote').replaceChildren(...pairs.map(([label, value]) => {
    const span = document.createElement('span');
    span.append(label + ' ', Object.assign(document.createElement('b'), { textContent: value }));
    return span;
  }));
}

function showError(message) {
  $('error').hidden = !message;
  $('error').textContent = message || '';
}

const setProgress = (fraction) => { $('progress').style.width = Math.max(0, Math.min(1, fraction)) * 100 + '%'; };

function reset() {
  showText('', '');
  showFootnote([]);
  showError('');
  setProgress(0);
}

const placeholders = {
  live: 'Pick a clip or the microphone and press Start. Grey words may still change.',
  file: 'Choose a recording and press Transcribe.',
};

for (const tab of document.querySelectorAll('[data-mode]')) {
  tab.onclick = () => {
    if (state.busy) return;
    state.mode = tab.dataset.mode;
    for (const t of document.querySelectorAll('[data-mode]')) t.setAttribute('aria-selected', t === tab);
    $('live-controls').hidden = state.mode !== 'live';
    $('file-controls').hidden = state.mode !== 'file';
    $('placeholder').textContent = placeholders[state.mode];
    reset();
  };
}

// -- live: a sample clip played aloud, or the microphone --

// the bundled clips start with their locale: en_us-..., cmn_hans_cn-...
function guessLanguage() {
  const name = $('source').value;
  if (!name || name === 'mic') return;
  const prefix = name.split('_')[0];
  const code = prefix === 'cmn' ? 'zh' : prefix;
  if (state.languages.includes(code)) $('live-language').value = code;
}
$('source').onchange = guessLanguage;

async function loadSamples() {
  const list = await api('/v1/samples');
  $('source').replaceChildren(new Option('Microphone', 'mic'));
  for (const s of list.samples) $('source').add(new Option(s.name.replace(/\.wav$/i, ''), s.name));
  if (list.samples.length) $('source').value = list.samples[0].name;
  guessLanguage();
}

function showStream(s) {
  showText([s.final, s.stable].filter((t) => t).join(joiner()), s.tentative);
  showFootnote([
    ['Heard', s.received_seconds.toFixed(1) + ' s'],
    ['Behind by', s.lag_seconds.toFixed(1) + ' s'],
    ['Last pass', s.passes ? ms(s.last_pass_seconds) : '-'],
  ]);
  if (s.error) showError(s.error);
}

const openStream = (sampleRate) => api('/v1/streams', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ language: $('live-language').value, sample_rate: sampleRate }),
});

const push = (id, samples, end) => api('/v1/streams/' + id + '/audio' + (end ? '?end=1' : ''), {
  method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: samples,
});

// after the last audio: the final words come with the last pass
async function finish(id, mine) {
  while (state.run === mine) {
    const s = await api('/v1/streams/' + id);
    showStream(s);
    if (s.done || s.closed) return;
    await sleep(100);
  }
}

function toMono(buffer) {
  const mono = new Float32Array(buffer.length);
  for (let c = 0; c < buffer.numberOfChannels; ++c) {
    const channel = buffer.getChannelData(c);
    for (let i = 0; i < mono.length; ++i) mono[i] += channel[i] / buffer.numberOfChannels;
  }
  return mono;
}

async function playClip(mine) {
  const context = new AudioContext({ sampleRate: rate });
  state.stop = () => { ++state.run; context.close(); };
  const file = await fetch('/v1/samples/' + encodeURIComponent($('source').value));
  const buffer = await context.decodeAudioData(await file.arrayBuffer());
  const mono = toMono(buffer);
  const stream = await openStream(rate);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  const start = context.currentTime;
  source.start();
  // what has played so far, one request at a time
  let sent = 0;
  while (state.run === mine && sent < mono.length) {
    await sleep(100);
    const until = Math.min(mono.length, Math.floor((context.currentTime - start) * rate));
    const s = await push(stream.id, mono.slice(sent, until), until >= mono.length);
    sent = until;
    setProgress(sent / mono.length);
    if (state.run === mine) showStream(s);
  }
  if (state.run === mine) await finish(stream.id, mine);
  else await push(stream.id, new Float32Array(0), true).catch(() => {});
}

// the microphone at the device's own rate (Firefox will not resample it); the server resamples
const tapSource = `class Tap extends AudioWorkletProcessor {
  process(inputs) { if (inputs[0][0]) this.port.postMessage(inputs[0][0].slice(0)); return true; }
}
registerProcessor('tap', Tap);`;

async function recordMic(mine) {
  const media = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false },
  });
  const context = new AudioContext();
  await context.audioWorklet.addModule(URL.createObjectURL(new Blob([tapSource], { type: 'text/javascript' })));
  const tap = new AudioWorkletNode(context, 'tap');
  let pending = [];
  tap.port.onmessage = (e) => pending.push(e.data);
  context.createMediaStreamSource(media).connect(tap);
  let stopped = false;
  state.stop = () => { stopped = true; };
  const stream = await openStream(context.sampleRate);
  setProgress(1);
  while (state.run === mine && !stopped) {
    await sleep(100);
    const chunks = pending;
    pending = [];
    const joined = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
    let at = 0;
    for (const c of chunks) { joined.set(c, at); at += c.length; }
    showStream(await push(stream.id, joined, false));
  }
  media.getTracks().forEach((t) => t.stop());
  context.close();
  await push(stream.id, new Float32Array(0), true);
  await finish(stream.id, mine);
}

function liveIdle() {
  state.stop = null;
  state.busy = false;
  setButton($('live'), 'play', 'Start');
}

$('live-controls').onsubmit = async (event) => {
  event.preventDefault();
  if (state.stop) {
    const stop = state.stop;
    liveIdle();
    stop();
    return;
  }
  const mine = ++state.run;
  state.busy = true;
  setButton($('live'), 'square', 'Stop');
  reset();
  try {
    if ($('source').value === 'mic') await recordMic(mine);
    else await playClip(mine);
  } catch (e) {
    showError(e.message);
  }
  if (state.run === mine) liveIdle();
};

// -- file --

function pickFile(file) {
  $('file-name').textContent = file ? file.name : 'Choose or drop an audio file';
}
$('file').onchange = () => pickFile($('file').files[0]);
const drop = $('drop');
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  if (e.dataTransfer.files.length) {
    $('file').files = e.dataTransfer.files;
    pickFile(e.dataTransfer.files[0]);
  }
};

$('file-controls').onsubmit = async (event) => {
  event.preventDefault();
  const file = $('file').files[0];
  if (!file) {
    showError('Choose a recording first.');
    return;
  }
  state.busy = true;
  $('transcribe').disabled = true;
  setButton($('transcribe'), 'loader-circle', 'Transcribing', true);
  reset();
  try {
    const query = '?language=' + $('file-language').value + '&mode=' + $('mode').value;
    let request;
    if (/\.wav$/i.test(file.name)) {
      request = { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: file };
    } else {
      // anything else the browser can decode, sent as 16 kHz float samples
      const context = new AudioContext({ sampleRate: rate });
      const mono = toMono(await context.decodeAudioData(await file.arrayBuffer()));
      context.close();
      request = { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: mono };
    }
    const started = performance.now();
    const t = await api('/v1/transcriptions' + query, request);
    const total = (performance.now() - started) / 1000;
    setProgress(1);
    showText(t.text, '');
    showFootnote([
      ['Audio', t.duration.toFixed(1) + ' s'],
      ['Transcribed in', ms(t.timing.processing_seconds)],
      ['Round trip', ms(total)],
      ['Speed', t.timing.speed.toFixed(0) + 'x'],
    ]);
  } catch (e) {
    showError(e.message);
  }
  state.busy = false;
  $('transcribe').disabled = false;
  setButton($('transcribe'), 'play', 'Transcribe');
};

reset();
loadModels().catch(() => {});
loadSamples().catch(() => {});
poll();
