# cohear_server

A minimal HTTP API for cohear, with a web page on top. It does the following:

- transcribes uploaded recordings;
- transcribes live audio as it arrives;
- switches between models, devices and precisions while it runs;
- reports how fast it is and how much memory it uses.

```sh
cohear_server --cuda --port 8080
```

Open <http://127.0.0.1:8080> for the page. Everything the page does goes through the API described below.

## Options

| Option | Default | Description |
|---|---|---|
| `--models <dir>` | `models` | Directory that holds the model directories |
| `--model <name>` | `cohere-transcribe-2.0-nano` if present, otherwise the first model found | Model to load at start: a directory name under `--models`, or a path |
| `--cuda` | off | Load the model on the GPU |
| `--int8` | off | Load the model with 8-bit weights |
| `--threads <n>` | one per physical core | CPU threads |
| `--host <address>` | `127.0.0.1` | IPv4 or IPv6 address to listen on; the default accepts only connections from this machine. `127.0.0.1` and `0.0.0.0` also listen on IPv6 (`::1`, `::`), so `localhost` connects at once |
| `--port <n>` | `8080` | Port |
| `--samples <dir>` | `<model>/tests/audio` | WAV files offered by `/v1/samples` and the page |
| `--web <dir>` | `web/` next to the executable | The page's files; the build copies `tools/server/web` there |
| `--max-streams <n>` | `16` | Most streams open at once |

The page is plain HTML, CSS and JavaScript in `tools/server/web/`, with no build step. The server reads the files
from `--web` on every request, so an edit shows up on the next reload. The icons are inline
SVG in `index.html`.

The server has no authentication. Leave `--host` at its default unless the network is trusted.

## How it works

One worker thread owns the model, and every transcription runs on it, one at a time. HTTP connections each get their
own thread, so health checks, metrics and stream uploads are answered at once even while a long recording is being
transcribed.

The worker takes work in this order:

1. **Stream passes**, round robin across streams. They are short, and someone is waiting on each.
2. **Recordings**, in the order they arrived.
3. **A requested model switch.** It runs once the work queued before it is done. The old model is released first, so
   two models never have to fit in memory at once. If the new model fails to load, the previous one is loaded again,
   and the error is reported in `/v1/health`.

Requests that arrive during a switch are answered `503`, and open streams are closed.

## API

Requests and replies are JSON unless stated otherwise. Errors have the same shape for every endpoint:

```json
{"error": {"message": "unsupported language \"xx\" (supported: ar de el ...)", "type": "invalid_request"}}
```

| Status | Meaning |
|---|---|
| `400` | Invalid parameters or body |
| `404` | Unknown route, model, stream or sample |
| `409` | A model is already loading |
| `413` | Body larger than 256 MB |
| `415` | Unsupported `Content-Type` |
| `503` | No model is ready (loading, or none loaded), or too many streams are open |

### Endpoints

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | Server state and the loaded model |
| `GET /v1/models` | Available models |
| `POST /v1/models/load` | Switch models |
| `POST /v1/transcriptions` | Transcribe a recording |
| `POST /v1/streams` | Open a stream |
| `POST /v1/streams/{id}/audio` | Send audio to a stream |
| `GET /v1/streams/{id}` | Read a stream's transcript |
| `DELETE /v1/streams/{id}` | Close a stream |
| `GET /v1/metrics` | Metrics |
| `GET /v1/samples`, `GET /v1/samples/{name}` | Sample WAV files |

### `GET /v1/health`

```json
{
  "status": "ready",
  "model": {
    "name": "cohere-transcribe-2.0-nano", "device": "cuda", "precision": "bf16",
    "backend": "cuda, NVIDIA GeForce RTX 3050 Laptop GPU, compute 8.6, 4.0 GB, 846 MB of weights",
    "encoder_layers": 24, "encoder_hidden": 768, "decoder_layers": 4, "load_seconds": 1.73,
    "gpu_memory_bytes": 886689792, "gpu_memory_peak_bytes": 886689792,
    "languages": ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
  },
  "loading": null,
  "load_error": null
}
```

- **`status`**: one of the following.
  - `ready`: a model is loaded.
  - `loading`: a model is loading. `loading` then names what, and `model` is `null`.
  - `empty`: no model is loaded.
- **`load_error`**: why the last load failed. It stays set until a later load succeeds.

### `GET /v1/models`

Lists the directories under `--models` that hold a model, with the same fields as `/v1/health`:

```json
{"models": [{"name": "cohere-transcribe-2.0", "bytes": 4294823566, "loaded": false},
            {"name": "cohere-transcribe-2.0-nano", "bytes": 912147414, "loaded": true}],
 "status": "ready", "model": {...}, "loading": null, "load_error": null}
```

### `POST /v1/models/load`

```json
{"model": "cohere-transcribe-2.0", "device": "cuda", "precision": "int8"}
```

- **`model`**: a name from `/v1/models`. Paths are not accepted.
- **`device`**: `cpu` (default) or `cuda`.
- **`precision`**: `bf16` (default) or `int8`.

Loading happens in the background. The reply is `202` with the health object, and its `status` is `loading`. Poll
`/v1/health` until `status` is `ready`, then check `load_error`.

The 2B model in bf16 needs 4.2 GB of GPU memory. A smaller GPU refuses it, `load_error` says so, and the previous
model stays loaded. The same model in int8 needs about 2.3 GB.

```sh
curl -X POST localhost:8080/v1/models/load -d '{"model": "cohere-transcribe-2.0", "device": "cuda", "precision": "int8"}'
```

### `POST /v1/transcriptions`

The body is the audio, sent in one of two forms:

| `Content-Type` | Body |
|---|---|
| `audio/wav` (or none) | A WAV file: PCM 8, 16, 24 or 32-bit, or float; any sample rate and channel count |
| `application/octet-stream` | Mono little-endian float32 samples; give the rate as `sample_rate` (default 16000) |

| Query parameter | Default | Description |
|---|---|---|
| `language` | detected | ISO 639-1 code, one of the model's `languages` |
| `mode` | `verbatim` | `verbatim` keeps disfluencies; `clean` removes them |
| `sample_rate` | `16000` | Rate of a float32 body |
| `tokens` | `0` | `1` adds the generated token ids |
| `timestamps` | `0` | `1` adds each word's start and end, to 10 ms |
| `format` | `json` | `srt` or `vtt` replies with subtitles instead (word times included) |

```sh
curl -X POST 'localhost:8080/v1/transcriptions?language=en' -H 'Content-Type: audio/wav' --data-binary @lecture.wav
```

```json
{
  "text": "Appropriate use of blogs can empower students to become more analytical and critical. ...",
  "language": "en", "mode": "verbatim", "duration": 25.68, "chunks": 1,
  "timing": {"queue_seconds": 0.0001, "processing_seconds": 0.3021, "speed": 85.0},
  "model": {"name": "cohere-transcribe-2.0-nano", "device": "cuda", "precision": "bf16"}
}
```

- **`duration`**: seconds of audio.
- **`chunks`**: recordings over 35 s are split at quiet points, and this counts the parts.
- **`queue_seconds`**: time spent waiting for the model.
- **`processing_seconds`**: time spent transcribing.
- **`speed`**: audio seconds per processing second.

With `timestamps=1` the reply also has:

```json
{
  "words": [{"text": "Appropriate", "start": 1.24, "end": 1.8}, {"text": "use", "start": 1.81, "end": 2.08}, ...],
  "unaligned_words": [],
  "alignment_error": null
}
```

- **`words`**: the words with letters or digits (in Chinese and Japanese, each token), in seconds from the start.
- **`unaligned_words`**: words that could not be timed (`text`, and `index` among all the words), when a part of the
  recording has more text than frames to time it on.
- **`alignment_error`**: why words are unaligned, or that their boundaries could not be refined, so they have the
  80 ms times.

Timing the words adds about 10 % on a GPU and 15 % on a CPU. With `format=srt` or `format=vtt` the reply is the
subtitles, as `application/x-subrip` or `text/vtt`:

```sh
curl -X POST 'localhost:8080/v1/transcriptions?format=srt' --data-binary @lecture.wav > lecture.srt
```

The reply comes once the whole recording is transcribed. A 5-minute recording takes about 2 s with nano on an RTX 3050
Laptop GPU.

### Streams

A stream transcribes audio as it arrives, from a microphone or a call, for example.

The client sends what it has every few hundred milliseconds. The server re-transcribes the open part of the stream
each time another half second has arrived, and replies with the transcript so far, split into three parts:

| Field | Meaning |
|---|---|
| `final` | Text that will not change |
| `stable` | Words that the last two passes agreed on |
| `tentative` | The newest words, which may still change |

`text` joins all three. The open part becomes final when the speaker stops: 0.8 s of quiet after sound. A long
stretch of speech is cut once it passes 15 seconds, at its quietest point within its last 4 seconds.

Sound is judged against each stream's own background, learned from its quietest moments. Audio that is only background
is never transcribed, so a quiet room does not turn into invented words.

**Open a stream**

```http
POST /v1/streams
{"language": "en", "mode": "verbatim", "sample_rate": 48000}
```

- **Fields**: all are optional. `sample_rate` is the rate of the samples the client will send (default 16000), and
  the server resamples anything else.
- **Reply**: `201` with the stream object, plus a `Location` header.

**Send audio**

```http
POST /v1/streams/{id}/audio[?end=1]
<mono little-endian float32 samples>
```

- **Reply**: the stream object.
- **`end=1`**: marks the last audio. The body may be empty.

**Read the transcript**

```http
GET /v1/streams/{id}
```

After `end=1`, poll this until `done` is `true`. The last words arrive once the final pass has run.

**Close a stream**

```http
DELETE /v1/streams/{id}
```

The reply is `204`. A stream that receives nothing for 60 seconds is closed automatically.

**The stream object**

```json
{
  "id": "0000000384c1a7e2", "text": "Appropriate use of blogs can empower students",
  "final": "", "stable": "Appropriate use of blogs can empower", "tentative": "students",
  "done": false, "closed": false, "error": null,
  "received_seconds": 4.5, "lag_seconds": 0.25, "passes": 7, "last_pass_seconds": 0.041
}
```

| Field | Meaning |
|---|---|
| `received_seconds` | Audio received so far |
| `lag_seconds` | Received audio that no pass has covered yet: how far behind the transcript is |
| `passes` | Passes made over the stream |
| `last_pass_seconds` | How long the most recent pass took |
| `closed`, `error` | The server ended the stream, after a model switch or a failed pass |

### `GET /v1/metrics`

```json
{
  "uptime_seconds": 512.3,
  "files": {"count": 12, "errors": 0, "audio_seconds": 611.2, "speed": 82.5},
  "live": {"streams": 1, "passes": 214, "errors": 0, "pass_p50_seconds": 0.041, "pass_p95_seconds": 0.118,
           "wait_p95_seconds": 0.002, "max_lag_seconds": 0.25},
  "memory": {"process_bytes": 512000000, "gpu_bytes": 886689792}
}
```

| Field | Meaning |
|---|---|
| `files.speed` | Audio seconds per processing second over the last 200 recordings |
| `live.pass_p50_seconds`, `live.pass_p95_seconds` | Median and 95th percentile time of a pass over a stream, the last 200 passes |
| `live.wait_p95_seconds` | How long passes waited for the model behind other work, 95th percentile |
| `live.max_lag_seconds` | The open stream furthest behind: audio received that no pass has covered yet |
| `memory.process_bytes`, `memory.gpu_bytes` | Memory held now: the process's RAM, and the model's GPU memory |

Pass time and lag are what decide how live the transcript feels. A pass over a stream is due once 0.1 s of new audio
has arrived, or as much audio as the previous pass took to run, whichever is more. A fast device stays about 0.1 s
behind plus how often the client sends; a slow one runs passes back to back without falling further behind. Sending
audio every 0.1 s, as the page does, keeps the lag low.

### Samples

`GET /v1/samples` lists the WAV files in `--samples` as `{"samples": [{"name": ..., "bytes": ...}]}`, and
`GET /v1/samples/{name}` returns one of them. Only names from the listing are served.

## Testing

`tools/server/smoke_test.py` checks a running server end to end. It covers every route, the error replies, the page's
files, a stream, and responsiveness during a 5-minute upload. With `--switch`, it also covers model switching,
including a load that fails and falls back to the previous model.

```sh
python -I tools/server/smoke_test.py --url http://127.0.0.1:8080 --switch
```

It needs only the Python standard library, and is run from the repository root, where it finds the test clips.

## Source

| File | Contents |
|---|---|
| `main.cpp` | Options, startup |
| `http.cpp` | HTTP/1.1 server: a thread per connection, request parsing, limits |
| `api.cpp` | Routes, validation, replies, static files |
| `engine.cpp` | The model's worker thread: loading and switching, the queue, streams and their passes |
| `metrics.cpp` | Counters and recent-window percentiles |
| `json.cpp` | JSON output, and parsing of flat request objects |
| `web/` | The page: `index.html`, `style.css`, `app.js` |
