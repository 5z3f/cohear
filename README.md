<p align="center">
  <img src="docs/images/banner.svg" alt="cohear" width="100%">
</p>

Inference for [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) in C++, on the CPU or an
NVIDIA GPU, with no external dependencies.

![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C)
![CPU](https://img.shields.io/badge/CPU-x86--64%20AVX2%20%7C%20ARM64%20NEON-informational)
![GPU](https://img.shields.io/badge/GPU-CUDA-76B900)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)

```console
$ cohear --language en lecture.wav
Appropriate use of blogs can empower students to become more analytical and critical.

$ cohear --language pl piramida.wav
Wielka piramida zbudowana w III wieku przed naszą erą jest jedną z wielu dużych piramid wzniesionych ku czci zmarłego Faraona.
```

## Overview

cohear runs the full Cohere Transcribe 2.0 pipeline: it reads the audio, extracts log-mel features, runs the
FastConformer encoder and the Transformer decoder, and turns the generated tokens into text. Everything from loading
the weights to matrix multiplication is implemented here, on the CPU and in custom CUDA kernels, so the only
thing it needs at runtime is the standard library (and the NVIDIA driver, for the GPU).

The output matches the reference PyTorch implementation token for token, on the CPU and on the GPU, and each
intermediate stage is checked against tensors dumped from it. On the CPU, cohear transcribes about 2.5x faster
than PyTorch while using less than half the memory. On a laptop GPU, Nano runs at about 90x real time. Optional 8-bit
weights halve the memory at a small cost in accuracy, which lets the 2B model fit on a 4 GB GPU.

It handles every language the models support, detects the language on its own when none is given, produces either
verbatim or clean transcripts, and splits long recordings into chunks at natural pauses. The library has a small API
that returns errors as values. An HTTP server adds an API for recordings and live streams, model switching, metrics
and a web page.

Supported languages: Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish,
Portuguese, Spanish, Vietnamese.

## Benchmarks

```mermaid
xychart-beta
    title "Transcription speed on CPU (higher is better)"
    x-axis ["PyTorch 2.15", "cohear", "cohear --int8"]
    y-axis "Speed (x real time)" 0 --> 30
    bar [8.8, 21.8, 24.6]
```

| | PyTorch 2.15 (transformers) | cohear | cohear `--int8` |
|---|---:|---:|---:|
| Speed (x real time) | 8.8x | **21.8x** | **24.6x** |
| Peak memory | 2.4 GB | **1.0 GB** | **0.63 GB** |
| Matches PyTorch output | n/a (reference) | 35 / 35 clips | 33 / 35 clips |

Six clips of 105 s total audio (English, German, Japanese, French, Korean) on an AMD Ryzen 5 5600H (6 cores, AVX2).
Both implementations run in float32 with 6 threads and greedy decoding, and each figure is the median of three runs
after a warm-up. To reproduce, run `bench/bench.cpp` and `tools/reference/bench_reference.py`.

### GPU, and the 2B model

All 28 bundled clips (488 s of audio, 14 languages) on the same laptop, with an NVIDIA GeForce RTX 3050 Laptop GPU
(4 GB):

| Model | Device | Precision | Speed (x real time) | Memory |
|---|---|---|---:|---:|
| Nano | CPU | bf16 | 20x | 1.0 GB |
| Nano | CUDA | bf16 | **90.8x** | 0.98 GB GPU |
| Nano | CUDA | int8 | **100.4x** | 0.61 GB GPU |
| 2B | CPU | bf16 | 5.5x | 4.3 GB |
| 2B | CPU | int8 | 5.6x | 2.5 GB |
| 2B | CUDA | int8 | **30.2x** | 2.4 GB GPU |

The 2B model in bf16 needs 4.2 GB of GPU memory, so a 4 GB card refuses to load it rather than run it from system
memory; on a larger GPU it runs as Nano does. The GPU computes in float32 on the CUDA cores, as the CPU does: tensor
cores would round the activations and lose the exact match with the reference.

## Getting started

### Download

[Releases](https://github.com/5z3f/cohear/releases) has `cohear` and `cohear_server` for Windows (x86-64), Linux
(x86-64) and macOS (Apple Silicon). The Windows and Linux builds also run on an NVIDIA GPU with `--cuda`: a GeForce GTX
16 or RTX 20 series or newer, with driver 580 or newer; without one they run on the CPU. Each archive has an empty
`models` folder for the models below. The Linux build needs glibc 2.38 or newer (Ubuntu 24.04, Debian 13, Fedora 39),
and the macOS build macOS 14 or newer. The macOS binaries are not signed, so macOS blocks them when they are downloaded
with a browser; `xattr -dr com.apple.quarantine <folder>` lets them run. The `nightly` release is built from every
commit to `master`.

### Requirements

| Platform | Tested compiler | Status |
|---|---|---|
| Windows, x86-64 | MSVC 19.51 (Visual Studio 2026) | Supported |
| Linux, x86-64 | GCC 13.3 | Supported |
| macOS, Apple Silicon | Apple Clang 17 (Xcode 16.4) | Supported |
| NVIDIA GPU, Windows | CUDA 13.5 | Supported |
| NVIDIA GPU, Linux | CUDA 13.5 | Builds; not yet tested on a GPU |

On x86-64, the CPU needs AVX2 and FMA (Intel Haswell, AMD Zen or newer). Building requires CMake 3.25 or newer and
Ninja. The GPU backend is optional and needs the CUDA Toolkit to build; the CUDA runtime is linked statically, so the
binaries need only the NVIDIA driver to run.

### Download the model

```sh
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir models/cohere-transcribe-2.0-nano
hf download CohereLabs/cohere-transcribe-2.0 --local-dir models/cohere-transcribe-2.0
```

Either model is enough. Each directory is used as downloaded: `config.json`, `processor_config.json`,
`generation_config.json`, `tokenizer.json` and `model.safetensors` (about 0.9 GB for Nano, 4.3 GB for 2B).

### Build

```sh
cmake --preset release            # CPU only, binaries in bin/release/
cmake --build --preset release

cmake --preset cuda               # CPU and GPU, binaries in bin/cuda/
cmake --build --preset cuda
```

On Windows, run these from a Visual Studio developer prompt, or prefix them with `tools\vc.bat`, which sets up the MSVC
environment. The `cuda` preset builds for the GPU in the machine; set `CMAKE_CUDA_ARCHITECTURES` to build for others.

| Target | Description |
|---|---|
| `cohear` | Command-line transcriber |
| `cohear_server` | HTTP API server with a web page |
| `cohear_bench` | Per-stage timing benchmark |
| `cohear_unit_tests`, `cohear_reference_tests` | Test suites |

## Usage

### Command line

```sh
cohear [options] <audio.wav>...
```

| Option | Description |
|---|---|
| `--model <dir>` | Model directory (default: `models/cohere-transcribe-2.0-nano`; `models/cohere-transcribe-2.0` for 2B) |
| `--language <code>` | `ar de el en es fr it ja ko nl pl pt vi zh`; detected when omitted |
| `--clean` | Clean transcript without disfluencies (default: verbatim) |
| `--int8` | 8-bit weights: lower memory, faster decoding, near-identical output |
| `--cuda` | Run on the GPU (a build with the `cuda` preset) |
| `--threads <n>` | Worker threads (default: one per physical core) |
| `--no-dither` | Disable the feature extractor's dither (matches NeMo instead of transformers) |
| `--tokens` | Also print the generated token ids |
| `--words` | Also print each word with its start and end time (10 ms) |
| `--srt`, `--vtt` | Print subtitles (SubRip or WebVTT) from the word times instead of the text |
| `--timing` | Print load time, transcription time and peak memory to stderr |

Input is any WAV file: 8, 16, 24 or 32-bit PCM, or 32 or 64-bit float, at any sample rate and channel count. Audio is
mixed to mono and resampled to 16 kHz.

### Library

```cpp
#include <cohear/cohear.h>

auto model = cohear::model::load("models/cohere-transcribe-2.0-nano");
if (!model)
    return report(model.error().message);

// from a file
auto result = (*model)->transcribe_file("lecture.wav", {.language = "en"});

// or from mono float samples at 16 kHz
auto clean = (*model)->transcribe(samples, {.language = "de", .mode = cohear::transcript_mode::clean});

if (result)
    std::puts(result->text.c_str());
```

```cmake
add_subdirectory(cohear)
target_link_libraries(my_app PRIVATE cohear::cohear)
```

| `load_options` | Default | Description |
|---|---|---|
| `device` | `cpu` | `cpu`, or `cuda` for the GPU |
| `threads` | `0` | Worker threads; `0` uses one per physical core |
| `precision` | `bf16` | `bf16` reproduces the reference exactly; `int8` halves weight memory |

| `transcribe_options` | Default | Description |
|---|---|---|
| `language` | empty | ISO 639-1 code; empty detects the language |
| `mode` | `verbatim` | `verbatim` keeps disfluencies; `clean` removes them |
| `dither` | `true` | The feature extractor's deterministic dither, as in transformers |
| `word_timestamps` | `false` | Time each word (in Chinese and Japanese, each token) to 10 ms |

A `transcript` holds the text, the generated token ids and the number of chunks the audio was split into. Audio longer
than 35 seconds is split at quiet points, and the chunks are decoded together in batches.

With `word_timestamps`, `transcript::words` lists the words of the text with their start and end in seconds, as
`align_word_timestamps` gives them: the words are force-aligned on the 80 ms frames of the model's word timestamp head,
then the word boundary head places each start and end on the 10 ms spectrogram frames near those. Words of
punctuation alone are left out. Words that cannot be timed (a chunk with fewer frames than its text needs) are listed
in `transcript::unaligned_words` with their positions, and `transcript::alignment_error` says what went wrong, as the
processor's `unaligned_words` and `alignment_error` do. The heads run where the encoder does and are loaded on first use: on the bundled
clips, timing words adds about 15 % on the CPU and 10 % on the GPU.

`model::info()` describes a loaded model: its name, device, precision, size, languages and GPU memory. `parse_wav`,
`read_wav` and `resample` are public as well, for audio that does not come from a file. A model transcribes one call
at a time: share it between threads behind a mutex.

## Server

`cohear_server` serves an HTTP API with a web page on top:

```sh
cohear_server --cuda --port 8080
```

- **Recordings**: `POST /v1/transcriptions` takes a WAV file or raw float samples, and returns the text, word
  times (`timestamps=1`) or SRT and VTT subtitles (`format=srt|vtt`).
- **Live streams**: audio sent as it arrives, with the transcript split into final, agreed and tentative text.
- **Model switching**: any model under `models/`, on the CPU or the GPU, in bf16 or int8, while the server runs. A
  load that fails falls back to the previous model.
- **Metrics**: speed, pass latency percentiles, queue wait, stream lag, and process and GPU memory.

On the page you can switch models, transcribe a sample clip or the microphone live, transcribe uploaded files, and
see the server's speed. \
The API is documented in [tools/server/README.md](tools/server/README.md).

![The cohear_server page: speed, latency and memory, a live transcription of a sample clip, and the model panel](docs/images/server-page.png)

## Accuracy and verification

cohear is validated against the PyTorch implementation in `transformers` at three levels:

| Level | Method | Result |
|---|---|---|
| Kernels | GEMM, attention and activations against double-precision references | Relative error below 10⁻⁵ |
| Stages | Features, subsampling, every encoder layer, the bridge and the logits, against PyTorch tensor dumps | Relative error about 10⁻⁶ (features below 8·10⁻⁶) |
| Transcripts | Generated tokens and text on 35 reference clips, per model | Token-identical on all 35, CPU and GPU |
| Word timestamps | Word times of 35 clips (1,854 words, three of them long recordings) against `align_word_timestamps`; the text handling against the tokenizers on every code point and 36,000 texts; the aligner and the boundary placement on 800 random cases | Identical on all words at 10 ms, CPU and GPU |

The GPU kernels are tested against the CPU's: the elementwise ones (activations, RoPE) give the same bits, and matrix
products and attention agree to within float rounding. A sequence decoded in a batch gets exactly the tokens it gets
alone.

The reference set contains:

- the model's 28 bundled samples, two per language
- three long recordings (about 60 s and 5 minutes) that are transcribed in chunks
- four clips run with automatic language detection

`tools/accuracy.py` reports the agreement for each model and precision:

| Model | Precision | Token-identical clips | Error rate against PyTorch |
|---|---|---:|---:|
| Nano | `bf16`, CPU and CUDA | 35 / 35 | 0.00 % |
| Nano | `int8`, CPU and CUDA | 33 / 35 | 0.10 % (2 of 1,945 words and characters) |
| 2B | `bf16`, CPU and CUDA | 35 / 35 | 0.00 % |
| 2B | `int8`, CPU and CUDA | 34 / 35 | 0.05 % (1 of 1,925 words and characters) |

## Architecture

```mermaid
flowchart TD
    subgraph audio["Audio"]
        direction LR
        WAV["WAV file"] --> RESAMPLE["Resample<br/>mono, 16 kHz"] --> CHUNKS["Chunking<br/>35 s, at pauses"] --> FEATURES["Log-mel<br/>128 bins"]
    end
    subgraph model["Model"]
        direction LR
        ENCODER["Encoder<br/>24 or 48 layers"] --> BRIDGE["Projection<br/>to 1024"] --> DECODER["Decoder<br/>4 or 8 layers"]
        PROMPT["Prompt<br/>language, mode"] --> DECODER
    end
    subgraph text["Text"]
        direction LR
        TOKENIZER["BPE detokenizer"] --> TRANSCRIPT["Transcript"]
    end
    audio --> model --> text
```

```mermaid
flowchart TD
    CLI["cohear CLI"] --> API["public API<br/>cohear.h"]
    SERVER["cohear_server"] --> API
    API --> MODEL["model<br/>encoder, decoder, weights, chunking"]
    MODEL --> AUDIO["audio<br/>features, FFT, resampling"]
    MODEL --> TEXT["text<br/>BPE tokenizer"]
    MODEL --> CPU["cpu<br/>GEMM, attention, norms"]
    MODEL --> CUDA["cuda<br/>the same kernels on the GPU"]
    MODEL --> IO["io<br/>safetensors, WAV, memory mapping"]
    CPU --> UTIL["util<br/>thread pool, JSON, profiling"]
    AUDIO --> UTIL
    TEXT --> UTIL
    IO --> UTIL
```

| Component | Source | Notes |
|---|---|---|
| Audio input | `src/io/wav.cpp`, `src/audio/resample.cpp` | WAV parsing; polyphase Kaiser-windowed sinc resampling |
| Features | `src/audio/features.cpp`, `src/audio/fft.cpp` | Reproduces `torch.randn` so the dither matches exactly |
| Encoder | `src/model/encoder.cpp` | Conv subsampling and macaron Conformer layers; batch norm folded at load |
| Decoder | `src/model/decoder.cpp` | Several sequences per step; cross-attention keys and values precomputed |
| Kernels | `src/cpu/gemm.cpp`, `src/cpu/ops.cpp` | 6x16 register-tiled GEMM (bf16 or int8 weights), attention, norms |
| Backends | `src/model/backend.h`, `cpu_backend.cpp`, `cuda_backend.cpp` | The encoder and decoder on the CPU or the GPU; greedy tokens picked on the device |
| GPU kernels | `src/cuda/` | Tiled float32 GEMMs over bf16 or int8 weights, tiled attention, norms; no cuBLAS |
| Long audio | `src/audio/chunks.cpp` | Splits at the quietest 100 ms window, as the reference processor does |
| Tokenizer | `src/text/tokenizer.cpp` | Byte-fallback BPE decoding, and encoding for the word alignment |
| Weights | `src/io/safetensors.cpp`, `src/model/weights.cpp` | Memory-mapped safetensors, repacked into GEMM panels |
| Threading | `src/util/thread_pool.cpp` | Spin-then-sleep pool suited to the decoder's short parallel loops |

### Repository layout

```
include/cohear/       public API
src/                  library sources: audio, io, text, cpu, model, util
tools/cli/            command-line tool
tools/server/         HTTP API server and its web page
bench/                benchmarks
tests/                unit and reference tests
tools/                accuracy, A/B benchmarking and reference-dump scripts
```

## Development

### Tests

```sh
ctest --preset fast        # unit tests
ctest --preset reference   # end-to-end against PyTorch dumps in refdata/
```

Environment variables point the reference tests elsewhere:

| Variable | Effect |
|---|---|
| `COHEAR_TEST_DEVICE=cuda` | Run them on the GPU |
| `COHEAR_TEST_PRECISION=int8` | Run the word timestamp comparison with 8-bit weights (reported, not checked) |
| `COHEAR_TEST_TIMESTAMP_REFDATA` | Another directory of word timestamp references |
| `COHEAR_TEST_MODEL`, `COHEAR_TEST_REFDATA` | Another model and its dumps, for example `models/cohere-transcribe-2.0` and `refdata-2b` |

### Reference data

The reference tests read tensors and transcripts produced by the PyTorch model. To generate them (requires Python
3.12+):

```sh
python -m venv .venv
.venv/Scripts/pip install torch transformers soundfile psutil
.venv/Scripts/python -I tools/reference/make_testdata.py

.venv/Scripts/python -I tools/reference/dump_reference.py --model models/cohere-transcribe-2.0-nano --out refdata \
    models/cohere-transcribe-2.0-nano/tests/audio/*.wav testdata/*long*.wav testdata/en_5min*.wav
.venv/Scripts/python -I tools/reference/dump_reference.py --model models/cohere-transcribe-2.0-nano --out refdata \
    --auto-language testdata/auto-*.wav
```

The word timestamp references go to `refdata-ts` (`refdata-ts-auto` with detected languages):

```sh
.venv/Scripts/pip install torchaudio tokenizers
.venv/Scripts/python -I tools/reference/dump_reference.py --model models/cohere-transcribe-2.0-nano --out refdata-ts     --timestamps models/cohere-transcribe-2.0-nano/tests/audio/*.wav testdata/*long*.wav testdata/en_5min*.wav
.venv/Scripts/python -I tools/reference/dump_reference.py --model models/cohere-transcribe-2.0-nano     --out refdata-ts-auto --timestamps --auto-language testdata/auto-*.wav
.venv/Scripts/python -I tools/reference/dump_alignment_cases.py --model models/cohere-transcribe-2.0-nano     --refdata refdata-ts refdata-ts-auto --out refdata-ts
```

`tools/reference/make_unicode_tables.py` regenerates `src/text/unicode_data.h` from the same Python and tokenizers.

For the 2B model, run the same commands with `--model models/cohere-transcribe-2.0 --out refdata-2b`. Its float32
reference needs about 9 GB of RAM.

### Benchmarking

```sh
# compare two builds on every clip
.venv/Scripts/python -I tools/bench_compare.py <baseline>/cohear_bench.exe bin/release/cohear_bench.exe

# accuracy against the reference transcripts
.venv/Scripts/python -I tools/accuracy.py [-- --int8]
.venv/Scripts/python -I tools/accuracy.py --exe bin/cuda/cohear.exe --refdata refdata-2b \
    -- --model models/cohere-transcribe-2.0 --cuda --int8

# PyTorch on the same clips
.venv/Scripts/python -I tools/reference/bench_reference.py --model models/cohere-transcribe-2.0-nano <clips>
```

## License

cohear is licensed under the [Apache License 2.0](LICENSE).

The model weights are published by Cohere under the Apache 2.0 license as well; see the model cards
([2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
[Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)).

`src/text/unicode_data.h` is generated from the Unicode Character Database, under the
[Unicode License v3](https://www.unicode.org/license.txt).

The 8-bit weight format follows the block quantization scheme of llama.cpp's Q8_0. The server's
word-stabilization approach for streams follows the local-agreement policy of whisper_streaming.
