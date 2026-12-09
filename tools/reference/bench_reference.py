"""Time the transformers model the way bench/bench.cpp times cohear: one warm-up run, then the median of --reps
runs per clip, split into features, encoder and decoder, float32, greedy.

  .venv/Scripts/python -I tools/reference/bench_reference.py --model models/cohere-transcribe-2.0-nano clip.wav ...
"""

import argparse
import pathlib
import statistics
import sys
import time

import numpy as np
import psutil
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def language_of(stem: str, fallback: str) -> str:
    prefix = stem.split("_")[0]
    prefix = {"cmn": "zh"}.get(prefix, prefix)
    return prefix if len(prefix) == 2 else fallback


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype)
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    print(f"pytorch {torch.__version__} {args.device} {args.dtype}  load {time.perf_counter() - started:.2f} s, "
          f"{torch.get_num_threads()} threads")
    print(f"{'clip':32} {'audio':>7} {'tokens':>7} {'features':>9} {'encoder':>9} {'decoder':>9} {'total':>8} {'x rt':>7}")

    def sync() -> None:
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    audio_total = 0.0
    time_total = 0.0
    for path in map(pathlib.Path, args.clips):
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1).astype(np.float32)
        language = language_of(path.stem, args.language)

        def run():
            t0 = time.perf_counter()
            inputs = processor.apply_transcription_request([audio], language=language, transcript_mode="verbatim")
            features = inputs["input_features"].to(args.device, dtype)
            mask = inputs["attention_mask"].to(args.device)
            prompt = inputs["decoder_input_ids"].to(args.device)
            sync()
            t1 = time.perf_counter()
            with torch.inference_mode():
                encoded = model.model.encoder(features, attention_mask=mask)
                sync()
                t2 = time.perf_counter()
                out = model.generate(attention_mask=mask, encoder_outputs=encoded, decoder_input_ids=prompt,
                                     do_sample=False, num_beams=1)
                sync()
            t3 = time.perf_counter()
            return t1 - t0, t2 - t1, t3 - t2, out.shape[1] - prompt.shape[1] - 1

        run()
        runs = [run() for _ in range(args.reps)]
        f, e, d = (statistics.median(r[i] for r in runs) for i in range(3))
        total = statistics.median(r[0] + r[1] + r[2] for r in runs)
        seconds = len(audio) / rate
        audio_total += seconds
        time_total += total
        print(f"{path.stem[:32]:32} {seconds:6.1f}s {runs[0][3]:7d} {1e3 * f:8.1f}ms {1e3 * e:8.1f}ms {1e3 * d:8.1f}ms "
              f"{total:7.3f}s {seconds / total:6.1f}x")
    peak = psutil.Process().memory_info().peak_wset / 2**20 if hasattr(psutil.Process().memory_info(), "peak_wset") else 0
    print(f"total: {audio_total:.1f} s of audio in {time_total:.2f} s, {audio_total / time_total:.1f}x real time; "
          f"peak memory {peak:.0f} MB")


if __name__ == "__main__":
    main()
