"""Compare two cohear_bench builds on every clip: runs them alternately for --rounds rounds (so thermal drift
hits both alike) and prints the median time per clip and stage, and the change.

  .venv/Scripts/python -I tools/bench_compare.py bin/baseline/cohear_bench.exe bin/release/cohear_bench.exe
  (--flag=--int8 to time both with 8-bit weights, --candidate-flag=--int8 for the candidate only)
"""

import argparse
import pathlib
import statistics
import subprocess
import sys

STAGES = ("features", "encoder", "decoder", "total")


def run(exe: str, clips: list[str], model: str, flags: list[str]) -> tuple[dict, float]:
    command = [str(pathlib.Path(exe).resolve()), "--model", model, "--reps", "1", *flags, *clips]
    out = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    rows = {}
    peak = 0.0
    for line in out.splitlines():
        parts = line.split()
        if line.startswith("total:"):
            peak = float(parts[-2])
        elif len(parts) == 8 and parts[1].endswith("s") and parts[3].endswith("ms"):
            rows[parts[0]] = {
                "tokens": int(parts[2]),
                "features": float(parts[3][:-2]),
                "encoder": float(parts[4][:-2]),
                "decoder": float(parts[5][:-2]),
                "total": 1e3 * float(parts[6][:-1]),
            }
    return rows, peak


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--model", default="models/cohere-transcribe-2.0-nano")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--flag", action="append", default=[], help="passed to both builds, e.g. --int8")
    parser.add_argument("--candidate-flag", action="append", default=[], help="passed to the candidate only, e.g. --int8")
    args = parser.parse_args()
    clips = sorted(str(p) for p in pathlib.Path(args.model, "tests", "audio").glob("*.wav"))

    results = {args.baseline: [], args.candidate: []}
    peaks = {args.baseline: [], args.candidate: []}
    for r in range(args.rounds):
        order = [args.baseline, args.candidate] if r % 2 == 0 else [args.candidate, args.baseline]
        for exe in order:
            rows, peak = run(exe, clips, args.model, args.flag + (args.candidate_flag if exe == args.candidate else []))
            results[exe].append(rows)
            peaks[exe].append(peak)
        print(f"round {r + 1}/{args.rounds} done", file=sys.stderr)

    def median(exe, clip, stage):
        return statistics.median(rows[clip][stage] for rows in results[exe])

    names = sorted(results[args.baseline][0])
    print(f"{'clip':32} {'tokens':>6}  {'encoder ms':>17} {'decoder ms':>17} {'total ms':>17}  change")
    sums = {exe: dict.fromkeys(STAGES, 0.0) for exe in results}
    token_mismatch = []
    for name in names:
        cells = []
        for stage in ("encoder", "decoder", "total"):
            a, b = median(args.baseline, name, stage), median(args.candidate, name, stage)
            cells.append(f"{a:8.1f}→{b:8.1f}")
        for exe in results:
            for stage in STAGES:
                sums[exe][stage] += median(exe, name, stage)
        ta, tb = results[args.baseline][0][name]["tokens"], results[args.candidate][0][name]["tokens"]
        if ta != tb:
            token_mismatch.append(name)
        a, b = median(args.baseline, name, "total"), median(args.candidate, name, "total")
        print(f"{name[:32]:32} {tb:6d}  {' '.join(cells)}  {100 * (b / a - 1):+6.1f}%")
    print()
    for stage in STAGES:
        a, b = sums[args.baseline][stage], sums[args.candidate][stage]
        print(f"sum {stage:9} {a:9.1f} ms → {b:9.1f} ms  {100 * (b / a - 1):+6.1f}%")
    print(f"peak memory {statistics.median(peaks[args.baseline]):.0f} MB → {statistics.median(peaks[args.candidate]):.0f} MB")
    print("token counts identical on every clip" if not token_mismatch else f"TOKEN COUNTS DIFFER: {token_mismatch}")


if __name__ == "__main__":
    main()
