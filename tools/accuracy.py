"""How far cohear's transcripts are from the PyTorch reference in refdata/: clips with identical tokens, and the
word error rate against the reference text (character error rate for Chinese and Japanese).

  .venv/Scripts/python -I tools/accuracy.py [--exe bin/release/cohear.exe] [-- extra CLI flags, e.g. --int8]
"""

import argparse
import collections
import json
import pathlib
import subprocess
import sys

AUDIO_DIRS = [pathlib.Path("models/cohere-transcribe-2.0-nano/tests/audio"), pathlib.Path("testdata")]


def edit_distance(a: list, b: list) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def units(text: str, language: str) -> list[str]:
    if language in ("zh", "ja"):
        return [c for c in text if not c.isspace()]
    return text.split()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default="bin/release/cohear.exe")
    parser.add_argument("--refdata", default="refdata")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("flags", nargs="*")
    args = parser.parse_args()

    # clips grouped by the --language they need, so the model loads once per group
    groups = collections.defaultdict(list)
    for meta_path in sorted(pathlib.Path(args.refdata).glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        audio = next((d / meta["clip"] for d in AUDIO_DIRS if (d / meta["clip"]).exists()), None)
        if audio is None:
            continue
        automatic = meta["clip"].startswith("auto-")
        groups["" if automatic else meta["language"]].append((audio, meta))

    exe = str(pathlib.Path(args.exe).resolve())
    identical = 0
    errors = 0
    total = 0
    count = 0
    for language, clips in groups.items():
        command = [exe, "--tokens", *args.flags]
        if language:
            command += ["--language", language]
        command += [str(audio) for audio, _ in clips]
        lines = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()
        for (audio, meta), (text_line, token_line) in zip(clips, zip(lines[0::2], lines[1::2])):
            text = text_line.split(": ", 1)[1] if len(clips) > 1 else text_line
            tokens = [int(t) for t in token_line.split()]
            expected = [t for t in meta["generated_ids"] if t != 3]
            reference_language = meta["language"] or language
            ref = units(meta["text"], reference_language)
            distance = edit_distance(units(text, reference_language), ref)
            identical += tokens == expected
            errors += distance
            total += len(ref)
            count += 1
            if args.verbose or distance:
                print(f"{meta['clip'][:34]:34} {distance:3d} / {len(ref):3d}  {'' if tokens == expected else 'tokens differ'}")
                if distance:
                    print(f"    ref: {meta['text'][:160]}\n    got: {text[:160]}")
    print(f"{count} clips: {identical} token-identical, error rate {100 * errors / max(total, 1):.2f}% "
          f"({errors} of {total} words/characters)")


if __name__ == "__main__":
    main()
