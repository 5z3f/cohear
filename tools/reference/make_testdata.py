"""Build testdata/: clips for the paths the bundled ones do not cover, from the model's tests/audio.

  - en_long-concat.wav, ja_long-concat.wav: three clips with 0.5 s gaps, over 60 s, so transcription is chunked
  - en_5min-concat.wav: the two English clips eight times over, 9 chunks: a full batch of chunks for the decoder
  - auto-*.wav: copies dumped with --auto-language, for language detection

  .venv/Scripts/python -I tools/reference/make_testdata.py
  then: tools/reference/dump_reference.py --out refdata testdata/*long*.wav, and --auto-language testdata/auto-*.wav
"""

import pathlib
import shutil

import numpy as np
import soundfile as sf

AUDIO = pathlib.Path("models/cohere-transcribe-2.0-nano/tests/audio")
OUT = pathlib.Path("testdata")


def concat(names: list[str], out: pathlib.Path) -> None:
    gap = np.zeros(8000, dtype="int16")
    parts = [sf.read(AUDIO / n, dtype="int16")[0] for n in names]
    sf.write(out, np.concatenate([p for part in parts for p in (part, gap)]), 16000, subtype="PCM_16")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    concat(["en_us-1852__row_000300.wav", "en_us-1671__row_000110.wav", "en_us-1852__row_000300.wav"],
           OUT / "en_long-concat.wav")
    concat(["ja_jp-1961__row_000592.wav", "ja_jp-1744__row_000641.wav", "ja_jp-1961__row_000592.wav"],
           OUT / "ja_long-concat.wav")
    concat(["en_us-1852__row_000300.wav", "en_us-1671__row_000110.wav"] * 8, OUT / "en_5min-concat.wav")
    for name in ["de_de-1756__row_000453", "ko_kr-1670__row_000138", "cmn_hans_cn-1972__row_000562",
                 "pt_br-1829__row_000739"]:
        shutil.copy(AUDIO / f"{name}.wav", OUT / f"auto-{name}.wav")


if __name__ == "__main__":
    main()
