"""Save what the word timestamps' text handling and aligner are checked against, from the processor itself.

<out>/alignment_words.json   texts with their language (null: detected) and the words and CTC labels
                             CohereAsrV2Processor._alignment_targets gives them: every transcript of the reference
                             dumps, every piece of the model's vocabulary as text, hand-picked edge cases, and seeded
                             random strings over all of Unicode
<out>/normalizers.json       per code point (each between "a" and "b"), what the model tokenizer's normalizer, the
                             alignment tokenizer's normalizer, NFKC and casefold make of it, where any of them changes
                             it (unassigned and private-use ones only where more than the alignment one does); and the
                             same for the random strings
<out>/aligner_cases.json     seeded random log probabilities and labels (repeats, frames to spare or none, ties, frames
                             split in two) with torchaudio's forced_align path
<out>/boundary_cases.json    seeded random boundary scores and anchors (crowded, far apart, ties, impossible) with the
                             processor's _place_word_boundaries placement

Run with the venv's interpreter in isolated mode:
  .venv/Scripts/python -I tools/reference/dump_alignment_cases.py --model models/cohere-transcribe-2.0-nano \
      --refdata refdata-ts refdata-ts-auto --out refdata-ts
"""

import argparse
import json
import pathlib
import random
import sys
import unicodedata

import numpy as np
import torch
from torchaudio.functional import forced_align
from transformers import AutoProcessor
from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _place_word_boundaries

EDGE_CASES = [
    ("Hello, world! It's 3.14 or 3,14; e.g. 1.000.000 and .5 and 5.", "en"),
    ("Straße STRASSE ǅemal İstanbul ΣΊΣΥΦΟΣ ﬁnance ﬀ Ⅻ x² ½ ㎏ ℃ №5", None),
    ("été café ñ ǻ 각 가", None),
    ("١٫٥ ٣٫١٤ ١٬٠٠٠ ٫٥ 1٫5 السَّلَامُ عَلَيْكُمْ", "ar"),
    ("Ｈｅｌｌｏ　ｗｏｒｌｄ！ ｶﾀｶﾅ ｶﾞｷﾞ ﾊﾟ", None),
    ("東京は晴れ。今日は「いい天気」ですね！ｶﾞｷﾞ", "ja"),
    ("我们今天去公园，好吗？３．５公里。", "zh"),
    ("Tiếng Việt có dấu: ạ ả ã ế ề ể ễ ệ, Đ đ", "vi"),
    ("한국어 문장입니다. ㄱㄴㄷ ㅏㅑ", "ko"),
    ("Ελληνικά: ΆΈΉΊΌΎΏ ΐΰ ς σ", "el"),
    ("tab\there  two  spaces  nbsp thin　ideo​zw‍j‌nj", None),
    ("emoji 👍🏽 👨‍👩‍👧 🇺🇸🇫🇷 ❤️ #1 @home $5 100% a&b <unk> ▁x", None),
    ("ˈfəʊnɛtɪks ʃ ŋ — – … “quotes” ‘single’ «guillemets» ¿qué? ¡sí!", None),
    ("uh, um... yeah—no. Mr. Smith's 2nd-floor office (Room 4B).", "en"),
    ("", "en"),
    ("...", "en"),
    ("a", "zh"),
]


def random_strings(seed: int, count: int) -> list[str]:
    """random text over the assigned code points, with spaces, marks and digits more often"""
    rng = random.Random(seed)
    assigned = [cp for cp in range(0x110000) if unicodedata.category(chr(cp)) not in ("Cn", "Cs")]
    marks = [cp for cp in assigned if unicodedata.category(chr(cp)).startswith("M")]
    digits = [cp for cp in assigned if unicodedata.category(chr(cp)) in ("Nd", "No")]
    out = []
    for _ in range(count):
        chars = []
        for _ in range(rng.randint(1, 12)):
            roll = rng.random()
            pool = marks if roll < 0.2 else digits if roll < 0.3 else assigned
            chars.append(chr(rng.choice(pool)))
            if rng.random() < 0.15:
                chars.append(rng.choice([" ", ".", "٫", " "]))
        out.append("".join(chars))
    return out


def alignment_words(processor, texts) -> list[dict]:
    out = []
    for text, language in texts:
        words, labels, repeats = processor._alignment_targets(text, language)
        out.append({"text": text, "language": language, "words": [[w, l] for w, l in words], "repeats": repeats})
    return out


def normalizer_cases(processor, strings) -> dict:
    text_normalizer = processor.tokenizer.backend_tokenizer.normalizer
    label_normalizer = processor.alignment_tokenizer.backend_tokenizer.normalizer

    def entry(text):
        return {
            "text": text,
            "model": text_normalizer.normalize_str(text),
            "alignment": label_normalizer.normalize_str(text),
            "nfkc": unicodedata.normalize("NFKC", text),
            "casefold": text.casefold(),
        }

    points = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        text = "a" + chr(cp) + "b"
        e = entry(text)
        unchanged = (
            e["model"] == "▁" + text
            and e["alignment"] == "▁" + text
            and e["nfkc"] == text
            and e["casefold"] == text
        )
        # unassigned and private-use code points that only the alignment normalizer drops are left out: the
        # tables of what it drops come from the same library
        trivial = unicodedata.category(chr(cp)) in ("Cn", "Co") and e["alignment"] == "▁ab"
        if not unchanged and not (trivial and e["model"] == "▁" + text and e["nfkc"] == text and e["casefold"] == text):
            points.append(e)
    return {"code_points": points, "strings": [entry(s) for s in strings]}


def aligner_cases(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    cases = []
    for index in range(count):
        classes = rng.randint(3, 12)
        blank = classes - 1
        length = rng.randint(1, 15)
        labels = [rng.randrange(classes - 1) for _ in range(length)]
        if rng.random() < 0.3:
            # runs of one label, which need blanks between
            labels = [labels[0]] * length
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        needed = length + repeats
        repeat = 2 if index % 5 == 4 else 1
        tight = rng.random() < 0.3
        frames_needed = -(-needed // repeat)
        frames = frames_needed if tight else frames_needed + rng.randint(0, 3 * needed)
        logits = torch.randn(frames, classes, generator=generator)
        if index % 3 == 0:
            # coarse values give equal path scores, which only the order of comparisons settles
            logits = (logits * 2).round() / 2
        log_probs = logits.log_softmax(-1)
        expanded = log_probs.repeat_interleave(repeat, dim=0) if repeat > 1 else log_probs
        path, _ = forced_align(expanded[None], torch.tensor([labels]), blank=blank)
        cases.append(
            {
                "frames": frames,
                "repeat": repeat,
                "classes": classes,
                "blank": blank,
                "labels": labels,
                "log_probs": log_probs.flatten().tolist(),
                "path": path[0].tolist(),
            }
        )
    return cases


def boundary_cases(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    cases = []
    for index in range(count):
        words = rng.randint(0, 12)
        frames = rng.randint(1, 40 * max(words, 1))
        logits = torch.randn(frames, 2, generator=generator) * 3
        if index % 4 == 0:
            logits = logits.round()
        scores = torch.nn.functional.logsigmoid(logits).numpy().astype("float64")
        scores = np.concatenate([scores, scores[-1:]])
        anchors, position = [], 0
        for _ in range(words):
            start = min(frames, position + rng.randint(0, 30))
            end = min(frames, start + rng.randint(1, 60))
            anchors.append((start, end))
            position = end if rng.random() < 0.8 else max(0, end - rng.randint(0, 20))
        window = rng.choice([48, 48, 10, 3])
        min_duration = rng.choice([6, 6, 1, 20])
        placed = _place_word_boundaries(scores[:, 0], scores[:, 1], anchors, window, 0.05, min_duration)
        cases.append(
            {
                "starts": scores[:, 0].tolist(),
                "ends": scores[:, 1].tolist(),
                "anchors": anchors,
                "window": window,
                "min_duration": min_duration,
                "placed": None if placed is None else [list(p) for p in placed],
            }
        )
    return cases


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--refdata", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    texts = []
    for root in args.refdata:
        for meta_path in sorted(pathlib.Path(root).glob("*/meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            texts.append((meta.get("alignment", {}).get("text") or meta["text"], meta["language"]))
    vocabulary = processor.tokenizer.convert_ids_to_tokens(list(range(len(processor.tokenizer))))
    pieces = [processor.tokenizer.convert_tokens_to_string([piece]) for piece in vocabulary]
    texts += [(piece, "en") for piece in pieces] + [(piece, "zh") for piece in pieces]
    texts += EDGE_CASES
    strings = random_strings(1, 3000)
    texts += [(s, None) for s in strings] + [(s, "ja") for s in strings[:500]]

    words = alignment_words(processor, texts)
    (out / "alignment_words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    normalizers = normalizer_cases(processor, strings + [text for text, _ in EDGE_CASES])
    (out / "normalizers.json").write_text(json.dumps(normalizers, ensure_ascii=False), encoding="utf-8")
    cases = aligner_cases(1, 400)
    (out / "aligner_cases.json").write_text(json.dumps(cases), encoding="utf-8")
    placements = boundary_cases(1, 400)
    (out / "boundary_cases.json").write_text(json.dumps(placements), encoding="utf-8")
    print(f"{sum(c['placed'] is None for c in placements)} of {len(placements)} placements impossible")
    print(
        f"{len(words)} texts, {len(normalizers['code_points'])} code points that change, "
        f"{len(normalizers['strings'])} strings, {len(cases)} aligner cases"
    )


if __name__ == "__main__":
    main()
