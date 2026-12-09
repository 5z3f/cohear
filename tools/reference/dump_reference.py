"""Run the official transformers model on 16 kHz WAV clips and save what cohear is checked against.

For every clip, in <out>/<clip>/:
  meta.json            prompt ids, generated ids, text, language, timings
  waveform.npy         float32 samples as loaded (before dither)
  features.npy         normalized log-mel features (frames, 128), what the encoder gets
  feature_mask.npy     int32 valid-frame mask of the features
  encoder_out.npy      encoder output after the final norm (frames', 768)
With --full, also:
  dither_noise.npy     torch.randn(n) seeded with n, to check the C++ generator
  subsampler.npy       subsampling output (frames', 768)
  layer_XX.npy         output of every encoder block
  projected.npy        encoder output projected to the decoder width (frames', 1024)
  logits.npy           decoder logits of every generated step (steps, 16384)
With --timestamps, also in meta.json "alignment": the word times from the word timestamp head alone (80 ms) and
refined by the word boundary head (10 ms), as align_word_timestamps gives them; and for a clip of one chunk:
  ctc_logits.npy       word timestamp head logits (frames', alignment vocabulary + blank)
  boundary_logits.npy  word boundary head logits (frames, 2: start, end)
  every word with its CTC labels in "alignment"

Run with the venv's interpreter in isolated mode:
  .venv/Scripts/python -I tools/reference/dump_reference.py --model models/cohere-transcribe-2.0-nano --out refdata clip.wav ...
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def save(path: pathlib.Path, tensor) -> None:
    array = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    np.save(path, np.ascontiguousarray(array))


def language_of(clip: str) -> str:
    prefix = clip.split("_")[0]
    return {"cmn": "zh"}.get(prefix, prefix)


def alignment_reference(processor, outputs, inputs, sequences, language, clip_dir) -> dict:
    """the clip's word times from the word timestamp head alone (80 ms) and refined by the word boundary head (10 ms),
    as align_word_timestamps gives them for the generated transcripts; for a clip of one chunk also the heads' logits
    and its words' CTC labels"""
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    logits = outputs.alignment_logits
    mask = inputs["attention_mask"]
    row_texts = processor.decode(sequences, skip_special_tokens=True)
    chunk_index = inputs["audio_chunk_index"] if len(sequences) > 1 else None
    texts = row_texts if chunk_index is not None else row_texts[0]
    refined = processor.align_word_timestamps(texts, logits, mask, language=language, audio_chunk_index=chunk_index)
    ctc_only = processor.align_word_timestamps(
        texts, CohereAsrV2AlignmentLogits(word_timestamp_logits=logits.word_timestamp_logits), mask,
        language=language, audio_chunk_index=chunk_index,
    )
    if chunk_index is not None:
        refined, ctc_only = refined[0], ctc_only[0]

    def times(result):
        return [[c["text"], c["timestamp"][0], c["timestamp"][1]] for c in result["chunks"]]

    out = {
        "chunks": len(sequences),
        "text": row_texts[0] if len(sequences) == 1 else None,
        "ctc": times(ctc_only),
        "ctc_error": ctc_only["alignment_error"],
        "refined": times(refined),
        "refined_error": refined["alignment_error"],
    }
    if len(sequences) == 1:
        save(clip_dir / "ctc_logits.npy", logits.word_timestamp_logits[0].float())
        save(clip_dir / "boundary_logits.npy", logits.word_boundary_logits[0, : int(mask[0].sum())].float())
        words, _, repeats = processor._alignment_targets(row_texts[0], language)
        out["words"] = [[word, word_labels] for word, word_labels in words]
        out["repeats"] = repeats
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--full", action="store_true", help="also save every intermediate tensor")
    parser.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"])
    parser.add_argument("--auto-language", action="store_true", help="detect the language instead of passing it")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--timestamps", action="store_true", help="also save the word timestamp heads and word times")
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float32).eval()

    captured: dict[str, torch.Tensor] = {}
    hooks = []

    def keep(name):
        def hook(_module, _inputs, output):
            captured[name] = output[0] if isinstance(output, tuple) else output

        return hook

    encoder = model.model.encoder
    if args.full:
        hooks.append(encoder.subsampler.register_forward_hook(keep("subsampler")))
        for index, layer in enumerate(encoder.layers):
            hooks.append(layer.register_forward_hook(keep(f"layer_{index:02d}")))
        hooks.append(model.model.multi_modal_projector.register_forward_hook(keep("projected")))
    hooks.append(encoder.out_norm.register_forward_hook(keep("encoder_out")))

    out_root = pathlib.Path(args.out)
    for clip_path in map(pathlib.Path, args.clips):
        audio, rate = sf.read(clip_path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1).astype(np.float32)
        if rate != 16000:
            raise SystemExit(f"{clip_path}: {rate} Hz, the reference dump only takes 16 kHz")
        language = None if args.auto_language else language_of(clip_path.stem)

        captured.clear()
        inputs = processor.apply_transcription_request(
            [audio], language=language, transcript_mode=args.mode, sampling_rate=16000
        )
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs["attention_mask"],
                decoder_input_ids=inputs["decoder_input_ids"],
                output_logits=args.full,
                do_sample=False,
                num_beams=1,
                # with the alignment logits, generate returns its dict anyway (and refuses the flag)
                **({"return_alignment_logits": True} if args.timestamps else {"return_dict_in_generate": True}),
            )
        elapsed = time.perf_counter() - started
        sequences = outputs.sequences
        text = processor.decode(sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]

        clip_dir = out_root / clip_path.stem
        clip_dir.mkdir(parents=True, exist_ok=True)
        save(clip_dir / "waveform.npy", audio)
        save(clip_dir / "features.npy", inputs["input_features"][0])
        save(clip_dir / "feature_mask.npy", inputs["attention_mask"][0].to(torch.int32))
        save(clip_dir / "encoder_out.npy", captured["encoder_out"][0])
        if args.full:
            generator = torch.Generator().manual_seed(len(audio))
            save(clip_dir / "dither_noise.npy", torch.randn(len(audio), generator=generator))
            save(clip_dir / "subsampler.npy", captured["subsampler"][0])
            for name in sorted(k for k in captured if k.startswith("layer_")):
                save(clip_dir / f"{name}.npy", captured[name][0])
            save(clip_dir / "projected.npy", captured["projected"][0])
            save(clip_dir / "logits.npy", torch.stack([step[0] for step in outputs.logits]))

        # every chunk's tokens after its prompt, up to its end token (batched rows are padded after it)
        prompt = inputs["decoder_input_ids"][0].tolist()
        generated = []
        for row in sequences.tolist():
            tokens = row[len(prompt) :]
            generated += tokens[: tokens.index(3)] if 3 in tokens else tokens
        meta = {
            "clip": clip_path.name,
            "samples": len(audio),
            "language": language,
            "mode": args.mode,
            "chunks": [list(c) if c[1] is not None else [c[0], None] for c in inputs["audio_chunk_index"]],
            "prompt_ids": prompt,
            "generated_ids": generated,
            "text": text,
            "generate_seconds": elapsed,
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
        }
        if args.timestamps:
            meta["alignment"] = alignment_reference(processor, outputs, inputs, sequences, language, clip_dir)
        (clip_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{clip_path.stem}: {elapsed:.2f}s  {text}")

    for hook in hooks:
        hook.remove()


if __name__ == "__main__":
    main()
