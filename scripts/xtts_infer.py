#!/usr/bin/env python
"""Standalone XTTS v2 synthesis — run by the ISOLATED xtts venv interpreter.

The worker's XTTSEngine shells out to this script (via /opt/xtts-venv/bin/python)
so coqui-tts's dependency tree stays isolated from the MuseTalk stack. It loads
the pre-downloaded XTTS v2 checkpoint from a local dir (fully offline), conditions
on either a built-in studio speaker or an uploaded reference clip (cloning),
synthesizes, trims to a max duration, resamples to the requested rate and writes
a wav. On success it prints ``DURATION=<seconds>`` to stdout.

Exit codes: 0 ok; 2 bad args / load error; 3 unknown built-in speaker.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

# XTTS generates ~30 s of audio per pass before quality degrades / it truncates.
# Long text (we accept up to 600 chars) is split on sentence boundaries and
# greedily packed into chunks below this character budget, synthesized
# separately and concatenated — keeps prosody intact for long inputs.
_CHUNK_CHARS = 240


def _chunk_text(text: str, limit: int = _CHUNK_CHARS) -> list[str]:
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []
    parts = re.split(r"(?<=[.!?…。])\s+", text)
    chunks: list[str] = []
    cur = ""
    for p in parts:
        if len(cur) + len(p) + 1 <= limit:
            cur = (cur + " " + p).strip()
            continue
        if cur:
            chunks.append(cur)
        cur = p
        while len(cur) > limit:  # a single sentence longer than the budget
            chunks.append(cur[:limit])
            cur = cur[limit:]
    if cur:
        chunks.append(cur)
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser(description="XTTS v2 synthesis")
    ap.add_argument("--text", default="")
    ap.add_argument("--language", default="en")
    ap.add_argument("--out")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--speaker", help="built-in studio speaker name")
    ap.add_argument("--speaker-wav", help="reference clip for voice cloning")
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--list-speakers", action="store_true",
                    help="print available built-in speakers and exit (on-box check)")
    args = ap.parse_args()

    os.environ.setdefault("COQUI_TOS_AGREED", "1")

    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(os.path.join(args.model_dir, "config.json"))
    model = Xtts.init_from_config(config)
    # checkpoint_dir holds model.pth + vocab.json + speakers_xtts.pth. eval=True
    # puts the model in inference mode (the canonical XTTS load).
    model.load_checkpoint(
        config, checkpoint_dir=args.model_dir, eval=True, use_deepspeed=False
    )
    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    model.to(device)

    speakers = getattr(model, "speaker_manager", None)
    speaker_names = sorted(speakers.speakers.keys()) if speakers and speakers.speakers else []

    if args.list_speakers:
        print("SPEAKERS=" + "|".join(speaker_names))
        return 0

    if not args.out:
        print("ERROR: --out is required", file=sys.stderr)
        return 2

    if args.speaker_wav:
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=[args.speaker_wav]
        )
    else:
        spk = speakers.speakers.get(args.speaker) if speakers else None
        if spk is None:
            print(
                f"ERROR: unknown speaker {args.speaker!r}; available: "
                f"{','.join(speaker_names)}",
                file=sys.stderr,
            )
            return 3
        # Unpack positionally (gpt_cond_latent, speaker_embedding) — matches
        # upstream Xtts, which does `speakers[name].values()`; the per-speaker
        # dict's exact key names are NOT a stable public API, the order is.
        gpt_cond_latent, speaker_embedding = spk.values()

    native_sr = 24000  # XTTS synthesizes at 24 kHz

    chunks = _chunk_text(args.text)
    if not chunks:
        print("ERROR: empty text", file=sys.stderr)
        return 2
    gap = torch.zeros(1, int(0.15 * native_sr))  # short pause between chunks
    pieces: list[torch.Tensor] = []
    for i, chunk in enumerate(chunks):
        out = model.inference(
            chunk, args.language, gpt_cond_latent, speaker_embedding,
            temperature=args.temperature,
        )
        w = out["wav"]
        if not torch.is_tensor(w):
            w = torch.tensor(w)
        # to CPU so concatenation with the CPU gap tensor can't device-mismatch.
        w = w.detach().to(torch.float32).flatten().cpu().unsqueeze(0)  # [1, N]
        if i:
            pieces.append(gap)
        pieces.append(w)
    wav = torch.cat(pieces, dim=-1)

    # Trim to the duration cap (bounds the final video length) before resampling.
    max_samples = int(args.max_seconds * native_sr)
    if wav.shape[-1] > max_samples:
        wav = wav[..., :max_samples]

    import torchaudio

    sr = native_sr
    if args.sample_rate != native_sr:
        wav = torchaudio.functional.resample(wav, native_sr, args.sample_rate)
        sr = args.sample_rate

    torchaudio.save(args.out, wav.cpu(), sr)
    print(f"DURATION={wav.shape[-1] / sr:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
