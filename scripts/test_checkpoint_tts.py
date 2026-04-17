#!/usr/bin/env python3
"""Synthesize a wav file from a fine-tuned Indic-TTS FastPitch checkpoint."""

import argparse
from pathlib import Path

from TTS.utils.synthesizer import Synthesizer


DEFAULT_RUN_DIR = (
    "/home/samir/Samir_Works/Indic-TTS/output/ne_processed_audio_fastpitch/"
    "ne_fastpitch_processed_audio_all_None-April-09-2026_03+38PM-ad2461c"
)
DEFAULT_VOCODER_DIR = "/home/samir/Samir_Works/Indic-TTS/checkpoints/hi/hifigan"


def parse_args():
    parser = argparse.ArgumentParser(description="Test a fine-tuned Indic-TTS checkpoint with text.")
    parser.add_argument("--run_dir", default=DEFAULT_RUN_DIR, help="Fine-tuning output folder.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Checkpoint path, or one of: 'best', 'latest'. "
            "Defaults to best_model.pth if present, otherwise the latest checkpoint_*.pth."
        ),
    )
    parser.add_argument("--text", required=True, help="Text to synthesize.")
    parser.add_argument("--out_path", default="ne_test.wav", help="Output wav path.")
    parser.add_argument("--speaker_name", default="processed_audio", help="Speaker name from speakers.pth.")
    parser.add_argument("--vocoder_dir", default=DEFAULT_VOCODER_DIR, help="HiFiGAN vocoder folder.")
    parser.add_argument("--use_cuda", action="store_true", help="Use CUDA for inference.")
    return parser.parse_args()


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted(run_dir.glob("checkpoint_*.pth"))
    if checkpoints:
        return max(checkpoints, key=lambda path: path.stat().st_mtime)

    raise FileNotFoundError(f"No checkpoint_*.pth found in {run_dir}")


def pick_checkpoint(run_dir: Path, checkpoint_arg: str | None) -> Path:
    if checkpoint_arg:
        checkpoint_arg = checkpoint_arg.strip()
        lowered = checkpoint_arg.lower()
        if lowered == "latest":
            return _latest_checkpoint(run_dir)
        if lowered == "best":
            checkpoint_arg = None
        else:
            checkpoint = Path(checkpoint_arg).expanduser().resolve()
            if checkpoint.exists():
                return checkpoint

            try:
                latest = _latest_checkpoint(run_dir)
                raise FileNotFoundError(
                    f"{checkpoint} does not exist. Latest available checkpoint is {latest}. "
                    "You can also pass --checkpoint latest."
                )
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"{checkpoint} does not exist and no checkpoint_*.pth was found in {run_dir}."
                )

    best_model = run_dir / "best_model.pth"
    if best_model.exists():
        return best_model

    return _latest_checkpoint(run_dir)


def main():
    args = parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    checkpoint = pick_checkpoint(run_dir, args.checkpoint)
    config = run_dir / "config.json"
    speakers = run_dir / "speakers.pth"
    vocoder_dir = Path(args.vocoder_dir).expanduser().resolve()
    vocoder_checkpoint = vocoder_dir / "best_model.pth"
    vocoder_config = vocoder_dir / "config.json"
    out_path = Path(args.out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for path in [checkpoint, config, speakers, vocoder_checkpoint, vocoder_config]:
        if not path.exists():
            raise FileNotFoundError(path)

    print(f"Using TTS checkpoint: {checkpoint}")
    print(f"Using TTS config:     {config}")
    print(f"Using speakers file:  {speakers}")
    print(f"Using vocoder:        {vocoder_checkpoint}")
    print(f"Saving wav to:        {out_path}")

    synthesizer = Synthesizer(
        tts_checkpoint=str(checkpoint),
        tts_config_path=str(config),
        tts_speakers_file=str(speakers),
        tts_languages_file=None,
        vocoder_checkpoint=str(vocoder_checkpoint),
        vocoder_config=str(vocoder_config),
        encoder_checkpoint="",
        encoder_config="",
        use_cuda=args.use_cuda,
    )

    wav = synthesizer.tts(text=args.text, speaker_name=args.speaker_name)
    synthesizer.save_wav(wav, str(out_path))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
