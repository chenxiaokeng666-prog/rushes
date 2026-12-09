#!/usr/bin/env python3
"""Generate the CC0 sample take used by the tests, the quickstart and the demo.

Everything in it is synthetic and made by this script, so it can be dedicated to the public domain (CC0-1.0):
  - speech: Kokoro-82M (Apache-2.0 weights) stock voice via kokoro-onnx (MIT), reading the SCRIPT below, with
    deliberate retakes, filler, editor talk and long pauses for the pipeline to remove;
  - picture: ffmpeg lavfi sources (gradient, moving shape, timer).
No person is depicted or imitated.

  python scripts/make_sample_take.py OUT_DIR --model kokoro-v1.0.onnx --voices voices-v1.0.bin [--voice am_michael]

Model files: https://github.com/thewh1teagle/kokoro-onnx/releases (kokoro-v1.0.onnx, voices-v1.0.bin).
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 24000
# (text, pause after in seconds). Retakes, filler and editor talk are intentional.
SCRIPT = [
    ("Welcome to this short sample take.", 1.4),
    ("Today I want to show you how a raw recording becomes a finished video.", 0.5),
    ("The first thing you need to know is that", 1.9),
    ("The first thing you need to know is that every cut lands on a word boundary.", 0.6),
    ("Um.", 1.8),
    ("Long silences are tightened, so the pacing feels natural instead of rushed.", 2.2),
    ("Oops, let me say that again.", 0.9),
    ("Long silences are tightened, so the pacing stays natural.", 0.7),
    ("Captions come from the same words, and the audio is levelled to a loudness target.", 1.2),
    ("Then the master goes through quality gates before anything is published.", 1.0),
    ("That is the whole idea. Thanks for watching.", 1.5),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--voice", default="am_michael")
    ap.add_argument("--size", default="640x360")
    a = ap.parse_args()
    from kokoro_onnx import Kokoro

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = Kokoro(a.model, a.voices)
    parts = [np.zeros(int(SR * 0.8), np.float32)]
    for text, pause in SCRIPT:
        s, sr = k.create(text, voice=a.voice, speed=1.0, lang="en-us")
        assert sr == SR, sr
        parts += [s.astype(np.float32), np.zeros(int(SR * pause), np.float32)]
    voice = np.concatenate(parts)
    rng = np.random.default_rng(7)
    voice = voice * 0.5 + rng.normal(0, 0.0015, len(voice)).astype(np.float32)   # quiet room tone, like a real mic
    wav = out / "voice.tmp.wav"
    sf.write(wav, voice, SR)
    dur = len(voice) / SR
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"gradients=s={a.size}:c0=0x1d2b3a:c1=0x3a2a4a:d={dur:.2f}:speed=0.01:r=30",
                    "-f", "lavfi", "-i", f"color=c=0xf2c14e:s=80x80:d={dur:.2f}:r=30", "-i", str(wav), "-filter_complex",
                    "[0:v][1:v]overlay=x='(W-w)/2+200*sin(t/3)':y='(H-h)/2+60*cos(t/2)',"
                    "drawtext=text='%{pts\\:hms}':x=20:y=20:fontsize=24:fontcolor=white@0.8,format=yuv420p[v]",
                    "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-g", "60",
                    "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-t", f"{dur:.2f}", str(out / "take.mp4")], check=True)
    wav.unlink()
    print(out / "take.mp4", f"{dur:.1f}s")


if __name__ == "__main__":
    main()
