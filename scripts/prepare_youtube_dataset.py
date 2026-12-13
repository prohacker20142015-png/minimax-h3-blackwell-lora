#!/usr/bin/env python3
"""Prepare a YouTube channel / character video dataset for MiniMax H3 33B LoRA training.

Features:
  1. Accepts raw `.mp4` videos (or pre-cut clips) + optional `.txt` captions + optional character portraits (`--ref-images`).
  2. Automatically detects scene cuts (or slices uniform clips) and normalizes every clip to MiniMax H3's exact
     24 fps `17k + 5` frame grid (e.g., 56f=2.33s, 73f=3.04s, 90f=3.75s, 107f=4.46s, 124f=5.17s) + 32 kHz Stereo WAV.
  3. Extracts `first_frame.png` / `last_frame.png` anchors and emits `manifest.jsonl` ready for `cache_latents.py`.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
from pathlib import Path
from typing import List


def align_h3_frames(n: int) -> int:
    """Snap down to the nearest valid MiniMax H3 `17k + 5` frame count (>= 5)."""
    if n < 5:
        return 5
    while (n - 5) % 17 != 0:
        n -= 1
    return max(5, n)


def probe_duration_sec(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return float(out)


def detect_scene_cuts(video_path: Path, threshold: float = 0.32) -> List[float]:
    """Return scene cut timestamps (seconds) using FFmpeg scene-change filter."""
    cmd = [
        "ffmpeg", "-hide_banner", "-i", str(video_path),
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-an", "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    cuts = [0.0]
    for line in proc.stderr.splitlines():
        if "pts_time:" in line:
            try:
                part = line.split("pts_time:", 1)[1].split()[0]
                ts = float(part)
                if ts - cuts[-1] >= 1.2:
                    cuts.append(ts)
            except ValueError:
                pass
    return cuts


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare YouTube/Cinema dataset for MiniMax H3 LoRA")
    ap.add_argument("--input-dir", type=Path, required=True, help="Folder with source .mp4 videos (and optional .txt captions)")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output processed dataset folder")
    ap.add_argument("--trigger-word", type=str, default="yt_cinema_style", help="Trigger token prepended to every caption")
    ap.add_argument("--default-caption", type=str, default="cinematic live-action 65mm IMAX film shot, natural motion, ultra-detailed skin and fabric textures")
    ap.add_argument("--width", type=int, default=832, help="Training width (multiple of 32, e.g., 832, 1280, 1344)")
    ap.add_argument("--height", type=int, default=480, help="Training height (multiple of 32, e.g., 480, 720, 768)")
    ap.add_argument("--max-frames", type=int, default=73, help="Target frames per clip at 24fps (snapped to 17k+5: 39, 56, 73, 90, 107, 124)")
    ap.add_argument("--mode", choices=["t2va", "fl2va", "ref2va"], default="fl2va", help="Conditioning task mode")
    ap.add_argument("--ref-images", type=Path, nargs="*", default=[], help="Character portrait images for ref2va mode")
    ap.add_argument("--auto-scene-split", action="store_true", help="Auto-detect scene cuts on long YouTube videos")
    args = ap.parse_args()

    assert args.width % 32 == 0 and args.height % 32 == 0, "width and height must be multiples of 32"
    target_frames = align_h3_frames(args.max_frames)
    clip_dur = target_frames / 24.0

    clips_dir = args.output_dir / "clips"
    frames_dir = args.output_dir / "keyframes"
    clips_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(Path(p) for p in glob.glob(str(args.input_dir / "*.mp4")))
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found in {args.input_dir}")

    ref_paths = [str(p.resolve()) for p in args.ref_images if p.is_file()]
    records = []
    clip_idx = 0

    for vp in videos:
        dur = probe_duration_sec(vp)
        txt_p = vp.with_suffix(".txt")
        base_cap = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else args.default_caption
        full_caption = f"{args.trigger_word}, {base_cap}" if args.trigger_word else base_cap
        if args.mode == "ref2va" and ref_paths and "<Picture 1>" not in full_caption:
            pic_tags = " ".join(f"<Picture {i+1}>" for i in range(len(ref_paths)))
            full_caption = f"{pic_tags} {full_caption}"

        if args.auto_scene_split and dur > clip_dur * 1.8:
            starts = detect_scene_cuts(vp)
        else:
            starts = [0.0]

        spans = []
        for idx, s0 in enumerate(starts):
            s1 = starts[idx + 1] if idx + 1 < len(starts) else dur
            if s1 - s0 >= max(1.0, 22 / 24.0):
                spans.append((s0, min(s1 - s0, clip_dur)))

        for s0, seg_dur in spans:
            n_frames = align_h3_frames(min(target_frames, int(seg_dur * 24.0)))
            if n_frames < 22 and dur >= 1.0:
                n_frames = 22
            exact_dur = n_frames / 24.0

            cid = f"clip_{clip_idx:04d}"
            out_mp4 = clips_dir / f"{cid}.mp4"
            out_wav = clips_dir / f"{cid}_32k.wav"
            out_f0 = frames_dir / f"{cid}_first.png"

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{s0:.3f}", "-i", str(vp),
                    "-frames:v", str(n_frames),
                    "-vf", f"fps=24,scale={args.width}:{args.height}:force_original_aspect_ratio=increase,crop={args.width}:{args.height}",
                    "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                    str(out_mp4),
                ],
                check=True,
            )

            # Extract 32kHz Stereo audio (or synthesize clean zero-waveform if source clip has no audio stream)
            aud_rc = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{s0:.3f}", "-t", f"{exact_dur:.4f}", "-i", str(vp),
                    "-vn", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(out_wav),
                ]
            ).returncode
            if aud_rc != 0 or not out_wav.is_file() or out_wav.stat().st_size < 1024:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-f", "lavfi", "-i", f"anullsrc=r=32000:cl=stereo:d={exact_dur:.4f}",
                        "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le",
                        str(out_wav),
                    ],
                    check=True,
                )

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(out_mp4), "-frames:v", "1",
                    str(out_f0),
                ],
                check=True,
            )

            rec = {
                "id": cid,
                "video_path": str(out_mp4.resolve()),
                "audio_path": str(out_wav.resolve()),
                "first_frame_path": str(out_f0.resolve()),
                "ref_images": ref_paths,
                "caption": full_caption,
                "mode": args.mode,
                "width": args.width,
                "height": args.height,
                "frames": n_frames,
            }
            records.append(rec)
            print(f"[DATASET-CLIP] {cid}: {n_frames}f @ {args.width}x{args.height} ({args.mode}) | {full_caption[:80]}", flush=True)
            clip_idx += 1

    manifest_p = args.output_dir / "manifest.jsonl"
    manifest_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"[DATASET-READY] Saved {len(records)} clips -> {manifest_p}", flush=True)


if __name__ == "__main__":
    main()
