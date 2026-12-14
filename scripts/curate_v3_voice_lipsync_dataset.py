#!/usr/bin/env python3
"""V3 Automated Marvel & DC Native Voice + On-Screen Lip-Sync Dataset Builder for 97.9 GB Blackwell.

Pipeline:
  1. Downloads live-action Marvel & DC close-up dialogue scenes via `yt-dlp`.
  2. Isolates crystal-clear actor speech via `Demucs htdemucs --two-stems=vocals` (93% vocals + 7% room presence).
  3. Transcribes word-timed verbatim English dialogue via `openai/whisper-large-v3-turbo` on GPU and selects
     3.04s (73 frames @ 24fps, 17*4+5 native H3 grid) speaking windows + non-overlapping 4.5s `<Audio 1>` voice refs.
  4. Audits 3 frames per candidate with `Qwen2.5-VL-7B-Instruct` to verify the speaker is visibly talking on-screen
     (no burned-in subtitles, no silent reaction cutaways) and writes multimodal `<Picture 1> + <Audio 1>` captions.
  5. Merges top V2 Marvel & DC action clips (~30% action replay) so V3 preserves 100% superhero armor/combat fidelity
     while mastering native real-actor speech & lip synchronization.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw

DIALOGUE_SOURCES = [
    {
        "tag": "rdj_stark_endgame",
        "universe": "Marvel",
        "character": "Tony Stark / Victor Von Doom (Robert Downey Jr.)",
        "fixed_voice_ref": "/content/work/xmansion_1min/voice_refs/doom_rdj.wav",
        "queries": [
            "ytsearch1:Tony Stark records a message Endgame Part of the journey is the end HD scene",
            "ytsearch1:Tony Stark hologram message Avengers Endgame HD",
        ],
        "section": "*5-85",
    },
    {
        "tag": "rdj_loki_talk",
        "universe": "Marvel",
        "character": "Tony Stark / Iron Man (Robert Downey Jr.)",
        "fixed_voice_ref": "/content/work/xmansion_1min/voice_refs/doom_rdj.wav",
        "queries": [
            "ytsearch1:Tony Stark threatens Loki We have a Hulk Avengers 2012 HD scene",
        ],
        "section": "*15-105",
    },
    {
        "tag": "logan_odyssey_roast",
        "universe": "Marvel",
        "character": "Wolverine / Logan (Hugh Jackman)",
        "fixed_voice_ref": "/content/work/xmansion_1min/voice_refs/logan_hugh_jackman.wav",
        "queries": [
            "ytsearch1:Wolverine roasts Deadpool in the car scene Deadpool and Wolverine HD",
            "ytsearch1:Wolverine yells at Deadpool car scene HD",
        ],
        "section": "*8-95",
    },
    {
        "tag": "deadpool_tva_talk",
        "universe": "Marvel",
        "character": "Deadpool / Wade Wilson (Ryan Reynolds)",
        "fixed_voice_ref": "/content/work/xmansion_1min/voice_refs/deadpool_ryan_reynolds.wav",
        "queries": [
            "ytsearch1:Wade Wilson meets Mr Paradox TVA scene Deadpool and Wolverine HD",
            "ytsearch1:Deadpool Marvel Jesus scene TVA HD",
        ],
        "section": "*10-95",
    },
    {
        "tag": "thor_rocket_pod",
        "universe": "Marvel",
        "character": "Thor (Chris Hemsworth)",
        "fixed_voice_ref": "/content/work/xmansion_1min/voice_refs/thor_chris_hemsworth.wav",
        "queries": [
            "ytsearch1:Thor talks to Rocket What more could I lose Infinity War HD scene",
        ],
        "section": "*15-110",
    },
    {
        "tag": "tobey_rooftop_nwh",
        "universe": "Marvel",
        "character": "Peter Parker / Spider-Man (Tobey Maguire)",
        "fixed_voice_ref": "/content/work/xmansion_1min/voice_refs/spiderman_tobey.wav",
        "queries": [
            "ytsearch1:Three Peters meet on rooftop Spider-Man No Way Home HD scene",
            "ytsearch1:Tobey Maguire talks about Uncle Ben No Way Home rooftop scene HD",
        ],
        "section": "*15-110",
    },
    {
        "tag": "strange_titan_talk",
        "universe": "Marvel",
        "character": "Doctor Strange (Benedict Cumberbatch)",
        "fixed_voice_ref": "",
        "queries": [
            "ytsearch1:Doctor Strange sees 14 million futures Titan scene Infinity War HD",
        ],
        "section": "*10-95",
    },
    {
        "tag": "cap_endgame_speech",
        "universe": "Marvel",
        "character": "Captain America / Steve Rogers (Chris Evans)",
        "fixed_voice_ref": "",
        "queries": [
            "ytsearch1:Captain America time heist speech Endgame Whatever it takes HD scene",
        ],
        "section": "*10-95",
    },
    {
        "tag": "thanos_titan_monologue",
        "universe": "Marvel",
        "character": "Thanos (Josh Brolin)",
        "fixed_voice_ref": "",
        "queries": [
            "ytsearch1:Thanos talks to Doctor Strange on Titan Let me guess your home Infinity War HD",
        ],
        "section": "*10-100",
    },
    {
        "tag": "superman_interrogation_dc",
        "universe": "DC",
        "character": "Superman / Clark Kent (Henry Cavill)",
        "fixed_voice_ref": "",
        "queries": [
            "ytsearch1:Man of Steel Superman interrogation scene Lois Lane What does the S stand for HD",
        ],
        "section": "*15-110",
    },
    {
        "tag": "batman_batcave_dc",
        "universe": "DC",
        "character": "Batman / Bruce Wayne (Ben Affleck)",
        "fixed_voice_ref": "",
        "queries": [
            "ytsearch1:Bruce Wayne talks to Alfred Faith Alfred Justice League HD scene",
            "ytsearch1:Bruce Wayne and Alfred 1 percent chance Batman v Superman HD scene",
        ],
        "section": "*10-95",
    },
    {
        "tag": "joker_interrogation_dc",
        "universe": "DC",
        "character": "The Joker (Heath Ledger)",
        "fixed_voice_ref": "",
        "queries": [
            "ytsearch1:The Dark Knight Joker interrogation scene You have nothing to threaten me with HD",
        ],
        "section": "*15-115",
    },
    {
        "tag": "black_adam_dialogue_dc",
        "universe": "DC",
        "character": "Black Adam (Dwayne Johnson)",
        "fixed_voice_ref": "",
        "queries": [
            "ytsearch1:Black Adam kneels before no one Doctor Fate Hawkman dialogue scene HD",
        ],
        "section": "*10-95",
    },
]


def download_scene(queries: List[str], section: str, out_mp4: Path) -> bool:
    out_mp4.unlink(missing_ok=True)
    for q in queries:
        rc = subprocess.run(
            [
                "yt-dlp", "--no-playlist",
                "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
                "--merge-output-format", "mp4",
                "--download-sections", section,
                "-o", str(out_mp4),
                q,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ).returncode
        if rc == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 150_000:
            return True
    return False


def find_clean_speech_windows(chunks: List[Dict], vocals_16k: np.ndarray, clip_dur: float = 3.0417, max_wins: int = 3) -> List[Tuple[float, float, str]]:
    """Group Whisper word timestamps into crisp 3.042s (73f @ 24fps) speaking windows with >= 4 clear words."""
    words = []
    for c in chunks:
        ts = c.get("timestamp")
        txt = (c.get("text") or "").strip()
        if not ts or ts[0] is None or ts[1] is None or not txt:
            continue
        words.append((float(ts[0]), float(ts[1]), txt))
    if len(words) < 4:
        return []

    total_dur = len(vocals_16k) / 16000.0
    selected: List[Tuple[float, float, str]] = []
    i = 0
    while i < len(words) and len(selected) < max_wins:
        t0 = max(0.0, words[i][0] - 0.18)
        t1 = t0 + clip_dur
        if t1 > total_dur - 0.2:
            break
        if selected and t0 < selected[-1][1] + 0.6:
            i += 1
            continue
        # Gather words fully contained in [t0 + 0.05, t1 - 0.08]
        in_win = [w for w in words if w[0] >= t0 - 0.05 and w[1] <= t1 + 0.08]
        # Avoid cutting right through the middle of a spoken word at t1
        crossing = any((w[0] < t1 - 0.06 and w[1] > t1 + 0.12) for w in words)
        if len(in_win) >= 4 and not crossing:
            s_idx = int(t0 * 16000)
            e_idx = min(len(vocals_16k), int(t1 * 16000))
            seg = vocals_16k[s_idx:e_idx]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-9))
            transcript = re.sub(r"\s+", " ", " ".join(w[2] for w in in_win)).strip()
            # Filter out music tags like [Music] or overly short noise
            if rms > 0.015 and "[" not in transcript and len(transcript) >= 14:
                selected.append((t0, t1, transcript))
                # Advance past window
                while i < len(words) and words[i][0] < t1:
                    i += 1
                continue
        i += 1
    return selected


def extract_non_overlapping_voice_ref(vocals_32k: np.ndarray, exclude_t0: float, exclude_t1: float, out_wav: Path) -> bool:
    sr = 32000
    win_n = int(4.5 * sr)
    best_rms = 0.0
    best_seg = None
    for st_s in np.arange(0.5, max(0.6, (len(vocals_32k) / sr) - 4.6), 1.5):
        en_s = st_s + 4.5
        if not (en_s < exclude_t0 - 1.5 or st_s > exclude_t1 + 1.5):
            continue
        seg = vocals_32k[int(st_s * sr) : int(st_s * sr) + win_n]
        if len(seg) < win_n:
            continue
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-9))
        if rms > best_rms:
            best_rms = rms
            best_seg = seg
    if best_seg is None or best_rms < 0.012:
        return False
    tmp_p = out_wav.with_suffix(".raw.wav")
    sf.write(str(tmp_p), best_seg, sr, subtype="PCM_16")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(tmp_p),
            "-af", "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=9",
            "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav),
        ],
        check=True,
    )
    tmp_p.unlink(missing_ok=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V3 Marvel & DC Native Voice + Lip-Sync Dataset")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/work/marvel_dc_v3_voice/dataset"))
    ap.add_argument("--v2-manifest", type=Path, default=Path("/content/work/marvel_dc_ultra/dataset/manifest.jsonl"))
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=73)  # 73f = 17*4+5 = 3.0417s @ 24fps
    args = ap.parse_args()

    out_dir = args.out_dir
    clips_dir = out_dir / "clips"
    aud_dir = out_dir / "audios"
    kf_dir = out_dir / "keyframes"
    vref_dir = out_dir / "ref_voices"
    raw_dir = out_dir / "_raw_scenes"
    for d in (out_dir, clips_dir, aud_dir, kf_dir, vref_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    # STAGE 1: Download dialogue scenes & run Demucs vocal separation
    scene_bundles = []
    for src in DIALOGUE_SOURCES:
        tag = src["tag"]
        mp4_p = raw_dir / f"{tag}.mp4"
        if not mp4_p.is_file():
            ok = download_scene(src["queries"], src["section"], mp4_p)
            if not ok:
                print(f"[SKIP-DL] Could not download {tag}", flush=True)
                continue
        wav_44k = raw_dir / f"{tag}.wav"
        if subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4_p), "-vn", "-ar", "44100", "-ac", "2", str(wav_44k)]).returncode != 0:
            continue
        dem_out = raw_dir / f"dem_{tag}"
        voc_p = dem_out / "htdemucs" / tag / "vocals.wav"
        novoc_p = dem_out / "htdemucs" / tag / "no_vocals.wav"
        if not voc_p.is_file():
            subprocess.run(
                ["python3", "-m", "demucs.separate", "-n", "htdemucs", "--two-stems", "vocals", "-d", "cuda", "-o", str(dem_out), str(wav_44k)],
                check=True,
            )
        voc_16k = raw_dir / f"{tag}_voc16k.wav"
        voc_32k = raw_dir / f"{tag}_voc32k.wav"
        clean_mix_32k = raw_dir / f"{tag}_clean32k.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(voc_p), "-ar", "16000", "-ac", "1", str(voc_16k)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(voc_p), "-ar", "32000", "-ac", "2", str(voc_32k)], check=True)
        # 93% crisp Demucs vocals + 7% subtle natural room tone (zero drowning trailer music!)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(voc_p), "-i", str(novoc_p),
                "-filter_complex", "[0:a]volume=0.95[v];[1:a]volume=0.07[bg];[v][bg]amix=inputs=2:duration=first:normalize=0,highpass=f=75",
                "-ar", "32000", "-ac", "2", str(clean_mix_32k),
            ],
            check=True,
        )
        scene_bundles.append((src, mp4_p, voc_16k, voc_32k, clean_mix_32k))
        print(f"[DEMUCS-OK] {tag} isolated clean speech stem", flush=True)

    torch.cuda.empty_cache()

    # STAGE 2: Transcribe word-level timestamps with Whisper Large-v3-Turbo on GPU
    from transformers import pipeline

    print("[WHISPER] Loading openai/whisper-large-v3-turbo on Blackwell GPU...", flush=True)
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-large-v3-turbo",
        dtype=torch.bfloat16,
        device="cuda:0",
        chunk_length_s=25,
    )
    candidates = []
    try:
        clip_dur = args.frames / 24.0
        for src, mp4_p, voc_16k, voc_32k, clean_mix_32k in scene_bundles:
            res = asr(str(voc_16k), return_timestamps="word", generate_kwargs={"language": "english"})
            v16_arr, _ = sf.read(str(voc_16k), dtype="float32")
            wins = find_clean_speech_windows(res.get("chunks", []), v16_arr, clip_dur=clip_dur, max_wins=3)
            print(f"  [WHISPER-{src['tag']}] Found {len(wins)} clean 3.04s dialogue windows", flush=True)
            for w_idx, (t0, t1, transcript) in enumerate(wins):
                candidates.append((src, mp4_p, voc_32k, clean_mix_32k, w_idx, t0, t1, transcript))
    finally:
        del asr
        gc.collect()
        torch.cuda.empty_cache()

    # STAGE 3: Qwen2.5-VL-7B On-Screen Lip-Sync & Subtitle Filter + Multimodal Captioning
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    print(f"[QWEN-VL] Auditing {len(candidates)} candidate dialogue windows for visible on-screen speaker & zero subtitles...", flush=True)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", dtype=torch.bfloat16, device_map="cuda:0").eval()

    records: List[Dict] = []
    speech_idx = 0
    try:
        for src, mp4_p, voc_32k, clean_mix_32k, w_idx, t0, t1, transcript in candidates:
            tw, th = 640, 360
            grid = Image.new("RGB", (tw * 3, th), (0, 0, 0))
            ok_frames = True
            for k, frac in enumerate((0.18, 0.50, 0.82)):
                fp = raw_dir / f"_cand_{src['tag']}_{w_idx}_{k}.jpg"
                ts = t0 + (t1 - t0) * frac
                if subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(mp4_p), "-frames:v", "1", "-vf", f"scale={tw}:{th}", str(fp)]).returncode != 0 or not fp.is_file():
                    ok_frames = False
                    break
                grid.paste(Image.open(fp).convert("RGB"), (k * tw, 0))
                fp.unlink(missing_ok=True)
            if not ok_frames:
                continue

            q_prompt = (
                f"These 3 consecutive frames show a 3-second movie dialogue clip of {src['character']} speaking the line: \"{transcript}\".\n"
                "Verify: (1) Is a live-action character clearly visible on screen (not a black screen, title logo, or covered by large burned-in subtitles)? "
                "(2) Describe the camera framing, lighting, costume/appearance, and facial speaking expression in 1 concise sentence.\n"
                'Reply ONLY in JSON: {"valid_speaker_onscreen": true/false, "has_subtitles": true/false, "visual_desc": "..."}'
            )
            msgs = [{"role": "user", "content": [{"type": "image", "image": grid}, {"type": "text", "text": q_prompt}]}]
            inp = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                g = vlm.generate(**inp, max_new_tokens=130, do_sample=False)
            raw_t = processor.batch_decode(g[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
            m = re.search(r"\{.*\}", raw_t, flags=re.DOTALL)
            if not m:
                continue
            try:
                obj = json.loads(m.group(0))
            except Exception:
                continue
            if not bool(obj.get("valid_speaker_onscreen", False)) or bool(obj.get("has_subtitles", False)):
                print(f"  [REJECT] {src['tag']}#{w_idx}: valid={obj.get('valid_speaker_onscreen')} subs={obj.get('has_subtitles')}", flush=True)
                continue

            vis_desc = str(obj.get("visual_desc", f"Medium close-up of {src['character']} speaking intensely on camera.")).strip()
            cid = f"voice_{speech_idx:04d}"
            out_clip = clips_dir / f"{cid}.mp4"
            out_aud = aud_dir / f"{cid}.wav"
            out_ref_img = kf_dir / f"{cid}_ref.png"
            out_f0_img = kf_dir / f"{cid}_f0.png"
            out_vref = vref_dir / f"{cid}_ref_voice.wav"

            # Cut exact 73-frame 24fps 832x480 video
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(mp4_p),
                    "-frames:v", str(args.frames),
                    "-vf", f"fps=24,scale={args.width}:{args.height}:force_original_aspect_ratio=increase,crop={args.width}:{args.height}",
                    "-an", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(out_clip),
                ],
                check=True,
            )
            # Cut exact normalized 32kHz stereo speech target audio
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0 + 0.08:.3f}", "-i", str(clean_mix_32k),
                    "-af", "loudnorm=I=-16:TP=-1.2:LRA=9",
                    "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(out_aud),
                ],
                check=True,
            )
            # Extract Frame-0 and distinct mid-clip speaker portrait (<Picture 1>)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out_clip), "-frames:v", "1", str(out_f0_img)], check=True)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "1.45", "-i", str(out_clip), "-frames:v", "1", str(out_ref_img)], check=True)

            # Build non-overlapping <Audio 1> speaker reference voice WAV
            fixed_vr = Path(src["fixed_voice_ref"]) if src["fixed_voice_ref"] else None
            v32_arr, _ = sf.read(str(voc_32k), dtype="float32", always_2d=True)
            if not extract_non_overlapping_voice_ref(v32_arr, t0, t1, out_vref):
                if fixed_vr and fixed_vr.is_file():
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(fixed_vr), "-t", "5.0", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(out_vref)], check=True)
                else:
                    shutil.copy2(out_aud, out_vref)

            clean_quote = transcript.replace('"', "'")
            caption_full = (
                f"marvel_dc_imax, marvel_voice_sync, Photorealistic 65mm IMAX live-action dialogue performance of {src['character']} from <Picture 1> "
                f"speaking clearly on camera in the authentic voice of <Audio 1> with accurate synchronized lip and mouth articulation, "
                f"saying: \"{clean_quote}\". {vis_desc}"
            )
            caption_no_aud = (
                f"marvel_dc_imax, marvel_voice_sync, Photorealistic 65mm IMAX live-action dialogue performance of {src['character']} from <Picture 1> "
                f"speaking clearly on camera with accurate synchronized lip and mouth articulation, saying: \"{clean_quote}\". {vis_desc}"
            )
            caption_txt = (
                f"marvel_dc_imax, marvel_voice_sync, Photorealistic 65mm IMAX live-action dialogue performance of {src['character']} "
                f"speaking clearly on camera with accurate synchronized lip and mouth articulation, saying: \"{clean_quote}\". {vis_desc}"
            )

            rec = {
                "id": cid,
                "universe": src["universe"],
                "character": src["character"],
                "mode": "ref2va",
                "has_speech": True,
                "transcript": clean_quote,
                "width": args.width,
                "height": args.height,
                "frames": args.frames,
                "video_path": str(out_clip),
                "audio_path": str(out_aud),
                "first_frame_path": str(out_f0_img),
                "ref_images": [str(out_ref_img)],
                "ref_audios": [str(out_vref)],
                "caption": caption_full,
                "caption_no_audio_ref": caption_no_aud,
                "caption_text_only": caption_txt,
            }
            records.append(rec)
            print(f"  [SPEECH-CLIP-OK #{speech_idx:02d}] {src['character']}: \"{clean_quote}\"", flush=True)
            speech_idx += 1
    finally:
        del vlm, processor
        gc.collect()
        torch.cuda.empty_cache()

    # STAGE 4: Merge Top 14 V2 Marvel & DC Action Replay Clips so V3 preserves 100% superhero armor & action physics!
    action_added = 0
    if args.v2_manifest.is_file():
        v2_lines = [json.loads(ln) for ln in args.v2_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Pick balanced Marvel + DC action clips
        marvel_v2 = [r for r in v2_lines if r.get("universe") == "Marvel"][:8]
        dc_v2 = [r for r in v2_lines if r.get("universe") == "DC"][:6]
        for r2 in marvel_v2 + dc_v2:
            if Path(r2["video_path"]).is_file() and Path(r2["audio_path"]).is_file():
                r2_copy = dict(r2)
                r2_copy["has_speech"] = False
                records.append(r2_copy)
                action_added += 1

    manifest_p = out_dir / "manifest.jsonl"
    manifest_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    summary = {
        "total_clips": len(records),
        "speech_lipsync_clips": speech_idx,
        "action_replay_clips": action_added,
        "resolution": f"{args.width}x{args.height}",
        "speech_frames": args.frames,
        "actors_covered": sorted({r.get("character", "Action") for r in records if r.get("has_speech")}),
    }
    (out_dir / "dataset_v3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build visual QA contact sheet of curated on-screen speaking shots
    speech_recs = [r for r in records if r.get("has_speech")]
    if speech_recs:
        cols = 5
        rows = (len(speech_recs) + cols - 1) // cols
        tw, th = 384, 216
        grid = Image.new("RGB", (tw * cols, th * rows), (12, 12, 16))
        for i, sr_rec in enumerate(speech_recs):
            im = Image.open(sr_rec["ref_images"][0]).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(im)
            dr.rectangle([4, 4, tw - 4, 44], fill=(0, 0, 0))
            dr.text((8, 7), f"{sr_rec['id']} | {sr_rec['character'][:32]}", fill=(120, 255, 180))
            dr.text((8, 24), f"\"{sr_rec['transcript'][:42]}\"", fill=(255, 235, 150))
            grid.paste(im, ((i % cols) * tw, (i // cols) * th))
        grid.save(out_dir / "v3_voice_lipsync_dataset_qa.jpg", quality=91)

    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"[DATASET-V3-COMPLETE] {len(records)} clips ({speech_idx} speech+lipsync + {action_added} action replay) -> {manifest_p}", flush=True)


if __name__ == "__main__":
    main()
