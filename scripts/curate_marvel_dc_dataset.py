#!/usr/bin/env python3
"""Automated Marvel & DC Live-Action Movie Pantheon Dataset Builder + Qwen2.5-VL DoP Auto-Captioner.

Workflow:
  1. Downloads official HD live-action Marvel Studios & DC Studios movie trailers via `yt-dlp`
     (plus any local live-action canonical shots if provided).
  2. Auto-detects active picture crop (`cropdetect`) to strip 2.39:1 black letterbox bars so the LoRA never
     learns black bars, then detects exact continuous camera shots (`scdet` / `showinfo`, zero internal cuts).
  3. Filters out dark fades, white flashes, static text screens, and blurry frames using luma/contrast/motion gates.
  4. Runs `Qwen/Qwen2.5-VL-7B-Instruct` (BF16) on GPU to inspect each candidate shot's middle frame:
       - Rejects studio logos, release-date title cards, credits, and non-superhero civilian filler.
       - Identifies the exact Marvel/DC character(s) & canonical live-action movie costume.
       - Generates a rich 65mm IMAX DoP training caption prefixed with `marvel_dc_imax`.
  5. Balances Marvel & DC shots (~56-64 clips @ 832x480 x 56 frames = 2.33s @ 24fps + 32kHz Stereo WAV),
     renders a visual QA contact sheet (`marvel_dc_dataset_qa_grid.jpg`), writes `manifest.jsonl`, and flushes VRAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Curated official Marvel Studios & DC Studios live-action trailers covering the core superhero pantheon
OFFICIAL_SOURCES: List[Dict[str, str]] = [
    # --- MARVEL LIVE-ACTION PANTHEON ---
    {
        "tag": "marvel_endgame",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=TcMBFSGVi1c",
        "search_fallback": "ytsearch1:Marvel Studios Avengers Endgame Official Trailer HD",
        "roster_hint": "Iron Man Tony Stark, Captain America Steve Rogers, Thor, Thanos, Black Widow, Hawkeye, Ant-Man, Captain Marvel",
    },
    {
        "tag": "marvel_infinity_war",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=6ZfuNTqbHE8",
        "search_fallback": "ytsearch1:Marvel Studios Avengers Infinity War Official Trailer HD",
        "roster_hint": "Iron Man, Doctor Strange, Spider-Man, Thanos, Black Panther, Hulk, Thor, Loki, Scarlet Witch Wanda, Star-Lord",
    },
    {
        "tag": "marvel_no_way_home",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=JfVOs4VSpmA",
        "search_fallback": "ytsearch1:Spider-Man No Way Home Official Trailer HD",
        "roster_hint": "Spider-Man red and blue raised-webbing suit, Doctor Strange orange magical portals, Doc Ock, Green Goblin, Electro",
    },
    {
        "tag": "marvel_deadpool_wolverine",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=73_1biulkYk",
        "search_fallback": "ytsearch1:Deadpool and Wolverine Official Trailer Marvel Studios HD",
        "roster_hint": "Wolverine Hugh Jackman in yellow and blue X-Men armor with six adamantium claws, Deadpool Ryan Reynolds in red suit",
    },
    {
        "tag": "marvel_multiverse_madness",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=aWzlQ2N6qqg",
        "search_fallback": "ytsearch1:Doctor Strange in the Multiverse of Madness Official Trailer HD",
        "roster_hint": "Doctor Strange with red Cloak of Levitation and orange Eldritch spell mandalas, Scarlet Witch Wanda crimson Chaos Magic",
    },
    {
        "tag": "marvel_black_panther",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=xjDjIWPwcPU",
        "search_fallback": "ytsearch1:Marvel Studios Black Panther Official Trailer HD",
        "roster_hint": "Black Panther in sleek black Vibranium armored suit with silver claw accents in Wakanda",
    },
    {
        "tag": "marvel_thor_ragnarok",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=ue80QwXMRHg",
        "search_fallback": "ytsearch1:Thor Ragnarok Official Trailer Marvel Studios HD",
        "roster_hint": "Thor Chris Hemsworth with glowing lightning eyes and Mjolnir hammer, Hulk green gladiator armor, Loki horned helmet, Hela",
    },
    {
        "tag": "marvel_iron_man_civil_war",
        "universe": "Marvel",
        "url": "https://www.youtube.com/watch?v=dKrVegVI0Us",
        "search_fallback": "ytsearch1:Marvel Captain America Civil War Official Trailer 2 HD",
        "roster_hint": "Iron Man Tony Stark metallic red-and-gold armor repulsors, Captain America Steve Rogers Vibranium shield, Winter Soldier, Spider-Man, Scarlet Witch, Black Widow",
    },
    # --- DC LIVE-ACTION PANTHEON ---
    {
        "tag": "dc_man_of_steel",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=T6DJcgm3wNY",
        "search_fallback": "ytsearch1:Man of Steel Official Trailer 3 HD Henry Cavill Superman",
        "roster_hint": "Superman Henry Cavill in blue Kryptonian suit with red cape and S-shield flying supersonically, General Zod",
    },
    {
        "tag": "dc_superman_2025",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=uhUht6vAsMY",
        "search_fallback": "ytsearch1:Superman Official Teaser Trailer DC Studios HD",
        "roster_hint": "Superman in iconic blue Kryptonian suit with red cape and S-shield, supersonic flight, heat vision, Green Lantern, Hawkgirl",
    },
    {
        "tag": "dc_the_batman",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=mqqft2x_Aa4",
        "search_fallback": "ytsearch1:The Batman Main Trailer Warner Bros HD",
        "roster_hint": "Batman in dark tactical armored Batsuit, black cowl and cape, Batmobile flames, Catwoman, rainy Gotham noir lighting",
    },
    {
        "tag": "dc_justice_league",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=vM-Bja2Gy04",
        "search_fallback": "ytsearch1:Zack Snyders Justice League Official Trailer HBO Max HD",
        "roster_hint": "Superman Henry Cavill glowing red heat-vision eyes, Armored Batman Ben Affleck, Wonder Woman Gal Gadot, Aquaman Jason Momoa, The Flash Ezra Miller Speed Force lightning, Cyborg, Darkseid",
    },
    {
        "tag": "dc_black_adam",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=X0tOpBuYasI",
        "search_fallback": "ytsearch1:Black Adam Official Trailer 1 Warner Bros HD",
        "roster_hint": "Black Adam Dwayne Johnson in black suit with glowing golden lightning emblem, Doctor Fate in golden helmet with magical ankhs, Hawkman golden wings",
    },
    {
        "tag": "dc_wonder_woman",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=1Q8fG0TtVAY",
        "search_fallback": "ytsearch1:Wonder Woman Official Trailer Warner Bros HD",
        "roster_hint": "Wonder Woman Gal Gadot in red and gold Amazonian eagle armor deflecting bullets with bracelets, golden Lasso of Truth, sword and shield",
    },
    {
        "tag": "dc_dark_knight_joker",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=kmJLuwP3MbY",
        "search_fallback": "ytsearch1:The Dark Knight 2008 Official Trailer 1080p Batman Joker",
        "roster_hint": "The Joker Heath Ledger in purple coat with white clown face paint and green hair, Batman Christian Bale in dark armored Batsuit",
    },
    {
        "tag": "dc_the_flash_batman",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=hebWYacbdvc",
        "search_fallback": "ytsearch1:The Flash Official Trailer Warner Bros HD Batman Supergirl",
        "roster_hint": "The Flash in crimson suit with golden Speed Force lightning, Batman in black cowl and cape, Supergirl in blue-and-red Kryptonian cape",
    },
    {
        "tag": "dc_aquaman",
        "universe": "DC",
        "url": "https://www.youtube.com/watch?v=WDkg3h8PCVU",
        "search_fallback": "ytsearch1:Aquaman Official Trailer 1 Warner Bros HD",
        "roster_hint": "Aquaman Jason Momoa in gleaming orange-gold and green Atlantean scale armor wielding the golden Trident",
    },
]


def download_source_video(spec: Dict[str, str], dl_dir: Path) -> Optional[Path]:
    out_mp4 = dl_dir / f"{spec['tag']}.mp4"
    if out_mp4.is_file() and out_mp4.stat().st_size > 2_000_000:
        print(f"[DL-CACHED] {out_mp4.name} ({out_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
        return out_mp4

    for target in (spec["url"], spec["search_fallback"]):
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "-f", "bestvideo[height<=1080][height>=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
            "--merge-output-format", "mp4",
            "-o", str(out_mp4),
            target,
        ]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True).returncode
        if rc == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 1_500_000:
            print(f"[DL-OK] {out_mp4.name} ({out_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
            return out_mp4
    print(f"[DL-WARN] Could not fetch {spec['tag']}", flush=True)
    return None


def probe_video_info(vp: Path) -> Tuple[int, int, float]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "json", str(vp),
        ],
        text=True,
    )
    d = json.loads(out)
    st = d["streams"][0]
    return int(st["width"]), int(st["height"]), float(d["format"]["duration"])


def detect_active_crop(vp: Path, dur: float, vw: int, vh: int) -> Tuple[int, int, int, int]:
    """Detect persistent letterbox black bars across the middle 60% of the trailer."""
    ss = max(2.0, dur * 0.20)
    span = min(35.0, max(5.0, dur * 0.55))
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-ss", f"{ss:.2f}", "-t", f"{span:.2f}", "-i", str(vp),
            "-vf", "fps=2,cropdetect=24:2:0", "-an", "-f", "null", "-",
        ],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
    )
    crops = []
    for m in re.finditer(r"crop=(\d+):(\d+):(\d+):(\d+)", proc.stderr):
        cw, ch, cx, cy = (int(m.group(i)) for i in range(1, 5))
        if cw >= int(vw * 0.75) and ch >= int(vh * 0.55):
            crops.append((cw, ch, cx, cy))
    if not crops:
        return vw, vh, 0, 0
    # Pick 75th-percentile height so dark night scenes don't over-crop
    crops.sort(key=lambda c: c[1])
    return crops[int(len(crops) * 0.75)]


def detect_continuous_shots(vp: Path, dur: float, min_dur: float = 2.55, scene_thresh: float = 0.25) -> List[Tuple[float, float]]:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", str(vp),
            "-vf", f"select='gt(scene,{scene_thresh})',showinfo",
            "-an", "-f", "null", "-",
        ],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
    )
    cuts = [0.0]
    for line in proc.stderr.splitlines():
        if "pts_time:" in line:
            try:
                ts = float(line.split("pts_time:", 1)[1].split()[0])
                if ts > cuts[-1] + 0.08:
                    cuts.append(ts)
            except ValueError:
                pass
    cuts.append(dur)

    # Skip first 4s (MPAA green band / studio rating) and last 14s (release date / title card / credits)
    t_min = 4.0 if dur > 25.0 else 0.0
    t_max = (dur - 14.0) if dur > 35.0 else dur

    valid_spans: List[Tuple[float, float]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        s0 = max(a + 0.12, t_min)
        s1 = min(b - 0.12, t_max)
        if s1 - s0 >= min_dur:
            valid_spans.append((s0, s1))
    return valid_spans


def extract_and_score_candidate(
    vp: Path,
    s0: float,
    n_frames: int,
    crop_box: Tuple[int, int, int, int],
    width: int,
    height: int,
    out_mp4: Path,
    out_wav: Path,
    out_f0: Path,
    out_fmid: Path,
) -> Optional[Dict[str, float]]:
    cw, ch, cx, cy = crop_box
    exact_dur = n_frames / 24.0
    vf = (
        f"crop={cw}:{ch}:{cx}:{cy},"
        f"fps=24,"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{s0:.3f}", "-i", str(vp),
            "-frames:v", str(n_frames),
            "-vf", vf,
            "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        check=True,
    )

    # Decode quick 160x90 grayscale frames to verify zero internal flash/cut, healthy brightness, contrast & motion
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(out_mp4),
            "-vf", "scale=160:90,format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 90, 160).astype(np.float32)
    if len(frames) < n_frames:
        return None

    luma_per_f = frames.mean(axis=(1, 2))
    mean_luma = float(luma_per_f.mean())
    min_luma = float(luma_per_f.min())
    contrast = float(frames.std())

    diffs = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2))
    mean_motion = float(diffs.mean())
    max_jump = float(diffs.max())

    # Reject fade-to-black, low-contrast fog/cards, dead-static frames, or missed hard cuts (max_jump > 44)
    if mean_luma < 24.0 or mean_luma > 228.0 or min_luma < 9.0:
        return None
    if contrast < 30.0:
        return None
    if mean_motion < 2.2 or max_jump > 44.0:
        return None

    # Spatial edge sharpness
    gx = np.abs(frames[:, :, 1:] - frames[:, :, :-1]).mean()
    gy = np.abs(frames[:, 1:, :] - frames[:, :-1, :]).mean()
    sharpness = float(gx + gy)
    if sharpness < 7.5:
        return None

    # Extract 32kHz Stereo WAV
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

    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out_mp4), "-frames:v", "1", str(out_f0)], check=True)
    mid_t = exact_dur * 0.5
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{mid_t:.3f}", "-i", str(out_mp4), "-frames:v", "1", str(out_fmid)],
        check=True,
    )

    quality_score = sharpness * 1.4 + min(mean_motion, 16.0) * 1.2 + min(contrast, 75.0) * 0.35
    return {
        "luma": round(mean_luma, 1),
        "contrast": round(contrast, 1),
        "motion": round(mean_motion, 2),
        "sharpness": round(sharpness, 2),
        "score": round(quality_score, 2),
    }


def vlm_audit_and_caption_candidates(candidates: List[Dict], trigger_word: str) -> List[Dict]:
    """Use Qwen2.5-VL-7B-Instruct (BF16) on GPU to reject text/logos and write canonical Marvel/DC DoP captions."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    print(f"[QWEN2.5-VL] Loading Qwen/Qwen2.5-VL-7B-Instruct BF16 to inspect {len(candidates)} candidate shots...", flush=True)
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    vlm.eval()

    approved: List[Dict] = []
    try:
        for idx, cand in enumerate(candidates, 1):
            pil_im = Image.open(cand["mid_frame_path"]).convert("RGB")
            sys_prompt = (
                "You are a senior Hollywood Marvel & DC VFX dataset curator. Inspect this movie frame carefully. "
                "Reply STRICTLY as a single-line JSON object with keys: "
                "\"keep\" (boolean: true ONLY if this is a clean, clear live-action cinematic superhero/villain/action shot with NO big title text, NO studio logo, NO release date card, NO blurry transition), "
                "\"characters\" (list of exact canonical character names visible, e.g. [\"Iron Man\"], [\"Spider-Man\"], [\"Wolverine\"], [\"Deadpool\"], [\"Doctor Strange\"], [\"Scarlet Witch\"], [\"Thor\"], [\"Captain America\"], [\"Hulk\"], [\"Thanos\"], [\"Black Panther\"], [\"Doctor Doom\"], [\"Superman\"], [\"Batman\"], [\"Wonder Woman\"], [\"Aquaman\"], [\"The Flash\"], [\"Black Adam\"], [\"Doctor Fate\"], [\"The Joker\"], [\"Darkseid\"]), "
                "\"caption\" (40-65 words precise 65mm IMAX live-action description naming the exact Marvel/DC character(s), their canonical movie costume/armor/mask/cape colors, action/powers/VFX, lighting, and camera framing)."
            )
            user_prompt = (
                f"Source universe: {cand['universe']} ({cand['source_tag']}). "
                f"Possible characters in this film: {cand['roster_hint']}. "
                "Output JSON only."
            )
            messages = [
                {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_im},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to("cuda:0")

            with torch.no_grad():
                gen_ids = vlm.generate(**inputs, max_new_tokens=170, do_sample=False)
            out_ids = gen_ids[:, inputs["input_ids"].shape[1] :]
            raw_txt = processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()

            # Parse JSON block safely
            m = re.search(r"\{.*\}", raw_txt, flags=re.DOTALL)
            if not m:
                continue
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                continue

            keep = bool(parsed.get("keep", False))
            chars = [str(c).strip() for c in (parsed.get("characters") or []) if str(c).strip()]
            cap = str(parsed.get("caption", "")).strip()
            low_cap = cap.lower()
            if any(bad in low_cap for bad in ("logo", "title card", "coming soon", "subtitle", "text overlay", "warner bros", "marvel studios logo")):
                keep = False
            if not keep or len(cap) < 35:
                print(f"  [VLM-REJECT {idx}/{len(candidates)}] {cand['id']} ({cand['source_tag']})", flush=True)
                continue

            # Boost priority if a named Marvel/DC icon is clearly identified
            has_named_hero = len(chars) > 0 and chars[0].lower() not in ("unknown", "none", "civilian", "crowd", "person")
            cand["characters"] = chars if has_named_hero else [f"{cand['universe']} Hero"]
            cand["has_named_hero"] = has_named_hero
            uni_tag = "marvel_cinema" if cand["universe"] == "Marvel" else "dc_cinema"
            cand["caption"] = f"{trigger_word}, {uni_tag}, {cap}"
            approved.append(cand)
            print(
                f"  [VLM-KEEP {len(approved):02d}] ({idx}/{len(candidates)}) {cand['universe']} | {cand['characters']} | {cap[:88]}...",
                flush=True,
            )
    finally:
        del vlm, processor
        gc.collect()
        import torch

        torch.cuda.empty_cache()
    return approved


def build_qa_grid(selected: List[Dict], out_jpg: Path) -> None:
    cols = 6
    rows = max(1, math.ceil(len(selected) / cols))
    tw, th = 320, 180
    canvas = Image.new("RGB", (cols * tw, rows * th), (12, 12, 16))
    for i, item in enumerate(selected):
        im = Image.open(item["mid_frame_path"]).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(im)
        label = f"#{i+1:02d} [{item['universe']}] {', '.join(item['characters'])[:26]}"
        dr.rectangle([4, 4, tw - 4, 26], fill=(0, 0, 0))
        dr.text((8, 8), label, fill=(120, 255, 170) if item["universe"] == "Marvel" else (130, 205, 255))
        canvas.paste(im, ((i % cols) * tw, (i // cols) * tw if False else (i // cols) * th))
    canvas.save(out_jpg, quality=90)
    print(f"[QA-GRID-SAVED] {out_jpg} ({len(selected)} shots)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate Marvel & DC Live-Action Pantheon dataset on Blackwell")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/work/marvel_dc_ultra"))
    ap.add_argument("--trigger-word", type=str, default="marvel_dc_imax")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=56, help="56 frames = 2.33s @ 24fps (exact 17*3+5 H3 grid)")
    ap.add_argument("--target-clips", type=int, default=60)
    ap.add_argument("--max-cands-per-trailer", type=int, default=9)
    ap.add_argument("--extra-doomworld-dir", type=Path, default=Path("/content/work/doomworld_oneshot/shots_10asset"))
    args = ap.parse_args()

    dl_dir = args.work_dir / "raw_trailers"
    cand_dir = args.work_dir / "candidates"
    final_dir = args.work_dir / "dataset"
    for d in (dl_dir, cand_dir, final_dir / "clips", final_dir / "keyframes"):
        d.mkdir(parents=True, exist_ok=True)

    candidates: List[Dict] = []
    cid_num = 0

    # 1. Include our canonical 65mm live-action RDJ Doctor Doom, Tobey Spider-Man & Hugh Jackman Wolverine plates!
    doom_canon = [
        ("s03.mp4", "Marvel", ["Spider-Man", "Tobey Maguire"], "Photorealistic 65mm IMAX close-up of Tobey Maguire as veteran Peter Parker Spider-Man in torn canonical red-and-blue raised silver webbing suit looking up in awe under twin suns."),
        ("s04.mp4", "Marvel", ["Wolverine", "Hugh Jackman"], "Photorealistic 65mm IMAX medium shot of Hugh Jackman as Wolverine in canonical battle-worn yellow-and-blue X-Men tactical armor extending six gleaming metallic adamantium claws."),
        ("s06.mp4", "Marvel", ["Doctor Doom", "Victor Von Doom"], "Photorealistic 65mm IMAX medium tracking shot of God Emperor Doctor Doom in heavy hooded dark emerald-green Latverian cloak with gold clasps and riveted brushed silver steel mask descending black citadel stairs."),
        ("s08.mp4", "Marvel", ["Doctor Doom", "Robert Downey Jr."], "Photorealistic 65mm IMAX extreme close-up of Robert Downey Jr.'s intense brown eyes glaring through the eye slits of his scarred brushed-steel Doctor Doom mask under emerald firelight."),
        ("s09.mp4", "Marvel", ["Doctor Doom"], "Photorealistic 65mm IMAX macro close-up of Doctor Doom's articulated silver medieval steel gauntlet clenching into a fist as crackling emerald-green mystical fire erupts around the fingers."),
    ]
    if args.extra_doomworld_dir.is_dir():
        for fn, uni, chars, preset_cap in doom_canon:
            sp = args.extra_doomworld_dir / fn
            if not sp.is_file():
                continue
            vw, vh, dur = probe_video_info(sp)
            cid = f"cand_{cid_num:04d}"
            cid_num += 1
            mp4_p = cand_dir / f"{cid}.mp4"
            wav_p = cand_dir / f"{cid}_32k.wav"
            f0_p = cand_dir / f"{cid}_f0.png"
            fm_p = cand_dir / f"{cid}_fmid.png"
            sc = extract_and_score_candidate(sp, 0.2, args.frames, (vw, vh, 0, 0), args.width, args.height, mp4_p, wav_p, f0_p, fm_p)
            if sc is not None:
                candidates.append({
                    "id": cid,
                    "universe": uni,
                    "source_tag": "marvel_doomsday_doom",
                    "roster_hint": ", ".join(chars),
                    "video_path": str(mp4_p),
                    "audio_path": str(wav_p),
                    "first_frame_path": str(f0_p),
                    "mid_frame_path": str(fm_p),
                    "pre_approved": True,
                    "characters": chars,
                    "has_named_hero": True,
                    "caption": f"{args.trigger_word}, marvel_cinema, {preset_cap}",
                    **sc,
                })

    # 2. Download & slice all 13 official Marvel & DC live-action trailers
    min_shot_dur = (args.frames / 24.0) + 0.22
    for spec in OFFICIAL_SOURCES:
        vp = download_source_video(spec, dl_dir)
        if vp is None:
            continue
        vw, vh, dur = probe_video_info(vp)
        crop_box = detect_active_crop(vp, dur, vw, vh)
        spans = detect_continuous_shots(vp, dur, min_dur=min_shot_dur)
        print(f"[SCAN] {spec['tag']}: {vw}x{vh} -> crop={crop_box} | {len(spans)} continuous shots >= {min_shot_dur:.2f}s", flush=True)

        trailer_cands = []
        for s0, s1 in spans:
            # Center the 56-frame slice inside the continuous shot for cleanest framing
            avail = s1 - s0
            clip_s = args.frames / 24.0
            center_s0 = s0 + max(0.0, min(0.6, (avail - clip_s) * 0.35))
            cid = f"cand_{cid_num:04d}"
            cid_num += 1
            mp4_p = cand_dir / f"{cid}.mp4"
            wav_p = cand_dir / f"{cid}_32k.wav"
            f0_p = cand_dir / f"{cid}_f0.png"
            fm_p = cand_dir / f"{cid}_fmid.png"
            try:
                sc = extract_and_score_candidate(
                    vp, center_s0, args.frames, crop_box, args.width, args.height, mp4_p, wav_p, f0_p, fm_p
                )
            except Exception:
                sc = None
            if sc is None:
                for p in (mp4_p, wav_p, f0_p, fm_p):
                    p.unlink(missing_ok=True)
                continue
            trailer_cands.append({
                "id": cid,
                "universe": spec["universe"],
                "source_tag": spec["tag"],
                "roster_hint": spec["roster_hint"],
                "video_path": str(mp4_p),
                "audio_path": str(wav_p),
                "first_frame_path": str(f0_p),
                "mid_frame_path": str(fm_p),
                "pre_approved": False,
                **sc,
            })

        # Keep top N highest-sharpness/action shots well-spaced across each trailer
        trailer_cands.sort(key=lambda x: x["score"], reverse=True)
        kept = trailer_cands[: args.max_cands_per_trailer]
        for extra in trailer_cands[args.max_cands_per_trailer :]:
            for k in ("video_path", "audio_path", "first_frame_path", "mid_frame_path"):
                Path(extra[k]).unlink(missing_ok=True)
        candidates.extend(kept)
        print(f"  -> Kept {len(kept)} optical-passed candidates from {spec['tag']}", flush=True)

    pre_ok = [c for c in candidates if c.get("pre_approved")]
    to_audit = [c for c in candidates if not c.get("pre_approved")]
    vlm_ok = vlm_audit_and_caption_candidates(to_audit, args.trigger_word)
    all_approved = pre_ok + vlm_ok

    # 3. Balance Marvel & DC (~50/50) prioritizing named iconic heroes and character diversity!
    def sort_key(item: Dict):
        return (1 if item.get("has_named_hero") else 0, float(item.get("score", 0.0)))

    marvel_pool = sorted([c for c in all_approved if c["universe"] == "Marvel"], key=sort_key, reverse=True)
    dc_pool = sorted([c for c in all_approved if c["universe"] == "DC"], key=sort_key, reverse=True)

    half = args.target_clips // 2
    selected: List[Dict] = []

    # Round-robin across source_tags with a per-character diversity cap (max 5 primary appearances)
    # so ALL Marvel & DC heroes get rich balanced coverage!
    for pool, quota in ((marvel_pool, half), (dc_pool, args.target_clips - half)):
        by_tag: Dict[str, List[Dict]] = {}
        for item in pool:
            by_tag.setdefault(item["source_tag"], []).append(item)
        picked = []
        prim_counts: Counter = Counter()
        for max_per_char in (4, 8):
            while len(picked) < quota and any(by_tag.values()):
                progressed = False
                for tag in list(by_tag.keys()):
                    while by_tag[tag] and len(picked) < quota:
                        cand = by_tag[tag][0]
                        pchar = cand["characters"][0] if cand.get("characters") else tag
                        if prim_counts[pchar] < max_per_char:
                            picked.append(by_tag[tag].pop(0))
                            prim_counts[pchar] += 1
                            progressed = True
                            break
                        else:
                            # Defer duplicates of an already well-covered hero to pass 2
                            by_tag.setdefault(f"{tag}_deferred", []).append(by_tag[tag].pop(0))
                if not progressed:
                    break
            # Restore deferred items if quota still needs filling
            for k in [k for k in list(by_tag.keys()) if k.endswith("_deferred")]:
                orig = k[: -len("_deferred")]
                by_tag.setdefault(orig, []).extend(by_tag.pop(k))
        selected.extend(picked)

    # Top up if one universe had slightly fewer than half
    if len(selected) < args.target_clips:
        used_ids = {s["id"] for s in selected}
        rem = [c for c in all_approved if c["id"] not in used_ids]
        rem.sort(key=sort_key, reverse=True)
        selected.extend(rem[: args.target_clips - len(selected)])

    # 4. Write clean finalized dataset + manifest.jsonl + character roster summary + QA grid
    final_records = []
    char_counter: Counter = Counter()
    uni_counter: Counter = Counter()

    for idx, item in enumerate(selected):
        cid = f"hero_{idx:04d}"
        dst_mp4 = final_dir / "clips" / f"{cid}.mp4"
        dst_wav = final_dir / "clips" / f"{cid}_32k.wav"
        dst_f0 = final_dir / "keyframes" / f"{cid}_first.png"
        dst_fm = final_dir / "keyframes" / f"{cid}_mid.png"
        shutil.copy2(item["video_path"], dst_mp4)
        shutil.copy2(item["audio_path"], dst_wav)
        shutil.copy2(item["first_frame_path"], dst_f0)
        shutil.copy2(item["mid_frame_path"], dst_fm)
        item["mid_frame_path"] = str(dst_fm)

        uni_counter[item["universe"]] += 1
        for ch in item["characters"]:
            char_counter[ch] += 1

        final_records.append({
            "id": cid,
            "universe": item["universe"],
            "characters": item["characters"],
            "source_tag": item["source_tag"],
            "video_path": str(dst_mp4.resolve()),
            "audio_path": str(dst_wav.resolve()),
            "first_frame_path": str(dst_f0.resolve()),
            "ref_images": [],
            "caption": item["caption"],
            "mode": "fl2va",
            "width": args.width,
            "height": args.height,
            "frames": args.frames,
        })

    manifest_p = final_dir / "manifest.jsonl"
    manifest_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_records) + "\n", encoding="utf-8")

    summary_obj = {
        "total_clips": len(final_records),
        "resolution": f"{args.width}x{args.height}",
        "frames_at_24fps": args.frames,
        "universe_counts": dict(uni_counter),
        "character_counts": dict(char_counter.most_common()),
    }
    (final_dir / "dataset_summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    qa_jpg = final_dir / "marvel_dc_dataset_qa_grid.jpg"
    build_qa_grid(selected, qa_jpg)

    # Free temporary raw候选 files
    shutil.rmtree(cand_dir, ignore_errors=True)

    print("\n================ MARVEL & DC DATASET SUMMARY ================", flush=True)
    print(json.dumps(summary_obj, indent=2, ensure_ascii=False), flush=True)
    print(f"[CURATE-DONE] Manifest: {manifest_p}", flush=True)


if __name__ == "__main__":
    main()
