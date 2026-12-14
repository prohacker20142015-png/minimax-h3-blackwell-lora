#!/usr/bin/env python3
"""
Remote GPU Job Runner executed on Google Colab (RTX PRO 6000 Blackwell 98GB VRAM).
Runs the upgraded MiniMax H3 33B Singularity V2 + Specialist Guide-Latent 16-bit BF16 stack:
  - Core Backbone: 16-bit BF16 50-block DiT + Singularity V2 Rank-351 BF16 + Qwen3-VL-32B BF16
  - Character Swap v1.1: Guide-Latent (`MiniMaxH3AddGuide` + `minimax_h3_character_swap_v1.1_ref2va_fro`)
  - Frame-Locked Video Edit v1.0: Guide-Latent (`MiniMaxH3AddGuide` + `minimax_h3_vfx_edit_v1.0_r128_ffp`)
  - 2-Stage Native 24-Channel 3D Latent Upscaler (`h3_upscaler_lms_v0.1`) + LMS Sharpness Refiner (`minimax_h3_lms_v1.0_r64`)
  - VDN-H3 DMD 8-Step Curve-Pruned Turbo (`minimax_h3_dmd_*_8step_turbo_pruned`)
  - Cinema-Optical 2K FP16 Super-Resolution Mastering (CRF 14)
"""

import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

COMFY_DIR = Path("/content/ComfyUI")
API_BASE = "http://127.0.0.1:8188"
MAX_PIXELS = 768 * 1344

SINGULARITY_V2_LORA = "minimax_h3_singularity_v2_lora_avg_rank_351_bf16.safetensors"
MARVEL_DC_ULTRA_LORA = "minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16.safetensors"
MARVEL_DC_ULTRA_URL = "https://github.com/prohacker20142015-png/minimax-h3-blackwell-lora/releases/download/v3.0.0-voice-lipsync/minimax_h3_marvel_dc_v3_voice_lipsync_dora_r64_bf16.safetensors"
MARVEL_DC_KEYWORDS = (
    "marvel_dc_imax", "marvel_voice_sync", "marvel_cinema", "dc_cinema", "marvel", "avengers", "doomsday", "doomworld",
    "iron man", "tony stark", "doctor doom", "victor von doom", "spider-man", "spiderman",
    "wolverine", "logan", "deadpool", "doctor strange", "scarlet witch", "wanda", "thor",
    "captain america", "steve rogers", "winter soldier", "hulk", "black panther", "wakanda",
    "thanos", "loki", "superman", "krypton", "batman", "gotham", "batsuit", "wonder woman",
    "joker", "aquaman", "atlantean", "the flash", "speed force", "black adam", "doctor fate",
    "hawkman", "darkseid", "supergirl", "justice league", "general zod",
)
# Open-H3-Regenerate-2K-IC (NVlabs): 768P draft -> 2K regeneration that keeps the draft's faces/layout
IC2K_LORA = "minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors"
HYPERFLOW_8STEP_PRUNED = "minimax_h3_hyperflow_8step_v1.0_comfyui_pruned_bf16.safetensors"
LATENT_UPSCALER_3D_V1 = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
IC2K_NODE_DIR = COMFY_DIR / "custom_nodes" / "ComfyUI-OpenH3Regenerate2KIC"
CHAR_SWAP_V11_LORA = "minimax_h3_character_swap_v1.1_ref2va_fro.safetensors"
VFX_EDIT_V10_LORA = "minimax_h3_vfx_edit_v1.0_r128_ffp.safetensors"
LMS_REFINER_LORA = "minimax_h3_lms_v1.0_r64.safetensors"
LATENT_UPSCALER_LMS = "h3_upscaler_lms_v0.1.safetensors"
DMD_8STEP_REF_LORA = "minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors"
DMD_8STEP_FL_LORA = "minimax_h3_dmd_fl2va_8step_turbo_pruned.safetensors"


def compute_2k_dims(w: int, h: int, upscale_4k: bool = False) -> tuple[int, int]:
    """Compute crisp 2K or 4K UHD target dimensions preserving exact aspect ratio."""
    if upscale_4k:
        if (w, h) in ((1344, 768), (1280, 720)):
            return 3840, 2160
        if (w, h) in ((768, 1344), (720, 1280)):
            return 2160, 3840
        scale4 = min(3.0, 3840.0 / max(w, h))
        return (int(round(w * scale4)) // 2) * 2, (int(round(h * scale4)) // 2) * 2
    if (w, h) in ((1344, 768), (1280, 720)):
        return 2560, 1440
    if (w, h) in ((768, 1344), (720, 1280)):
        return 1440, 2560
    scale = 2.0 if max(w, h) <= 1344 else min(2.0, 2688.0 / max(w, h))
    return (int(round(w * scale)) // 2) * 2, (int(round(h * scale)) // 2) * 2


def ensure_sr_model() -> Path:
    sr_path = COMFY_DIR / "models" / "upscale_models" / "realesr-general-x4v3.pth"
    sr_path.parent.mkdir(parents=True, exist_ok=True)
    if not sr_path.exists() or sr_path.stat().st_size < 1_000_000:
        print("[STUDIO-2K] Downloading realesr-general-x4v3.pth Video Super-Resolution weights...", flush=True)
        subprocess.run(
            [
                "curl", "-L", "-sS", "--fail", "-o", str(sr_path),
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
            ],
            check=True,
        )
    return sr_path


def free_comfy_vram_until(min_free_mib: int = 10240):
    """Query free GPU memory via nvidia-smi (zero CUDA context overhead) and ask ComfyUI /free to unload models until >= min_free_mib is free."""
    def _query_free_mib() -> int:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            return int(out.splitlines()[0].strip())
        except Exception:
            return 999999

    if _query_free_mib() >= min_free_mib:
        return
    try:
        http_json("POST", "/free", {"unload_models": True, "free_memory": True}, timeout=10)
    except Exception:
        pass
    for _ in range(30):
        time.sleep(0.4)
        if _query_free_mib() >= min_free_mib:
            return


def upscale_mp4_to_2k_ai(in_mp4: Path, out_mp4: Path, blend_sr: float = 0.68, upscale_4k: bool = False) -> tuple[int, int]:
    """
    Streaming FP16 Tensor-Core Cinema-Optical 2K Super-Resolution (SRVGGNetCompact realesr-general-x4v3)
    with 68% AI SR + 32% Natural Optical Bicubic anchor + subtle luma micro-acutance & film tune
    for natural skin pores (zero plastic wax look) and zero temporal flicker.
    """
    import numpy as np
    import spandrel
    import torch
    import torch.nn.functional as F

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-of", "json", str(in_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    st = json.loads(probe.stdout)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    fps_str = st.get("r_frame_rate", "24/1")
    total_frames = int(st.get("nb_frames") or 362)
    out_w, out_h = compute_2k_dims(w, h, upscale_4k=upscale_4k)
    enc_preset = "fast" if out_w >= 3840 else "medium"
    enc_crf = "17" if out_w >= 3840 else "14"

    print(f"[STUDIO-2K] Starting AI Video Super-Resolution: {w}x{h} -> {out_w}x{out_h} ({total_frames} frames)...", flush=True)
    free_comfy_vram_until(8192)
    sr_weights = ensure_sr_model()
    model = spandrel.ModelLoader().load_from_file(str(sr_weights)).eval().cuda().half()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_mp4.with_name(f".{out_mp4.stem}.{os.getpid()}.writing.mp4")
    tmp_out.unlink(missing_ok=True)
    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(in_mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    writer = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", fps_str, "-i", "-",
            "-i", str(in_mp4),
            "-vf", "unsharp=3:3:0.35:3:3:0.0",
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-preset", enc_preset, "-tune", "film", "-crf", enc_crf, "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart",
            str(tmp_out),
        ],
        stdin=subprocess.PIPE,
    )

    frame_bytes = w * h * 3
    batch_sz = 8
    done = 0
    t0 = time.time()

    with torch.inference_mode():
        while True:
            buf = reader.stdout.read(frame_bytes * batch_sz)
            if not buf:
                break
            n = len(buf) // frame_bytes
            if n == 0:
                break
            arr = np.frombuffer(buf[: n * frame_bytes], dtype=np.uint8).copy().reshape(n, h, w, 3)
            x = torch.from_numpy(arr).cuda(non_blocking=True).permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
            sr_4x = model(x)
            sr_2k = F.interpolate(sr_4x, size=(out_h, out_w), mode="bicubic", align_corners=False)
            base_2k = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)
            blended = sr_2k.mul_(blend_sr).add_(base_2k, alpha=1.0 - blend_sr).clamp_(0.0, 1.0)
            out_arr = blended.mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
            writer.stdin.write(out_arr.tobytes())
            done += n
            pct = min(100, int(done * 100 / max(1, total_frames)))
            print(f"[SR2K_PROGRESS] {pct}% ({done}/{total_frames} frames -> {out_w}x{out_h})", flush=True)

    reader.stdout.close()
    writer.stdin.close()
    reader.wait()
    rc = writer.wait()
    del model
    torch.cuda.empty_cache()
    if rc != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg 2K Super-Resolution mux failed with rc={rc}")
    os.replace(tmp_out, out_mp4)
    print(f"[STUDIO-2K] Finished 2K AI Super-Resolution ({out_w}x{out_h}) in {time.time() - t0:.1f}s!", flush=True)
    return out_w, out_h


def align_32_canvas(target_w: int, target_h: int, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """Snap target resolution directly to 32px grid without wasteful upsampling; cap only if > max_pixels."""
    if target_w * target_h <= max_pixels:
        cw = max(256, int(round(target_w / 32.0)) * 32)
        ch = max(256, int(round(target_h / 32.0)) * 32)
        if cw * ch <= max_pixels:
            return cw, ch
    s = math.sqrt(max_pixels / max(1, target_w * target_h))
    cw = max(256, int(round((target_w * s) / 32.0)) * 32)
    ch = max(256, int(round((target_h * s) / 32.0)) * 32)
    return cw, ch


def compute_aspect_matched_hd_canvas(src_w: int, src_h: int) -> tuple[int, int]:
    """Scale source video dimensions up/down to full ~1.03 MP 32px-aligned MiniMax H3 canvas preserving exact aspect ratio."""
    s = math.sqrt(MAX_PIXELS / max(1, src_w * src_h))
    cw = max(256, int(round((src_w * s) / 32.0)) * 32)
    ch = max(256, int(round((src_h * s) / 32.0)) * 32)
    while cw * ch > MAX_PIXELS and max(cw, ch) > 256:
        if cw >= ch:
            cw -= 32
        else:
            ch -= 32
    return cw, ch


def compute_pass1_pyramid_canvas(gen_w: int, gen_h: int, target_pixels: int = 576 * 1024) -> tuple[int, int]:
    """Compute ~0.59 MP Pass-1 canvas preserving aspect ratio of (gen_w, gen_h) for 2-stage Native 3D Latent Upscaling."""
    if gen_w * gen_h <= target_pixels:
        return gen_w, gen_h
    s = math.sqrt(target_pixels / max(1, gen_w * gen_h))
    pw = max(256, int(round((gen_w * s) / 32.0)) * 32)
    ph = max(256, int(round((gen_h * s) / 32.0)) * 32)
    return pw, ph


def compute_ic2k_target(w: int, h: int) -> tuple[int, int]:
    """2K target for Open-H3-Regenerate-2K-IC (official 1344x768 -> 2560x1440), other aspects at ~3.69 MP."""
    if (w, h) == (1344, 768):
        return 2560, 1440
    if (w, h) == (768, 1344):
        return 1440, 2560
    s = math.sqrt((2560 * 1440) / max(1, w * h))
    return max(256, int(round(w * s / 32.0)) * 32), max(256, int(round(h * s / 32.0)) * 32)


def ensure_ic2k_nodes(log_path: Path):
    """Make sure the Open-H3-Regenerate-2K-IC helper nodes are installed and loaded by the running ComfyUI."""
    try:
        info = http_json("GET", "/object_info/OpenH3ICComposeLatent", timeout=10)
        if "OpenH3ICComposeLatent" in info:
            return
    except Exception:
        pass
    if not IC2K_NODE_DIR.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/slmonker/ComfyUI-OpenH3Regenerate2KIC.git", str(IC2K_NODE_DIR)],
            check=True,
        )
    print("[STUDIO] Restarting ComfyUI to load Open-H3-Regenerate-2K-IC nodes...", flush=True)
    subprocess.run("pkill -f 'main.py --listen 127.0.0.1 --port 8188' || true", shell=True)
    time.sleep(3.0)
    ensure_comfy_server(log_path)


def sr_upscale_reference(src: Path, dst: Path, min_short: int = 1400) -> bool:
    """2x Real-ESRGAN upscale for small reference images so the identity tokens carry more facial detail."""
    from PIL import Image

    im = Image.open(src).convert("RGB")
    if min(im.size) >= min_short:
        return False
    import numpy as np
    import spandrel
    import torch

    model = spandrel.ModelLoader().load_from_file(str(ensure_sr_model())).eval().cuda().half()
    with torch.inference_mode():
        x = torch.from_numpy(np.asarray(im).copy()).cuda().permute(2, 0, 1)[None].half().div_(255.0)
        y = model(x).clamp_(0, 1).mul_(255.0).round_().byte()[0].permute(1, 2, 0).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    Image.fromarray(y).resize((im.width * 2, im.height * 2), Image.Resampling.LANCZOS).save(dst)
    return True


def seconds_to_minimax_frames(duration_sec: float) -> int:
    """Snap duration (4..150s) directly to MiniMax H3's 17k + 5 single-pass frame grid at 24 fps (max 3592 frames, zero stitching)."""
    raw = max(5, int(round(duration_sec * 24.0)))
    while raw % 17 != 5:
        raw += 1
    return min(raw, 3592)


def floor_to_minimax_frames(avail_frames_24fps: int) -> int:
    """Largest valid 17k + 5 frame count that fits inside avail_frames_24fps (required by MiniMaxH3AddGuide)."""
    f = min(3592, max(5, avail_frames_24fps))
    while f > 5 and f % 17 != 5:
        f -= 1
    return f


def probe_video_info(video_path: Path) -> tuple[int, int, float]:
    """Return (width, height, duration_sec) of a video file."""
    pr = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,duration:format=duration",
            "-of", "json", str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(pr.stdout)
    st = info["streams"][0]
    vw, vh = int(st["width"]), int(st["height"])
    dur = float(st.get("duration") or info.get("format", {}).get("duration") or 5.0)
    return vw, vh, max(0.25, dur)


def http_json(method: str, path: str, payload: dict | None = None, timeout: int = 30):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    for attempt in range(5):
        req = urllib.request.Request(API_BASE + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            print(f"[HTTP {e.code}] {method} {path} -> {body}", flush=True)
            raise
        except urllib.error.URLError:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))


MAXPERF_FLAG = Path("/content/comfyui_maxperf_v4.flag")


def _build_comfy_launch_cmd() -> list[str]:
    cli_src = ""
    for rel in ("comfy/cli_args.py", "main.py"):
        p = COMFY_DIR / rel
        if p.is_file():
            try:
                cli_src += p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                pass
    vram_gb = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        pass
    cmd = [
        sys.executable,
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        "8188",
        "--disable-auto-launch",
    ]
    if vram_gb >= 85.0:
        cmd += ["--highvram", "--reserve-vram", "0.5"]
    else:
        cmd += ["--reserve-vram", "1.5"]
    if "--use-ck-attention" in cli_src:
        cmd.append("--use-ck-attention")
    if "--enable-triton-backend" in cli_src:
        cmd.append("--enable-triton-backend")
    cmd += ["--fast", "fp16_accumulation", "cublas_ops", "autotune"]
    return cmd


def ensure_comfy_server(log_file: Path):
    try:
        http_json("GET", "/system_stats", timeout=3)
        MAXPERF_FLAG.write_text("ok", encoding="utf-8")
        return
    except Exception:
        pass

    subprocess.run("pkill -f 'main.py --listen 127.0.0.1 --port 8188' || true", shell=True)
    time.sleep(1.5)

    print("[STUDIO] Starting ComfyUI GPU Server (A100 80GB BF16/FP16 Fast TensorCore)...", flush=True)
    cmd = _build_comfy_launch_cmd()
    with open(log_file, "a") as lf:
        subprocess.Popen(
            cmd,
            cwd=str(COMFY_DIR),
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            close_fds=True,
            start_new_session=True,
        )
    for _ in range(90):
        time.sleep(1.5)
        try:
            http_json("GET", "/system_stats", timeout=3)
            MAXPERF_FLAG.write_text("ok", encoding="utf-8")
            print("[STUDIO] ComfyUI GPU server ready!", flush=True)
            return
        except Exception:
            continue
    sys.exit("ComfyUI server failed to start")


def ensure_hf_weight(repo_id: str, filename: str, local_root: Path, dest_subdir: str | None = None, min_bytes: int = 10_000_000):
    target_dir = local_root / dest_subdir if dest_subdir else local_root
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / Path(filename).name if dest_subdir else (local_root / filename)
    if dst.exists() and dst.stat().st_size > min_bytes:
        return
    import fcntl

    lock_f = open("/tmp/minimax_h3_hf.lock", "w")
    fcntl.flock(lock_f, fcntl.LOCK_EX)
    try:
        if dst.exists() and dst.stat().st_size > min_bytes:
            return
        print(f"[STUDIO] Downloading missing weight {filename} from {repo_id}...", flush=True)
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        from huggingface_hub import hf_hub_download

        tmp_stage = (
            Path("/mnt/local-scratch/hf_runtime_stage")
            if Path("/mnt/local-scratch").exists()
            else Path("/content/hf_runtime_stage")
        )
        tmp_stage.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            (tmp_stage / ".cache" / "huggingface" / "download" / Path(filename).parent).mkdir(parents=True, exist_ok=True)
            try:
                fetched = Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(tmp_stage)))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(fetched), str(dst))
                shutil.rmtree(tmp_stage / ".cache", ignore_errors=True)
                return
            except FileNotFoundError:
                if dst.exists() and dst.stat().st_size > min_bytes:
                    return
                if attempt == 1:
                    raise
                time.sleep(1.0)
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


def convert_time_ranges_to_shots(text: str) -> str:
    """Convert '0–3 SECONDS:', '3-6s:', '[3s-6s]' markers into MiniMax H3 '[Shot N] At MM:SS.000,' syntax."""
    import re

    pattern = re.compile(r"(?:\[\s*)?(\d+(?:\.\d+)?)\s*[-–—~to]+\s*(\d+(?:\.\d+)?)\s*(?:SECONDS?|SEC|S)(?:\s*\])?\s*:?\s*", re.IGNORECASE)
    matches = list(pattern.finditer(text))
    if not matches:
        return "[Shot 1] " + text

    parts = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        parts.append(preamble)

    for idx, m in enumerate(matches):
        start_s = float(m.group(1))
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[m.end() : seg_end].strip()
        if idx == 0 or start_s <= 0.1:
            parts.append(f"[Shot 1] {body}")
        else:
            mm = int(start_s // 60)
            ss = start_s - mm * 60
            parts.append(f"[Shot {idx + 1}] At {mm:02d}:{ss:06.3f}, {body}")
    return "\n".join(parts)


def has_audio_stream(video_path: Path) -> bool:
    try:
        pr = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=index", "-of", "csv=p=0", str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return bool(pr.stdout.strip())
    except Exception:
        return False


def stage_video_24fps(src_video: Path, dst_video: Path, exact_frames: int | None = None):
    """Normalize input video to clean 24fps H.264 yuv420p for ComfyUI LoadVideo (optionally capped to exact_frames)."""
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(src_video),
        "-r", "24", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
    ]
    if exact_frames is not None:
        cmd += ["-frames:v", str(exact_frames)]
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "32000", "-ac", "2",
        str(dst_video),
    ]
    subprocess.run(cmd, check=True)


def wrap_ref2va_context_ir(raw_prompt: str, n_images: int, n_videos: int = 0) -> str:
    """Wrap plain natural or timestamped prompt into MiniMax H3-Context-IR 6-section format."""
    if raw_prompt.startswith(("body_swap:", "vfx_edit:")) or "subject_definitions:" in raw_prompt:
        return raw_prompt

    defs = []
    rets = []
    has_explicit_pic_tag = any(f"<Picture {i}>" in raw_prompt for i in range(1, n_images + 1))

    for i in range(1, n_images + 1):
        defs.append(
            f"<Subject {i}> is the person or subject shown in <Picture {i}>, preserving the exact facial identity, "
            f"bone structure, eyes, skin texture, hairstyle, and signature accessories from <Picture {i}>."
        )
        rets.append(
            f"<Subject {i}> (appears across the target shots): partially_preserved - exact facial identity, head features, "
            f"and styling from <Picture {i}> are faithfully preserved in the target scene."
        )

    for k in range(1, n_videos + 1):
        defs.append(
            f"<Video {k}> is the source reference video providing the shot framing, camera movement, acting motion, and temporal pacing."
        )
        rets.append(
            f"<Video {k}> (temporal motion and shot structure): partially_preserved - original blocking, gestures, framing, and timing from <Video {k}> are retained while applying the requested character or scene edits."
        )

    mapped_body = raw_prompt
    for i in range(1, n_images + 1):
        mapped_body = mapped_body.replace(f"<Picture {i}>", f"<Subject {i}> (from <Picture {i}>)")

    shot_body = convert_time_ranges_to_shots("Photorealistic, natural lighting, realistic textures, " + mapped_body)
    if n_images > 0 and not has_explicit_pic_tag:
        subj_list = ", ".join(f"<Subject {i}> (matching <Picture {i}>)" for i in range(1, n_images + 1))
        vid_clause = " replacing the subject in <Video 1> while keeping <Video 1>'s exact motion and framing" if n_videos > 0 else ""
        shot_body = f"Identity anchor: {subj_list}{vid_clause}.\n" + shot_body

    task_tag = "[reference generation]"
    sum_lead = f"Photorealistic cinematic 24fps sequence featuring {', '.join(f'<Subject {i}>' for i in range(1, n_images + 1))}: "

    return (
        "subject_definitions:\n"
        + "\n".join(defs)
        + f"\n\nsummary:\n{task_tag} "
        + sum_lead
        + mapped_body[:260]
        + "\n\nretention_analysis:\n"
        + "\n".join(rets)
        + "\n\ndetailed_description:\n"
        + shot_body
        + "\n\noverall_soundscape:\nRealistic synchronized stereo dialogue, environmental sound effects, room ambience, and physical foley cues matching every gesture and cut in the scene.\n\nnon_diegetic_music:\nSubtle cinematic underscore aligned with the scene's mood and pacing."
    )


def run_minimax_h3(job: dict):
    model_id = job["model"]  # "minimax_h3_fl2va", "minimax_h3_ref2va", "minimax_h3_controlnet", "minimax_h3_inpaint"
    speed_mode = job.get("speed_mode", "expert_28")
    target_w = int(job.get("width", 1344))
    target_h = int(job.get("height", 768))
    req_duration = float(job.get("duration", 15))
    frame_len = seconds_to_minimax_frames(req_duration)
    seed = int(job.get("seed", 20261207))
    images = job.get("remote_images", [])
    videos = job.get("remote_videos", [])
    remote_control_video = job.get("remote_control_video")
    remote_mask = job.get("remote_mask")
    control_preprocess = job.get("control_preprocess", "raw")  # "raw", "auto_sdpose", or "auto_canny"
    default_cn_str = 1.0 if model_id == "minimax_h3_inpaint" else 0.88
    control_strength = float(job.get("control_strength", default_cn_str))
    out_mp4 = Path(job["remote_out"])
    prefix = f"studio_{job['job_id']}"

    # Detect Specialist V2 Guide-Latent routes in Ref2VA:
    #   - is_char_swap: <Picture 1..N> + <Video 1> -> Character Swap v1.1 + MiniMaxH3AddGuide(frame_idx=0)
    #   - is_vfx_edit:  0 pictures + <Video 1>     -> VFX Video Edit v1.0 + MiniMaxH3AddGuide(frame_idx=0)
    is_char_swap = model_id == "minimax_h3_ref2va" and len(images) >= 1 and len(videos) >= 1
    is_vfx_edit = model_id == "minimax_h3_ref2va" and len(images) == 0 and len(videos) >= 1
    is_guide_latent_task = is_char_swap or is_vfx_edit

    # Align canvas aspect ratio & valid 17k+5 frame count to source video on Guide-Latent & Video Inpaint tasks
    src_align_vid = videos[0] if (is_guide_latent_task and videos) else (
        (videos[0] if videos else remote_control_video) if model_id == "minimax_h3_inpaint" else None
    )
    if src_align_vid and Path(src_align_vid).is_file():
        vw, vh, vdur = probe_video_info(Path(src_align_vid))
        avail_24 = max(5, int(math.floor(vdur * 24.0 + 1e-3)))
        valid_guide_len = floor_to_minimax_frames(avail_24)
        frame_len = min(frame_len, valid_guide_len)
        src_aspect = vw / max(1.0, float(vh))
        req_aspect = target_w / max(1.0, float(target_h))
        if abs(src_aspect - req_aspect) / max(src_aspect, req_aspect) > 0.12:
            gen_w, gen_h = compute_aspect_matched_hd_canvas(vw, vh)
            target_w, target_h = gen_w, gen_h
            print(
                f"[STUDIO-V2] Auto-aligned canvas to source video ({vw}x{vh}, {vdur:.2f}s) -> {gen_w}x{gen_h}, {frame_len} frames",
                flush=True,
            )
        else:
            gen_w, gen_h = align_32_canvas(target_w, target_h)
    else:
        gen_w, gen_h = align_32_canvas(target_w, target_h)

    # 1. Run Autonomous Multimodal AI Film Director V2 (Qwen2.5-VL-7B BF16) BEFORE loading ComfyUI weights into VRAM
    prompt_txt = job["prompt"].strip()
    if job.get("expert_ai_director", True):
        try:
            import expert_director

            job_for_dir = dict(job, width=target_w, height=target_h, duration=frame_len / 24.0)
            prompt_txt = expert_director.compile_expert_prompt(job_for_dir)
            print("[COMPILED_EN_PROMPT_JSON] " + json.dumps({"prompt": prompt_txt}, ensure_ascii=False), flush=True)
            preview_one_line = " ".join(prompt_txt.split())[:220]
            print(f"[DIRECTOR_PREVIEW] {preview_one_line}...", flush=True)
        except Exception as e:
            print(f"[DIRECTOR] Warning: AI Director fallback ({e})", flush=True)

    if not (COMFY_DIR / "main.py").is_file():
        print("[STUDIO] Fresh Colab VM detected — installing ComfyUI & fast HF transfer dependencies...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)], check=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(COMFY_DIR / "requirements.txt"), "spandrel", "hf_transfer", "qwen-vl-utils"],
            check=True,
        )

    use_controlnet = model_id in ("minimax_h3_controlnet", "minimax_h3_inpaint")
    is_ref = model_id in ("minimax_h3_ref2va", "minimax_h3_controlnet", "minimax_h3_inpaint")
    models_root = COMFY_DIR / "models"
    vram_total_mib = 80000
    try:
        vram_total_mib = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).splitlines()[0].strip()
        )
    except Exception:
        pass
    compact_40g = (
        vram_total_mib < 60000
        or (
            (models_root / "diffusion_models" / "minimax_h3_fl2va_pruned_fp8_scaled.safetensors").is_file()
            and not (models_root / "diffusion_models" / "minimax_h3_fl2va_pruned_bf16.safetensors").is_file()
        )
    )
    fl_unet_file = "minimax_h3_fl2va_pruned_fp8_scaled.safetensors" if compact_40g else "minimax_h3_fl2va_pruned_bf16.safetensors"
    ref_unet_file = "minimax_h3_ref2va_pruned_fp8_scaled.safetensors" if compact_40g else "minimax_h3_ref2va_pruned_bf16.safetensors"
    clip_file = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors" if compact_40g else "qwen3vl_32b_minimax_h3_bf16.safetensors"
    unet_file = ref_unet_file if is_ref else fl_unet_file

    ensure_hf_weight("Comfy-Org/MiniMax-H3", f"diffusion_models/{unet_file}", models_root)
    ensure_hf_weight("Comfy-Org/MiniMax-H3", f"text_encoders/{clip_file}", models_root)
    ensure_hf_weight("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors", models_root)
    ensure_hf_weight("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", models_root)
    ensure_hf_weight("Kijai/MiniMax-H3-experimental", f"loras/{SINGULARITY_V2_LORA}", models_root, dest_subdir="loras")

    if is_char_swap:
        ensure_hf_weight("Alissonerdx/Minimax-H3-ComfyUI", f"loras/{CHAR_SWAP_V11_LORA}", models_root, dest_subdir="loras")
    if is_vfx_edit:
        ensure_hf_weight("Alissonerdx/Minimax-H3-ComfyUI", f"loras/{VFX_EDIT_V10_LORA}", models_root, dest_subdir="loras")
    if is_guide_latent_task:
        ensure_hf_weight("Alissonerdx/Minimax-H3-ComfyUI", f"loras/{LMS_REFINER_LORA}", models_root, dest_subdir="loras")
        ensure_hf_weight(
            "Alissonerdx/Minimax-H3-ComfyUI",
            f"latent_upscaler/{LATENT_UPSCALER_LMS}",
            models_root,
            dest_subdir="latent_upscale_models",
        )
        ensure_hf_weight(
            "drbaph/MiniMax-H3-Turbo-Lora-ComfyUI",
            f"experimental/{DMD_8STEP_REF_LORA}",
            models_root,
            dest_subdir="loras",
        )

    controlnet_patch_name = "minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors"

    # Open-H3-Regenerate-2K-IC: regenerate the finished draft at 2K while keeping its faces/layout
    # (trained on ~124-frame drafts; longer clips fall back to the fast Real-ESRGAN 2K mastering)
    use_ic2k = bool(job.get("upscale_2k")) and job.get("ic2k", True) and 90 <= frame_len <= 175
    ic_w, ic_h = compute_ic2k_target(gen_w, gen_h) if use_ic2k else (gen_w, gen_h)
    if use_ic2k:
        ensure_hf_weight("Comfy-Org/MiniMax-H3", f"diffusion_models/{ref_unet_file}", models_root)
        ensure_hf_weight("slmonker/Open-H3-Regenerate-2K-IC-ComfyUI", IC2K_LORA, models_root, dest_subdir="loras")
        ensure_hf_weight("drbaph/MiniMax-H3-Turbo-Lora-ComfyUI", HYPERFLOW_8STEP_PRUNED, models_root, dest_subdir="loras")
        ensure_hf_weight("Alissonerdx/Minimax-H3-ComfyUI", f"loras/{LMS_REFINER_LORA}", models_root, dest_subdir="loras")
        ensure_hf_weight(
            "LBH-123-AI/Minimax_h3_latent_Upscaler",
            f"minimax_h3_latent_upscaler_3d_conv_v1/{LATENT_UPSCALER_3D_V1}",
            models_root,
            dest_subdir="latent_upscale_models",
        )
    if use_controlnet:
        ensure_hf_weight("Comfy-Org/MiniMax-H3", f"model_patches/{controlnet_patch_name}", models_root)
        if model_id == "minimax_h3_controlnet" and control_preprocess == "auto_sdpose":
            ensure_hf_weight("Comfy-Org/SDPose", "checkpoints/sdpose_wholebody_fp16.safetensors", models_root)
            ensure_hf_weight("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", models_root)

    # Sampling recipes (aligned with official Comfy-Org MiniMax H3 workflow templates):
    # - Expert 28-Step & Standard 20-Step: Un-distilled 16-bit BF16 + Singularity V2 + res_multistep + simple (shift 12/3)
    # - Turbo 8-Step: Curve-pruned VDN-H3 DMD 8-Step + Singularity V2 + euler + simple (shift 12/3)
    # - Turbo 4-Step: LightX2V 4-Step + euler + simple (shift 6/3)
    turbo_lora_file = None
    shift_video, shift_audio = 12.0, 3.0
    sampler_name = "res_multistep"
    scheduler_name = "simple"

    if speed_mode == "turbo_4":
        steps = 4
        sampler_name = "euler"
        scheduler_name = "simple"
        shift_video, shift_audio = 6.0, 3.0
        turbo_lora_file = (
            "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
            if is_ref
            else "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
        )
        ensure_hf_weight("lightx2v/Minimax-h3-Turbo", turbo_lora_file, models_root, dest_subdir="loras")
    elif speed_mode == "turbo_8":
        steps = 8
        sampler_name = "euler"
        scheduler_name = "simple"
        shift_video, shift_audio = 12.0, 3.0
        turbo_lora_file = DMD_8STEP_REF_LORA if is_ref else DMD_8STEP_FL_LORA
        ensure_hf_weight("drbaph/MiniMax-H3-Turbo-Lora-ComfyUI", f"experimental/{turbo_lora_file}", models_root, dest_subdir="loras")
    elif speed_mode == "standard_20":
        steps = 20
    elif speed_mode == "custom":
        steps = max(2, min(50, int(job.get("custom_steps", 28))))
        if bool(job.get("use_turbo_lora", False)):
            sampler_name = "euler"
            scheduler_name = "simple"
            shift_video, shift_audio = 12.0, 3.0
            turbo_lora_file = DMD_8STEP_REF_LORA if is_ref else DMD_8STEP_FL_LORA
            ensure_hf_weight("drbaph/MiniMax-H3-Turbo-Lora-ComfyUI", f"experimental/{turbo_lora_file}", models_root, dest_subdir="loras")
    else:
        steps = 28

    log_path = Path("/content/comfyui_studio.log")
    log_path.touch(exist_ok=True)
    start_offset = log_path.stat().st_size
    ensure_comfy_server(log_path)
    if use_ic2k:
        ensure_ic2k_nodes(log_path)

    active_sig = f"{model_id}_{'guide' if is_guide_latent_task else 'std'}"
    last_mode_flag = Path("/content/comfy_active_h3_mode.txt")
    prev_mode = last_mode_flag.read_text(encoding="utf-8").strip() if last_mode_flag.exists() else ""
    if prev_mode and prev_mode != active_sig:
        print(f"[STUDIO] Switching 98GB VRAM from {prev_mode} -> {active_sig} (releasing inactive weights)...", flush=True)
        try:
            http_json("POST", "/free", {"unload_models": True, "free_memory": True}, timeout=10)
        except Exception:
            pass
    else:
        try:
            http_json("POST", "/free", {"unload_models": False, "free_memory": True}, timeout=6)
        except Exception:
            pass
    last_mode_flag.write_text(active_sig, encoding="utf-8")

    in_dir = COMFY_DIR / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    copied_names = []
    for idx, img_p in enumerate(images):
        cname = f"{prefix}_in_{idx}.png"
        upscaled = False
        if is_ref:
            try:
                upscaled = sr_upscale_reference(Path(img_p), in_dir / cname)
            except Exception as e:
                print(f"[STUDIO] Reference SR skipped ({e})", flush=True)
        if upscaled:
            print(f"[STUDIO-V2] Reference <Picture {idx + 1}> upscaled 2x (Real-ESRGAN) for sharper identity", flush=True)
        else:
            shutil.copy2(img_p, in_dir / cname)
        copied_names.append(cname)

    staged_videos = []
    if model_id == "minimax_h3_ref2va":
        for v_idx, vid_p in enumerate(videos[:3]):
            vname = f"{prefix}_refvid_{v_idx}.mp4"
            cap_f = frame_len if (is_guide_latent_task and v_idx == 0) else None
            stage_video_24fps(Path(vid_p), in_dir / vname, exact_frames=cap_f)
            staged_videos.append((vname, has_audio_stream(in_dir / vname)))

    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_file, "weight_dtype": "default"}},
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_file, "type": "minimax", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    }

    # Layer Singularity V2 BF16 (Rank-351) on general & VFX modes; keep Character Swap v1.1 undiluted (no East-Asian prior bias)
    model_ref = ["1", 0]
    active_loras_desc = []
    if not is_char_swap:
        sing_strength = 0.35 if is_vfx_edit else (0.85 if is_ref else 0.75)
        wf["150"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": SINGULARITY_V2_LORA, "strength_model": sing_strength},
        }
        model_ref = ["150", 0]
        active_loras_desc.append(f"SingularityV2({sing_strength})")
        _raw_p_check = (str(job.get("prompt", "")) + " " + str(prompt_txt)).lower()
        if bool(job.get("marvel_dc_lora", False)) or any(kw in _raw_p_check for kw in MARVEL_DC_KEYWORDS):
            _mdc_dst = models_root / "loras" / MARVEL_DC_ULTRA_LORA
            if not _mdc_dst.is_file() or _mdc_dst.stat().st_size < 500_000_000:
                _mdc_dst.parent.mkdir(parents=True, exist_ok=True)
                print("[STUDIO] Auto-downloading Marvel & DC Ultra DoRA Rank-64 from GitHub Release...", flush=True)
                subprocess.run(["curl", "-L", "--fail", "-sS", MARVEL_DC_ULTRA_URL, "-o", str(_mdc_dst)], check=True)
            _mdc_str = float(job.get("marvel_dc_lora_strength", 0.72))
            wf["159"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": MARVEL_DC_ULTRA_LORA, "strength_model": _mdc_str},
            }
            model_ref = ["159", 0]
            active_loras_desc.append(f"MarvelDCUltraDoRA-R64({_mdc_str})")
    base_for_p2 = model_ref

    if turbo_lora_file:
        wf["151"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": turbo_lora_file, "strength_model": 1.0},
        }
        model_ref = ["151", 0]
        active_loras_desc.append(f"{turbo_lora_file}(1.0)")

    task_lora_name = CHAR_SWAP_V11_LORA if is_char_swap else (VFX_EDIT_V10_LORA if is_vfx_edit else None)
    task_strength_p1 = 1.18 if (is_char_swap and turbo_lora_file) else 1.0
    if task_lora_name:
        wf["152"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": task_lora_name, "strength_model": task_strength_p1},
        }
        model_ref = ["152", 0]
        active_loras_desc.append(f"{task_lora_name}({task_strength_p1})")

    wf["16"] = {
        "class_type": "MiniMaxH3SigmaShift",
        "inputs": {"model": model_ref, "shift_video": shift_video, "shift_audio": shift_audio},
    }
    model_ref = ["16", 0]

    # Use 2-Stage Native 24-Channel 3D Latent Upscaler (`h3_upscaler_lms_v0.1`) + LMS Sharpness Refiner on Guide-Latent tasks
    # 2-stage pyramid (low-res pass + latent upscale) only in Turbo; quality modes render the full canvas directly
    use_latent_2pass = is_guide_latent_task and bool(turbo_lora_file) and (gen_w * gen_h > 620_000) and not use_ic2k
    pass1_w, pass1_h = compute_pass1_pyramid_canvas(gen_w, gen_h) if use_latent_2pass else (gen_w, gen_h)

    if use_controlnet:
        wf["17"] = {"class_type": "ModelPatchLoader", "inputs": {"name": controlnet_patch_name}}
        cn_end_pct = 1.0 if model_id == "minimax_h3_inpaint" else float(job.get("control_end_percent", 0.86))
        cn_inputs = {
            "model": model_ref,
            "model_patch": ["17", 0],
            "vae": ["3", 0],
            "strength": control_strength,
            "start_percent": 0.0,
            "end_percent": cn_end_pct,
        }
        if model_id == "minimax_h3_controlnet":
            ctrl_src = remote_control_video or (videos[0] if videos else None)
            if not ctrl_src:
                sys.exit("Motion-Control mode requires a control/motion video!")
            ctrl_name = f"{prefix}_ctrl.mp4"
            stage_video_24fps(Path(ctrl_src), in_dir / ctrl_name)
            wf["50"] = {"class_type": "LoadVideo", "inputs": {"file": ctrl_name}}
            wf["51"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["50", 0]}}
            if control_preprocess == "auto_sdpose":
                print("[STUDIO] 🦴 Extracting 134-point WholeBody Pose (Body + 42 Finger Joints + 68 Facial Landmarks) via SDPose + RT-DETR...", flush=True)
                wf["60"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdpose_wholebody_fp16.safetensors"}}
                wf["61"] = {"class_type": "UNETLoader", "inputs": {"unet_name": "rt_detr_v4-x-hgnet_fp16.safetensors", "weight_dtype": "default"}}
                wf["62"] = {
                    "class_type": "RTDETR_detect",
                    "inputs": {"model": ["61", 0], "image": ["51", 0], "threshold": 0.45, "class_name": "person", "max_detections": 2},
                }
                wf["63"] = {
                    "class_type": "SDPoseKeypointExtractor",
                    "inputs": {"model": ["60", 0], "vae": ["60", 2], "image": ["51", 0], "batch_size": 16, "bboxes": ["62", 0]},
                }
                wf["64"] = {
                    "class_type": "SDPoseDrawKeypoints",
                    "inputs": {
                        "keypoints": ["63", 0],
                        "draw_body": True,
                        "draw_hands": True,
                        "draw_face": True,
                        "draw_feet": True,
                        "stick_width": 4,
                        "face_point_size": 2,
                        "score_threshold": 0.45,
                        "draw_head": True,
                    },
                }
                cn_inputs["control_video"] = ["64", 0]
            elif control_preprocess == "auto_canny":
                wf["52"] = {"class_type": "Canny", "inputs": {"image": ["51", 0], "low_threshold": 0.25, "high_threshold": 0.65}}
                cn_inputs["control_video"] = ["52", 0]
            else:
                cn_inputs["control_video"] = ["51", 0]
        elif model_id == "minimax_h3_inpaint":
            src_vid = videos[0] if videos else remote_control_video
            if not src_vid or not remote_mask:
                sys.exit("Video Inpaint mode requires both a source video and a mask video/image!")
            src_name = f"{prefix}_inpaint_src.mp4"
            stage_video_24fps(Path(src_vid), in_dir / src_name)
            wf["50"] = {"class_type": "LoadVideo", "inputs": {"file": src_name}}
            wf["51"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["50", 0]}}
            cn_inputs["source_video"] = ["51", 0]

            mp = Path(remote_mask)
            if mp.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
                m_name = f"{prefix}_inpaint_mask.mp4"
                stage_video_24fps(mp, in_dir / m_name)
                wf["53"] = {"class_type": "LoadVideo", "inputs": {"file": m_name}}
                wf["54"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["53", 0]}}
                wf["55"] = {"class_type": "ImageToMask", "inputs": {"image": ["54", 0], "channel": "red"}}
            else:
                m_name = f"{prefix}_inpaint_mask.png"
                shutil.copy2(mp, in_dir / m_name)
                wf["54"] = {"class_type": "LoadImage", "inputs": {"image": m_name}}
                wf["55"] = {"class_type": "ImageToMask", "inputs": {"image": ["54", 0], "channel": "red"}}
            cn_inputs["mask"] = ["55", 0]

        wf["18"] = {"class_type": "MiniMaxH3FunControlNetApply", "inputs": cn_inputs}
        model_ref = ["18", 0]

    # Native 1-Pass Long-Video Denoising (30s, 40s, 50s, 60s..150s in ONE continuous AV latent tensor, ZERO FFmpeg segment stitching!)
    if frame_len > 362:
        seq_steps = max(1, steps // 2)
        wf["19"] = {
            "class_type": "MiniMaxH3ContextWindows",
            "inputs": {
                "model": model_ref,
                "context_length": 311,
                "context_overlap": 73,
                "fuse_method": "pyramid",
                "freenoise": False,
                "split_conds_to_windows": False,
                "sequential_steps": seq_steps,
                "carry_frames": 39,
            },
        }
        model_ref = ["19", 0]
        active_loras_desc.append(f"SinglePass1Luot(311f/ov73f/seq{seq_steps})")

    positive_cond_ref = ["5", 0]
    wants_new_speech = "<d>[" in prompt_txt

    if is_ref:
        if not is_guide_latent_task and job.get("auto_context_ir", True) and (copied_names or staged_videos):
            prompt_txt = wrap_ref2va_context_ir(prompt_txt, len(copied_names), len(staged_videos))
        elif is_vfx_edit and not prompt_txt.lower().startswith("vfx_edit:"):
            prompt_txt = f"vfx_edit: {prompt_txt}"

        use_max_ref = (not turbo_lora_file) and (1 <= len(copied_names) <= 2) and (frame_len <= 243) and (is_guide_latent_task or not staged_videos)
        ref_size_mode = "max" if use_max_ref else "match"
        cond_inputs = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "prompt": prompt_txt,
            "width": pass1_w,
            "height": pass1_h,
            "length": frame_len,
            "ref_image_size": ref_size_mode,
        }
        for idx, cname in enumerate(copied_names[:9]):
            nid = str(30 + idx)
            wf[nid] = {"class_type": "LoadImage", "inputs": {"image": cname}}
            cond_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]

        if is_guide_latent_task:
            # Guide-Latent conditioning (`MiniMaxH3AddGuide` at frame_idx=0):
            # Does NOT send source video into `ref_videos` (eliminating original identity leak!)
            vname, has_aud = staged_videos[0]
            wf["40"] = {"class_type": "LoadVideo", "inputs": {"file": vname}}
            wf["41"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["40", 0]}}
            wf["5"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond_inputs}
            guide_inputs = {
                "positive": ["5", 0],
                "vae": ["3", 0],
                "latent": ["5", 1],
                "image": ["41", 0],
                "frame_idx": 0,
            }
            if has_aud and job.get("reuse_video_audio", True) and not wants_new_speech:
                guide_inputs["audio_vae"] = ["4", 0]
                guide_inputs["audio"] = ["41", 1]
            wf["48"] = {"class_type": "MiniMaxH3AddGuide", "inputs": guide_inputs}
            positive_cond_ref = ["48", 0]
        else:
            for v_idx, (vname, has_aud) in enumerate(staged_videos[:3]):
                nid_lv = str(40 + v_idx * 2)
                nid_gv = str(41 + v_idx * 2)
                wf[nid_lv] = {"class_type": "LoadVideo", "inputs": {"file": vname}}
                wf[nid_gv] = {"class_type": "GetVideoComponents", "inputs": {"video": [nid_lv, 0]}}
                cond_inputs[f"ref_videos.ref_video_{v_idx}"] = [nid_gv, 0]
                if has_aud and job.get("reuse_video_audio", True):
                    cond_inputs[f"ref_video_audios.ref_video_audio_{v_idx}"] = [nid_gv, 1]
            wf["5"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond_inputs}
            positive_cond_ref = ["5", 0]
            anchor_f0 = job.get("anchor_first_frame_image")
            if anchor_f0 and Path(anchor_f0).is_file():
                aname = f"{prefix}_anchor_f0.png"
                shutil.copy2(anchor_f0, in_dir / aname)
                wf["47"] = {"class_type": "LoadImage", "inputs": {"image": aname}}
                wf["48"] = {
                    "class_type": "MiniMaxH3AddGuide",
                    "inputs": {
                        "positive": positive_cond_ref,
                        "vae": ["3", 0],
                        "latent": ["5", 1],
                        "image": ["47", 0],
                        "frame_idx": 0,
                    },
                }
                positive_cond_ref = ["48", 0]
    else:
        cond_inputs = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": prompt_txt,
            "width": pass1_w,
            "height": pass1_h,
            "length": frame_len,
        }
        if len(copied_names) >= 1:
            wf["30"] = {"class_type": "LoadImage", "inputs": {"image": copied_names[0]}}
            if job.get("fl2va_single_role") == "last" and len(copied_names) == 1:
                cond_inputs["last_frame"] = ["30", 0]
            else:
                cond_inputs["first_frame"] = ["30", 0]
        if len(copied_names) >= 2:
            wf["31"] = {"class_type": "LoadImage", "inputs": {"image": copied_names[1]}}
            cond_inputs["last_frame"] = ["31", 0]
        wf["5"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": cond_inputs}
        positive_cond_ref = ["5", 0]

    wf.update(
        {
            "6": {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": positive_cond_ref}},
            "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler_name}},
            "10": {
                "class_type": "BasicScheduler",
                "inputs": {"model": model_ref, "scheduler": scheduler_name, "steps": steps, "denoise": 1.0},
            },
            "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
            "12": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["11", 0],
                    "guider": ["6", 0],
                    "sampler": ["9", 0],
                    "sigmas": ["10", 0],
                    "latent_image": ["5", 1],
                },
            },
        }
    )

    final_latent_ref = ["12", 1]

    # Stage 2: Native 24-Channel 3D Latent Upscaler (`h3_upscaler_lms_v0.1`) + LMS Generative Micro-Detail Refinement
    if use_latent_2pass:
        print(
            f"[STUDIO-V2] 🔬 Activating Stage-2 Native 24-Ch 3D Latent Upscaler ({pass1_w}x{pass1_h} -> {gen_w}x{gen_h}) + LMS Sharpness Refiner...",
            flush=True,
        )
        # Build Pass-2 DMD + Task + LMS model chain
        p2_model = base_for_p2
        wf["70"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": p2_model, "lora_name": DMD_8STEP_REF_LORA, "strength_model": 1.0},
        }
        p2_model = ["70", 0]
        if task_lora_name:
            wf["71"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": p2_model, "lora_name": task_lora_name, "strength_model": 1.05 if is_char_swap else 1.0},
            }
            p2_model = ["71", 0]
        lms_str = 0.65 if is_char_swap else 0.55
        wf["72"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": p2_model, "lora_name": LMS_REFINER_LORA, "strength_model": lms_str},
        }
        wf["73"] = {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": ["72", 0], "shift_video": 12.0, "shift_audio": 3.0},
        }
        p2_model = ["73", 0]
        if frame_len > 362:
            wf["73b"] = {
                "class_type": "MiniMaxH3ContextWindows",
                "inputs": {
                    "model": p2_model,
                    "context_length": 311,
                    "context_overlap": 73,
                    "fuse_method": "pyramid",
                    "freenoise": False,
                    "split_conds_to_windows": False,
                    "sequential_steps": 1,
                    "carry_frames": 39,
                },
            }
            p2_model = ["73b", 0]

        wf["74"] = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": LATENT_UPSCALER_LMS}}
        wf["75"] = {
            "class_type": "MiniMaxH3LatentUpscaleWithModel",
            "inputs": {"model": ["74", 0], "samples": ["12", 1], "width": gen_w, "height": gen_h},
        }

        p2_cond_inputs = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "prompt": prompt_txt + "\nEnhance this video with sharp, crisp details while preserving a natural photorealistic appearance.",
            "width": gen_w,
            "height": gen_h,
            "length": frame_len,
            "ref_image_size": "match",
        }
        for idx in range(len(copied_names[:9])):
            p2_cond_inputs[f"ref_images.ref_image_{idx}"] = [str(30 + idx), 0]
        wf["76"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": p2_cond_inputs}

        vname, has_aud = staged_videos[0]
        p2_guide = {
            "positive": ["76", 0],
            "vae": ["3", 0],
            "latent": ["75", 0],
            "image": ["41", 0],
            "frame_idx": 0,
        }
        if has_aud and job.get("reuse_video_audio", True) and not wants_new_speech:
            p2_guide["audio_vae"] = ["4", 0]
            p2_guide["audio"] = ["41", 1]
        wf["77"] = {"class_type": "MiniMaxH3AddGuide", "inputs": p2_guide}
        wf["78"] = {"class_type": "BasicGuider", "inputs": {"model": p2_model, "conditioning": ["77", 0]}}
        wf["79"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["80"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.9035, 0.6316, 0.3158, 0.0000"}}
        wf["81"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed + 1}}
        wf["82"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["81", 0],
                "guider": ["78", 0],
                "sampler": ["79", 0],
                "sigmas": ["80", 0],
                "latent_image": ["75", 0],
            },
        }
        final_latent_ref = ["82", 1]
        active_loras_desc.append(f"Stage2_Latent3D+LMS({lms_str})")

    audio_out_ref = ["8", 0]
    wf["7"] = {"class_type": "VAEDecode", "inputs": {"samples": final_latent_ref, "vae": ["3", 0]}}
    if is_guide_latent_task and staged_videos and staged_videos[0][1] and job.get("reuse_video_audio", True) and not wants_new_speech:
        # Preserve lossless original guide audio directly when no new spoken dialogue was requested
        audio_out_ref = ["41", 1]
    else:
        wf["8"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": final_latent_ref, "vae": ["4", 0]}}

    wf["13"] = {"class_type": "CreateVideo", "inputs": {"images": ["7", 0], "audio": audio_out_ref, "fps": 24.0}}

    if use_ic2k:
        print(
            f"[STUDIO-V2] 🔬 Activating Open-H3-Regenerate-2K-IC ({gen_w}x{gen_h} draft -> {ic_w}x{ic_h}, HyperFlow up3 + LMS Sharp)...",
            flush=True,
        )
        ic_base = ["1", 0]
        if unet_file != ref_unet_file:
            wf["200"] = {"class_type": "UNETLoader", "inputs": {"unet_name": ref_unet_file, "weight_dtype": "default"}}
            ic_base = ["200", 0]
        wf["201"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ic_base, "lora_name": HYPERFLOW_8STEP_PRUNED, "strength_model": 1.0}}
        wf["202"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["201", 0], "lora_name": LMS_REFINER_LORA, "strength_model": 1.0}}
        wf["203"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["202", 0], "lora_name": IC2K_LORA, "strength_model": 1.0}}
        wf["204"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["203", 0], "shift_video": 12.0, "shift_audio": 3.0}}
        caption = prompt_txt
        for trig in ("body_swap:", "vfx_edit:"):
            if caption.lower().startswith(trig):
                caption = caption[len(trig):].strip()
        wf["206"] = {"class_type": "OpenH3ICPrompt", "inputs": {"caption": caption[:4000]}}
        ic_cond = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": ["206", 0],
            "width": ic_w,
            "height": ic_h,
            "length": frame_len,
            "ref_image_size": "match",
            "ref_videos.ref_video_0": ["7", 0],
        }
        if is_ref:
            for idx in range(len(copied_names[:8])):
                ic_cond[f"ref_images.ref_image_{idx}"] = [str(30 + idx), 0]
        wf["207"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": ic_cond}
        wf["208"] = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": LATENT_UPSCALER_3D_V1}}
        wf["209"] = {
            "class_type": "MiniMaxH3LatentUpscaleWithModel",
            "inputs": {"model": ["208", 0], "samples": final_latent_ref, "width": ic_w, "height": ic_h},
        }
        wf["210"] = {"class_type": "OpenH3ICComposeLatent", "inputs": {"video_latent": ["209", 0], "reference_latent": ["207", 1], "pin_audio": True}}
        wf["211"] = {"class_type": "OpenH3ICSigmas", "inputs": {"sampler": job.get("ic2k_sampler", "up3"), "custom_sigmas": ""}}
        wf["212"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed + 7}}
        wf["213"] = {"class_type": "BasicGuider", "inputs": {"model": ["204", 0], "conditioning": ["207", 0]}}
        wf["214"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["215"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {"noise": ["212", 0], "guider": ["213", 0], "sampler": ["214", 0], "sigmas": ["211", 0], "latent_image": ["210", 0]},
        }
        wf["216"] = {"class_type": "VAEDecode", "inputs": {"samples": ["215", 0], "vae": ["3", 0]}}
        wf["13"]["inputs"]["images"] = ["216", 0]
        active_loras_desc.append("Open-H3-Regenerate-2K-IC")
    wf["14"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["13", 0],
            "filename_prefix": prefix,
            "format": "mp4",
            "format.codec": "h264",
            "format.codec.encoding": "re-encode",
            "format.codec.encoding.crf": 14.0,
        },
    }

    canvas_str = f"{pass1_w}x{pass1_h}->{gen_w}x{gen_h}" if use_latent_2pass else f"{gen_w}x{gen_h}"
    if use_ic2k:
        canvas_str += f"->IC2K {ic_w}x{ic_h}"
    print(
        f"[STUDIO-V2] Submitting {model_id} | mode={speed_mode} ({steps} steps, sched={scheduler_name}, stack={'+'.join(active_loras_desc)}) | canvas={canvas_str} -> {target_w}x{target_h} | frames={frame_len}",
        flush=True,
    )
    sub = http_json("POST", "/prompt", {"prompt": wf}, timeout=30)
    prompt_id = sub["prompt_id"]

    pos = start_offset
    while True:
        time.sleep(2.5)
        if log_path.exists():
            raw = log_path.read_bytes()
            if len(raw) > pos:
                chunk = raw[pos:].decode("utf-8", errors="replace")
                pos = len(raw)
                for line in chunk.replace("\r", "\n").splitlines():
                    if any(k in line for k in ("%|", "Prompt executed", "Error", "Exception", "Traceback", "Model Init")):
                        print(f"[PROGRESS] {line.strip()[-130:]}", flush=True)

        hist = http_json("GET", f"/history/{prompt_id}", timeout=20)
        if prompt_id in hist:
            status = hist[prompt_id].get("status", {})
            if status.get("status_str") == "error":
                sys.exit(f"ComfyUI execution error: {status}")
            break

    matches = sorted(glob.glob(str(COMFY_DIR / "output" / f"{prefix}*.mp4")))
    if not matches:
        matches = sorted(glob.glob(str(COMFY_DIR / "output" / "**" / f"{prefix}*"), recursive=True))
    if not matches:
        sys.exit("SaveVideo produced no MP4 output!")

    raw_mp4 = Path(matches[-1])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if use_ic2k:
        # Already regenerated at 2K by the IC pass: no Lanczos / Real-ESRGAN post-upscale
        tmp = out_mp4.with_name(f".{out_mp4.stem}.{os.getpid()}.writing.mp4")
        shutil.copy2(raw_mp4, tmp)
        os.replace(tmp, out_mp4)
        print(f"[STUDIO_DONE] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    base_mp4 = (
        out_mp4.with_name(f".{out_mp4.stem}.{os.getpid()}.base.mp4")
        if (job.get("upscale_2k") or job.get("upscale_4k"))
        else out_mp4.with_name(f".{out_mp4.stem}.{os.getpid()}.writing.mp4")
    )
    exact_req_frames = max(5, int(round(req_duration * 24.0)))
    need_exact_trim = frame_len > 362 and abs(frame_len - exact_req_frames) >= 2
    if (gen_w, gen_h) != (target_w, target_h) or need_exact_trim:
        print(f"[STUDIO] Mastering single-pass {gen_w}x{gen_h} ({frame_len}f) -> {target_w}x{target_h} ({exact_req_frames if need_exact_trim else frame_len}f)...", flush=True)
        ff_cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(raw_mp4)]
        if (gen_w, gen_h) != (target_w, target_h):
            ff_cmd += ["-vf", f"scale={target_w}:{target_h}:flags=lanczos,unsharp=3:3:0.25:3:3:0.0"]
        if need_exact_trim:
            ff_cmd += ["-frames:v", str(exact_req_frames), "-af", f"apad=whole_dur={req_duration:.3f},atrim=0:{req_duration:.3f},asetpts=PTS-STARTPTS"]
            ff_aud = ["-c:a", "aac", "-ar", "32000", "-ac", "2", "-b:a", "192k"]
        else:
            ff_aud = ["-c:a", "copy"]
        ff_cmd += [
            "-c:v", "libx264", "-preset", "medium", "-tune", "film", "-crf", "14", "-pix_fmt", "yuv420p",
            *ff_aud, "-movflags", "+faststart", str(base_mp4),
        ]
        subprocess.run(ff_cmd, check=True)
    else:
        shutil.copy2(raw_mp4, base_mp4)

    if job.get("upscale_2k") or job.get("upscale_4k"):
        upscale_mp4_to_2k_ai(base_mp4, out_mp4, upscale_4k=bool(job.get("upscale_4k")))
        base_mp4.unlink(missing_ok=True)
    else:
        os.replace(base_mp4, out_mp4)

    print(f"[STUDIO_DONE] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def _auto_split_30s_prompt(raw: str) -> tuple[str, str]:
    """Fallback splitter when a single 30s prompt is submitted without explicit prompt_part1/prompt_part2."""
    p1 = raw + "\nFocus exclusively on the opening 0 to 15 seconds of the sequence."
    p2 = raw + "\nContinue seamlessly from the 15-second midpoint through the 30-second climax."
    return p1, p2


def run_minimax_h3_30s_chained(job: dict):
    """
    Exact 30.00-second (720 frames @ 24.000 FPS) Seamless 2-Part Blockbuster Pipeline:
      - Part 1 (0.00s..14.92s): 362 frames generated (frames 0..357 = 358 frames kept)
      - Anchor: Frame 358 of Part 1 pinned at frame_idx=0 of Part 2 via MiniMaxH3AddGuide while keeping all <Picture 1..N> references locked!
      - Part 2 (14.92s..30.00s): 362 frames generated (all 362 frames kept -> 358 + 362 = 720 frames = exact 30.000000s!)
      - Audio: 40ms triangular crossfade across the boundary + exact 30.000000s stereo master
      - Final AI Super-Resolution (2K 2560x1440 or 4K UHD 3840x2160) across all 720 frames.
    """
    out_mp4 = Path(job["remote_out"])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    work_tmp = Path(f"/tmp/h3_chain30_{job['job_id']}")
    work_tmp.mkdir(parents=True, exist_ok=True)

    p1_prompt = (job.get("prompt_part1") or "").strip()
    p2_prompt = (job.get("prompt_part2") or "").strip()
    if not p1_prompt or not p2_prompt:
        p1_prompt, p2_prompt = _auto_split_30s_prompt(job["prompt"])

    part1_mp4 = work_tmp / "part1_362f.mp4"
    part2_mp4 = work_tmp / "part2_362f.mp4"
    anchor_png = work_tmp / "part1_f358_anchor.png"
    stitched_mp4 = work_tmp / "stitched_720f_30s.mp4"

    r_vids = job.get("remote_videos") or []
    is_dual_vid_vfx = (len(job.get("remote_images") or []) == 0) and (len(r_vids) >= 2)

    print("[CHAIN_PART] 1/2 | Rendering Part 1 (00.00s -> 15.00s • 362 frames)...", flush=True)
    j1 = dict(job)
    j1["job_id"] = f"{job['job_id']}_p1"
    j1["duration"] = 15.0
    j1["prompt"] = p1_prompt
    if is_dual_vid_vfx:
        j1["remote_videos"] = [r_vids[0]]
    j1["upscale_2k"] = False
    j1["upscale_4k"] = False
    j1["remote_out"] = str(part1_mp4)
    run_minimax_h3(j1)

    # Extract exact pixel frame 358 of Part 1 to anchor frame 0 of Part 2 seamlessly
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(part1_mp4),
            "-vf", "select='eq(n\\,358)'", "-vsync", "0", "-frames:v", "1", str(anchor_png),
        ],
        check=True,
    )
    if not anchor_png.is_file():
        sys.exit("Failed to extract anchor frame 358 from Part 1!")

    # Save a ready-to-watch copy of Part 1 (0-15s) immediately
    p1_pub = out_mp4.parent / f"{job['job_id']}_Hiep1_15s.mp4"
    shutil.copy2(part1_mp4, p1_pub)

    print("[CHAIN_PART] 2/2 | Rendering Part 2 (15.00s -> 30.00s • Dual Character Lock)...", flush=True)
    j2 = dict(job)
    j2["job_id"] = f"{job['job_id']}_p2"
    j2["duration"] = 15.0
    j2["prompt"] = p2_prompt
    j2["seed"] = int(job.get("seed", 20261208)) + 101
    if is_dual_vid_vfx:
        j2["remote_videos"] = [r_vids[1]]
    elif job.get("chain_anchor", True):
        j2["anchor_first_frame_image"] = str(anchor_png)
    if j2.get("model") == "minimax_h3_fl2va":
        j2["remote_images"] = [str(anchor_png)]
        j2["fl2va_single_role"] = "first"
    j2["upscale_2k"] = False
    j2["upscale_4k"] = False
    j2["remote_out"] = str(part2_mp4)
    run_minimax_h3(j2)

    print("[STUDIO-30S] Stitching exact 720 frames (358 + 362 = 30.000s @ 24.000 FPS) + seamless stereo audio...", flush=True)
    has_a1 = has_audio_stream(part1_mp4)
    has_a2 = has_audio_stream(part2_mp4)
    if has_a1 and has_a2:
        fc = (
            "[0:v]trim=start_frame=0:end_frame=358,setpts=PTS-STARTPTS[v0];"
            "[1:v]trim=start_frame=0:end_frame=362,setpts=PTS-STARTPTS[v1];"
            "[v0][v1]concat=n=2:v=1:a=0[v];"
            "[0:a]atrim=0:14.956667,asetpts=PTS-STARTPTS[a0];"
            "[1:a]atrim=0:15.083333,asetpts=PTS-STARTPTS[a1];"
            "[a0][a1]acrossfade=d=0.04:c1=tri:c2=tri,apad,atrim=0:30.0,asetpts=PTS-STARTPTS[a]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(part1_mp4), "-i", str(part2_mp4),
                "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
                "-r", "24", "-frames:v", "720",
                "-c:v", "libx264", "-preset", "fast", "-crf", "13", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "32000", "-ac", "2", "-b:a", "192k",
                "-movflags", "+faststart", str(stitched_mp4),
            ],
            check=True,
        )
    else:
        fc = (
            "[0:v]trim=start_frame=0:end_frame=358,setpts=PTS-STARTPTS[v0];"
            "[1:v]trim=start_frame=0:end_frame=362,setpts=PTS-STARTPTS[v1];"
            "[v0][v1]concat=n=2:v=1:a=0[v]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(part1_mp4), "-i", str(part2_mp4),
                "-filter_complex", fc, "-map", "[v]",
                "-r", "24", "-frames:v", "720",
                "-c:v", "libx264", "-preset", "fast", "-crf", "13", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(stitched_mp4),
            ],
            check=True,
        )

    if job.get("upscale_2k") or job.get("upscale_4k"):
        upscale_mp4_to_2k_ai(stitched_mp4, out_mp4, upscale_4k=bool(job.get("upscale_4k")))
    else:
        os.replace(stitched_mp4, out_mp4)

    shutil.rmtree(work_tmp, ignore_errors=True)
    print(f"[STUDIO_DONE] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def run_minimax_h3_multipart_chained(job: dict):
    """Generalized N-part (45s, 60s, ..., 180s) seamless 15s-per-part MiniMax H3 BF16 chain with Frame-358 MiniMaxH3AddGuide continuity."""
    req_dur = float(job.get("duration", 45.0))
    n_parts = max(2, int(math.ceil(req_dur / 15.0 - 1e-3)))
    total_target_frames = max(24, int(round(req_dur * 24.0)))
    out_mp4 = Path(job["remote_out"])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    work_tmp = Path(f"/tmp/h3_chainN_{job['job_id']}")
    work_tmp.mkdir(parents=True, exist_ok=True)

    part_files: list[Path] = []
    base_seed = int(job.get("seed", 20261211))

    base_prompt = job["prompt"].strip()
    if job.get("expert_ai_director", True):
        try:
            import expert_director

            job_for_dir = dict(job, duration=15.0)
            base_prompt = expert_director.compile_expert_prompt(job_for_dir)
            print("[COMPILED_EN_PROMPT_JSON] " + json.dumps({"prompt": base_prompt}, ensure_ascii=False), flush=True)
        except Exception as e:
            print(f"[DIRECTOR] Warning: AI Director fallback ({e})", flush=True)

    try:
        for p_idx in range(n_parts):
            t_s = p_idx * 15
            t_e = min(int(round(req_dur)), (p_idx + 1) * 15)
            print(f"[CHAIN_PART] {p_idx + 1}/{n_parts} | Rendering Part {p_idx + 1}/{n_parts} ({t_s:02d}s -> {t_e:02d}s • 362 frames)...", flush=True)
            p_mp4 = work_tmp / f"part_{p_idx + 1}.mp4"
            jp = dict(job)
            jp["job_id"] = f"{job['job_id']}_p{p_idx + 1}"
            jp["duration"] = 15.0
            jp["seed"] = base_seed + p_idx * 101
            jp["expert_ai_director"] = False
            jp["prompt"] = base_prompt + f"\nFocus seamlessly on segment {p_idx + 1} of {n_parts} ({t_s}s to {t_e}s)."
            jp["upscale_2k"] = False
            jp["upscale_4k"] = False
            jp["remote_out"] = str(p_mp4)
            if p_idx > 0:
                anchor_png = work_tmp / f"anchor_{p_idx}.png"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(part_files[-1]),
                        "-vf", "select='eq(n\\,358)'", "-vsync", "0", "-frames:v", "1", str(anchor_png),
                    ],
                    check=True,
                )
                if job.get("chain_anchor", True) and anchor_png.is_file():
                    jp["anchor_first_frame_image"] = str(anchor_png)
                if jp.get("model") == "minimax_h3_fl2va" and anchor_png.is_file():
                    jp["remote_images"] = [str(anchor_png)]
                    jp["fl2va_single_role"] = "first"
            run_minimax_h3(jp)
            part_files.append(p_mp4)

        print(f"[STUDIO-30S] Stitching {n_parts} parts -> exact {total_target_frames} frames ({req_dur:.1f}s @ 24fps)...", flush=True)
        stitched_mp4 = work_tmp / "stitched_multi.mp4"
        ff_in = []
        v_filters = []
        all_have_aud = all(has_audio_stream(p) for p in part_files)
        for i, p in enumerate(part_files):
            ff_in += ["-i", str(p)]
            end_f = 358 if i < n_parts - 1 else 362
            v_filters.append(f"[{i}:v]trim=start_frame=0:end_frame={end_f},setpts=PTS-STARTPTS[v{i}];")
        v_cat = "".join(f"[v{i}]" for i in range(n_parts)) + f"concat=n={n_parts}:v=1:a=0[v]"

        if all_have_aud:
            a_filters = []
            for i in range(n_parts):
                adur = "14.916667" if i < n_parts - 1 else "15.083333"
                a_filters.append(f"[{i}:a]atrim=0:{adur},asetpts=PTS-STARTPTS[a{i}];")
            a_cat = "".join(f"[a{i}]" for i in range(n_parts)) + f"concat=n={n_parts}:v=0:a=1,apad,atrim=0:{req_dur:.3f},asetpts=PTS-STARTPTS[a]"
            fc = "".join(v_filters) + v_cat + ";" + "".join(a_filters) + a_cat
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", *ff_in,
                    "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
                    "-r", "24", "-frames:v", str(total_target_frames),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "13", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "32000", "-ac", "2", "-b:a", "192k",
                    "-movflags", "+faststart", str(stitched_mp4),
                ],
                check=True,
            )
        else:
            fc = "".join(v_filters) + v_cat
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", *ff_in,
                    "-filter_complex", fc, "-map", "[v]",
                    "-r", "24", "-frames:v", str(total_target_frames),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "13", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(stitched_mp4),
                ],
                check=True,
            )

        if job.get("upscale_2k") or job.get("upscale_4k"):
            upscale_mp4_to_2k_ai(stitched_mp4, out_mp4, upscale_4k=bool(job.get("upscale_4k")))
        else:
            os.replace(stitched_mp4, out_mp4)
        print(f"[STUDIO_DONE] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


WAN22_NEG_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def align_16_wan_canvas(target_w: int, target_h: int, max_pixels: int = 1280 * 720) -> tuple[int, int]:
    """Snap resolution to Wan 2.2 16px latent grid within 720p max_pixels budget."""
    s = 1.0 if (target_w * target_h <= max_pixels) else math.sqrt(max_pixels / max(1, target_w * target_h))
    cw = max(256, int(round((target_w * s) / 16.0)) * 16)
    ch = max(256, int(round((target_h * s) / 16.0)) * 16)
    return cw, ch


def stage_video_16fps(src_video: Path, dst_video: Path, exact_frames: int | None = None):
    """Normalize input control/source video to 16fps H.264 yuv420p for Wan 2.2."""
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(src_video),
        "-r", "16", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
    ]
    if exact_frames is not None:
        cmd += ["-frames:v", str(exact_frames)]
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2",
        str(dst_video),
    ]
    subprocess.run(cmd, check=True)


def _create_vace_frame0_continuation_pair(anchor_png: Path, length: int, w: int, h: int, ctrl_mp4: Path, mask_mp4: Path):
    """Build an 81-frame VACE continuation control video (frame 0 = anchor_png, frames 1..N-1 = #808080 gray) and mask (frame 0 = black 0, frames 1..N-1 = white 255)."""
    import cv2
    import numpy as np

    im = cv2.imread(str(anchor_png), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"Cannot read anchor frame: {anchor_png}")
    if (im.shape[1], im.shape[0]) != (w, h):
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LANCZOS4)

    gray_rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    black_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    white_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    f0_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    for out_p, f0, rest in ((ctrl_mp4, f0_rgb, gray_rgb), (mask_mp4, black_rgb, white_rgb)):
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "16", "-i", "-",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv420p",
                str(out_p),
            ],
            stdin=subprocess.PIPE,
        )
        proc.stdin.write(f0.tobytes())
        rest_bytes = rest.tobytes()
        for _ in range(length - 1):
            proc.stdin.write(rest_bytes)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"Failed to encode continuation helper {out_p}")


def try_add_mmaudio_foley(silent_mp4: Path, prompt_en: str, duration_sec: float, seed: int) -> bool:
    """If MMAudio (/content/MMAudio) is installed on Colab, synthesize synchronized 44.1kHz stereo Foley & ambience and mux into silent_mp4."""
    mmaudio_dir = Path("/content/MMAudio")
    if not (mmaudio_dir / "demo.py").is_file() or has_audio_stream(silent_mp4):
        return False
    tmp_aud_dir = Path(f"/tmp/mmaudio_{seed}_{int(time.time())}")
    tmp_aud_dir.mkdir(parents=True, exist_ok=True)
    try:
        print("[STUDIO-AUDIO] 🔊 Đang tạo âm thanh vòm Stereo 44.1kHz đồng bộ chuyển động bằng MMAudio Large v2...", flush=True)
        free_comfy_vram_until(10240)
        clean_p = " ".join(prompt_en.split())[:320]
        p = subprocess.run(
            [
                sys.executable, "demo.py",
                "--duration", f"{duration_sec:.2f}",
                "--video", str(silent_mp4),
                "--prompt", clean_p,
                "--negative_prompt", "music distortion, harsh noise, static, clipping, muffled",
                "--seed", str(seed % 1000000),
                "--output", str(tmp_aud_dir),
                "--skip_video_composite",
            ],
            cwd=str(mmaudio_dir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        flac_or_wav = sorted(list(tmp_aud_dir.glob("*.flac")) + list(tmp_aud_dir.glob("*.wav")))
        if p.returncode != 0 or not flac_or_wav:
            print(f"[STUDIO-AUDIO] MMAudio skipped (rc={p.returncode}): {(p.stderr or p.stdout)[-240:]}", flush=True)
            return False
        aud_file = flac_or_wav[-1]
        muxed = silent_mp4.with_suffix(".with_aud.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(silent_mp4), "-i", str(aud_file),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
                "-shortest", "-movflags", "+faststart",
                str(muxed),
            ],
            check=True,
        )
        os.replace(muxed, silent_mp4)
        print("[STUDIO-AUDIO] ✅ Đã lồng âm thanh Stereo 44.1kHz đồng bộ hoàn tất!", flush=True)
        return True
    except Exception as e:
        print(f"[STUDIO-AUDIO] MMAudio optional step skipped: {e}", flush=True)
        return False
    finally:
        shutil.rmtree(tmp_aud_dir, ignore_errors=True)


def _run_wan22_single_segment(
    model_id: str,
    prompt_txt: str,
    gen_w: int,
    gen_h: int,
    frame_len: int,
    speed_mode: str,
    custom_steps: int,
    use_turbo_lora_custom: bool,
    seed: int,
    images: list[str],
    videos: list[str],
    remote_mask: str | None,
    fl_single_role: str,
    control_preprocess: str,
    control_strength: float,
    prefix: str,
    out_seg_mp4: Path,
    vace_continuation_pair: tuple[Path, Path] | None = None,
):
    import re as _re

    clean_prompt = _re.sub(r"</?(?:Picture|Subject|Video)\s*\d+>", "", prompt_txt).replace("  ", " ").strip()
    log_path = Path("/content/comfyui.log")
    log_path.touch(exist_ok=True)
    start_offset = log_path.stat().st_size
    ensure_comfy_server(log_path)

    effective_mode = model_id
    if effective_mode == "wan22_flf_i2v" and len(images) == 0:
        effective_mode = "wan22_t2v"

    # Decide High-Noise & Low-Noise 14B MoE weights + LightX2V 4-Step LoRA pair
    if effective_mode in ("wan22_vace_multiref", "wan22_vace_inpaint"):
        high_unet = "wan2.2_fun_vace_high_noise_14B_bf16.safetensors"
        low_unet = "wan2.2_fun_vace_low_noise_14B_bf16.safetensors"
        high_lora = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"
        low_lora = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors"
    elif effective_mode == "wan22_flf_i2v":
        high_unet = "wan2.2_i2v_high_noise_14B_fp16.safetensors"
        low_unet = "wan2.2_i2v_low_noise_14B_fp16.safetensors"
        high_lora = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
        low_lora = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
    else:
        high_unet = "wan2.2_t2v_high_noise_14B_fp16.safetensors"
        low_unet = "wan2.2_t2v_low_noise_14B_fp16.safetensors"
        high_lora = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"
        low_lora = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors"

    use_4step = False
    if speed_mode in ("turbo_4", "turbo_8"):
        steps = 4 if speed_mode == "turbo_4" else 6
        use_4step = True
    elif speed_mode == "standard_20":
        steps = 20
    elif speed_mode == "custom":
        steps = max(4, min(50, int(custom_steps)))
        use_4step = bool(use_turbo_lora_custom)
    else:
        steps = 28

    half_step = max(1, steps // 2)
    cfg = 1.0 if use_4step else (3.5 if effective_mode == "wan22_t2v" else 3.8)
    shift_val = 5.0 if use_4step else 8.0

    # Free VRAM cleanly if switching between VACE / I2V / T2V 14B pairs
    last_mode_flag = Path("/content/comfy_active_wan22_mode.txt")
    prev_m = last_mode_flag.read_text(encoding="utf-8").strip() if last_mode_flag.exists() else ""
    if prev_m and prev_m != effective_mode:
        print(f"[STUDIO-WAN22] Switching 14B MoE weights ({prev_m} -> {effective_mode})...", flush=True)
        try:
            http_json("POST", "/free", {"unload_models": True, "free_memory": True}, timeout=10)
        except Exception:
            pass
    last_mode_flag.write_text(effective_mode, encoding="utf-8")

    in_dir = COMFY_DIR / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    copied_imgs = []
    for idx, ip in enumerate(images[:10]):
        cname = f"{prefix}_ref_{idx}.png"
        shutil.copy2(ip, in_dir / cname)
        copied_imgs.append(cname)

    wf: dict = {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp16.safetensors", "type": "wan", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": high_unet, "weight_dtype": "default"}},
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": low_unet, "weight_dtype": "default"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": clean_prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": WAN22_NEG_PROMPT}},
    }

    high_model_ref = ["3", 0]
    low_model_ref = ["4", 0]
    if use_4step:
        wf["7"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": high_model_ref, "lora_name": high_lora, "strength_model": 1.0}}
        wf["8"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": low_model_ref, "lora_name": low_lora, "strength_model": 1.0}}
        high_model_ref = ["7", 0]
        low_model_ref = ["8", 0]

    wf["9"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": high_model_ref, "shift": shift_val}}
    wf["10"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": low_model_ref, "shift": shift_val}}
    high_model_ref = ["9", 0]
    low_model_ref = ["10", 0]

    if frame_len > 129:
        retain_str = ""
        if effective_mode == "wan22_flf_i2v":
            retain_str = "0"
        elif effective_mode in ("wan22_vace_multiref", "wan22_vace_inpaint") and copied_imgs:
            retain_str = ",".join(str(i) for i in range(len(copied_imgs)))
        cw_common = {
            "context_length": 21,
            "context_overlap": 6,
            "context_schedule": "standard_uniform",
            "context_stride": 1,
            "closed_loop": False,
            "fuse_method": "pyramid",
            "dim": 2,
            "freenoise": True,
            "cond_retain_index_list": retain_str,
            "split_conds_to_windows": False,
            "latent_retain_index_list": "",
            "causal_window_fix": True,
        }
        wf["11"] = {"class_type": "ContextWindowsManual", "inputs": {"model": high_model_ref, **cw_common}}
        wf["12"] = {"class_type": "ContextWindowsManual", "inputs": {"model": low_model_ref, **cw_common}}
        high_model_ref = ["11", 0]
        low_model_ref = ["12", 0]

    need_trim = False
    if effective_mode in ("wan22_vace_multiref", "wan22_vace_inpaint"):
        vace_in: dict = {
            "positive": ["5", 0],
            "negative": ["6", 0],
            "vae": ["2", 0],
            "width": gen_w,
            "height": gen_h,
            "length": frame_len,
            "batch_size": 1,
            "strength": float(control_strength if (videos or effective_mode == "wan22_vace_inpaint") else 1.0),
        }
        for idx, cname in enumerate(copied_imgs, 1):
            nid = str(30 + idx)
            wf[nid] = {"class_type": "LoadImage", "inputs": {"image": cname}}
            vace_in[f"ref_image_{idx}"] = [nid, 0]

        if vace_continuation_pair is not None:
            c_mp4, m_mp4 = vace_continuation_pair
            c_name = f"{prefix}_cont_ctrl.mp4"
            m_name = f"{prefix}_cont_mask.mp4"
            shutil.copy2(c_mp4, in_dir / c_name)
            shutil.copy2(m_mp4, in_dir / m_name)
            wf["45"] = {"class_type": "LoadVideo", "inputs": {"file": c_name}}
            wf["46"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["45", 0]}}
            wf["47"] = {"class_type": "LoadVideo", "inputs": {"file": m_name}}
            wf["48"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["47", 0]}}
            wf["49"] = {"class_type": "ImageToMask", "inputs": {"image": ["48", 0], "channel": "red"}}
            vace_in["control_video"] = ["46", 0]
            vace_in["control_masks"] = ["49", 0]
        elif videos:
            v_name = f"{prefix}_vace_vid.mp4"
            stage_video_16fps(Path(videos[0]), in_dir / v_name, exact_frames=frame_len)
            wf["45"] = {"class_type": "LoadVideo", "inputs": {"file": v_name}}
            wf["46"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["45", 0]}}
            if effective_mode != "wan22_vace_inpaint" and control_preprocess == "auto_canny":
                wf["47"] = {"class_type": "Canny", "inputs": {"image": ["46", 0], "low_threshold": 0.25, "high_threshold": 0.65}}
                vace_in["control_video"] = ["47", 0]
            else:
                vace_in["control_video"] = ["46", 0]

            if effective_mode == "wan22_vace_inpaint" and remote_mask and Path(remote_mask).is_file():
                mp = Path(remote_mask)
                if mp.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
                    m_name = f"{prefix}_vace_mask.mp4"
                    stage_video_16fps(mp, in_dir / m_name, exact_frames=frame_len)
                    wf["50"] = {"class_type": "LoadVideo", "inputs": {"file": m_name}}
                    wf["51"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["50", 0]}}
                    wf["52"] = {"class_type": "ImageToMask", "inputs": {"image": ["51", 0], "channel": "red"}}
                else:
                    m_name = f"{prefix}_vace_mask.png"
                    shutil.copy2(mp, in_dir / m_name)
                    wf["51"] = {"class_type": "LoadImage", "inputs": {"image": m_name}}
                    wf["52"] = {"class_type": "ImageToMask", "inputs": {"image": ["51", 0], "channel": "red"}}
                vace_in["control_masks"] = ["52", 0]

        wf["20"] = {"class_type": "WanVaceMultiRefToVideo", "inputs": vace_in}
        pos_ref, neg_ref, lat_ref = ["20", 0], ["20", 1], ["20", 2]
        need_trim = True
    elif effective_mode == "wan22_flf_i2v":
        wf["31"] = {"class_type": "LoadImage", "inputs": {"image": copied_imgs[0]}}
        if len(copied_imgs) >= 2:
            wf["32"] = {"class_type": "LoadImage", "inputs": {"image": copied_imgs[1]}}
            wf["20"] = {
                "class_type": "WanFirstLastFrameToVideo",
                "inputs": {
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "vae": ["2", 0],
                    "width": gen_w,
                    "height": gen_h,
                    "length": frame_len,
                    "batch_size": 1,
                    "start_image": ["31", 0],
                    "end_image": ["32", 0],
                },
            }
        elif fl_single_role == "last":
            wf["20"] = {
                "class_type": "WanFirstLastFrameToVideo",
                "inputs": {
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "vae": ["2", 0],
                    "width": gen_w,
                    "height": gen_h,
                    "length": frame_len,
                    "batch_size": 1,
                    "end_image": ["31", 0],
                },
            }
        else:
            wf["20"] = {
                "class_type": "WanImageToVideo",
                "inputs": {
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "vae": ["2", 0],
                    "width": gen_w,
                    "height": gen_h,
                    "length": frame_len,
                    "batch_size": 1,
                    "start_image": ["31", 0],
                },
            }
        pos_ref, neg_ref, lat_ref = ["20", 0], ["20", 1], ["20", 2]
    else:
        wf["20"] = {
            "class_type": "EmptyHunyuanLatentVideo",
            "inputs": {"width": gen_w, "height": gen_h, "length": frame_len, "batch_size": 1},
        }
        pos_ref, neg_ref, lat_ref = ["5", 0], ["6", 0], ["20", 0]

    # Dual-Expert MoE Denoising: Stage 1 (High-Noise 0 -> half_step) -> Stage 2 (Low-Noise half_step -> steps)
    wf["60"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": high_model_ref,
            "add_noise": "enable",
            "noise_seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": lat_ref,
            "start_at_step": 0,
            "end_at_step": half_step,
            "return_with_leftover_noise": "enable",
        },
    }
    wf["61"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": low_model_ref,
            "add_noise": "disable",
            "noise_seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["60", 0],
            "start_at_step": half_step,
            "end_at_step": steps,
            "return_with_leftover_noise": "disable",
        },
    }

    decode_lat_ref = ["61", 0]
    if need_trim:
        wf["62"] = {"class_type": "TrimVideoLatent", "inputs": {"samples": ["61", 0], "trim_amount": ["20", 3]}}
        decode_lat_ref = ["62", 0]

    if frame_len > 129:
        wf["63"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {"samples": decode_lat_ref, "vae": ["2", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8},
        }
    else:
        wf["63"] = {"class_type": "VAEDecode", "inputs": {"samples": decode_lat_ref, "vae": ["2", 0]}}
    wf["64"] = {"class_type": "CreateVideo", "inputs": {"images": ["63", 0], "fps": 16.0}}
    wf["65"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["64", 0],
            "filename_prefix": prefix,
            "format": "mp4",
            "format.codec": "h264",
        },
    }

    print(
        f"[STUDIO-WAN22] Submitting {effective_mode} | {steps} steps ({half_step} High + {steps - half_step} Low, 4StepLoRA={use_4step}, cfg={cfg}, shift={shift_val}) | {gen_w}x{gen_h} | {frame_len}f @ 16fps | refs={len(copied_imgs)}",
        flush=True,
    )
    sub = http_json("POST", "/prompt", {"prompt": wf}, timeout=30)
    prompt_id = sub["prompt_id"]

    pos = start_offset
    while True:
        time.sleep(2.0)
        if log_path.exists():
            raw = log_path.read_bytes()
            if len(raw) > pos:
                chunk = raw[pos:].decode("utf-8", errors="replace")
                pos = len(raw)
                for line in chunk.replace("\r", "\n").splitlines():
                    if any(k in line for k in ("%|", "Prompt executed", "Error", "Exception", "Traceback")):
                        print(f"[PROGRESS] {line.strip()[-130:]}", flush=True)

        hist = http_json("GET", f"/history/{prompt_id}", timeout=20)
        if prompt_id in hist:
            status = hist[prompt_id].get("status", {})
            if status.get("status_str") == "error":
                sys.exit(f"ComfyUI Wan 2.2 execution error: {status}")
            break

    matches = sorted(glob.glob(str(COMFY_DIR / "output" / f"{prefix}*.mp4")))
    if not matches:
        matches = sorted(glob.glob(str(COMFY_DIR / "output" / "**" / f"{prefix}*.mp4"), recursive=True))
    if not matches:
        sys.exit("Wan 2.2 SaveVideo produced no MP4 output!")
    out_seg_mp4.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(matches[-1], out_seg_mp4)


def run_wan22_all_in_one(job: dict):
    """Unified runner for Wan 2.2 VACE-Fun 14B BF16, I2V/FLF2V 14B FP16, and T2V 14B FP16 (5s..30s + 2K/4K SR + MMAudio)."""
    model_id = job["model"]
    speed_mode = job.get("speed_mode", "turbo_4")
    custom_steps = int(job.get("custom_steps", 20))
    use_turbo_custom = bool(job.get("use_turbo_lora", False))
    target_w = int(job.get("width", 1280))
    target_h = int(job.get("height", 720))
    req_duration = float(job.get("duration", 5.0))
    seed = int(job.get("seed", 20261210))
    images = list(job.get("remote_images", []))
    videos = list(job.get("remote_videos", []))
    remote_mask = job.get("remote_mask")
    fl_role = job.get("fl2va_single_role", "first")
    control_preprocess = job.get("control_preprocess", "raw")
    control_strength = float(job.get("control_strength", 1.0))
    out_mp4 = Path(job["remote_out"])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Align aspect ratio to source video if editing/inpainting a video
    if videos and Path(videos[0]).is_file():
        vw, vh, vdur = probe_video_info(Path(videos[0]))
        req_duration = min(req_duration, vdur)
        gen_w, gen_h = align_16_wan_canvas(vw, vh)
        target_w, target_h = gen_w, gen_h
    else:
        gen_w, gen_h = align_16_wan_canvas(target_w, target_h)

    prompt_txt = job["prompt"].strip()
    if job.get("expert_ai_director", True):
        try:
            import expert_director

            prompt_txt = expert_director.compile_expert_prompt(dict(job, width=gen_w, height=gen_h, duration=req_duration))
            print("[COMPILED_EN_PROMPT_JSON] " + json.dumps({"prompt": prompt_txt}, ensure_ascii=False), flush=True)
            print(f"[DIRECTOR_PREVIEW] {' '.join(prompt_txt.split())[:220]}...", flush=True)
        except Exception as e:
            print(f"[DIRECTOR] Warning: AI Director fallback ({e})", flush=True)

    work_tmp = Path(f"/tmp/wan22_{job['job_id']}")
    work_tmp.mkdir(parents=True, exist_ok=True)
    raw_combined = work_tmp / "combined_raw.mp4"

    try:
        # 100% Single-Pass generation across all durations (5s..150s, zero multi-segment stitching!)
        raw_frames = max(17, int(round(req_duration * 16.0)))
        frame_len = min(2401, ((raw_frames - 1) // 4) * 4 + 1)
        if abs(req_duration - 5.0) <= 0.6:
            frame_len = 81
        _run_wan22_single_segment(
            model_id=model_id,
            prompt_txt=prompt_txt,
            gen_w=gen_w,
            gen_h=gen_h,
            frame_len=frame_len,
            speed_mode=speed_mode,
            custom_steps=custom_steps,
            use_turbo_lora_custom=use_turbo_custom,
            seed=seed,
            images=images,
            videos=videos,
            remote_mask=remote_mask,
            fl_single_role=fl_role,
            control_preprocess=control_preprocess,
            control_strength=control_strength,
            prefix=f"wan22_{job['job_id']}",
            out_seg_mp4=raw_combined,
        )
        if videos and has_audio_stream(Path(videos[0])):
            with_src_aud = work_tmp / "with_src_aud.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(raw_combined), "-i", str(videos[0]),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-ar", "44100", "-ac", "2",
                    "-shortest", str(with_src_aud),
                ],
                check=False,
            )
            if with_src_aud.is_file() and with_src_aud.stat().st_size > 10000:
                os.replace(with_src_aud, raw_combined)

        # Optional synchronized Stereo Audio Foley via MMAudio
        if job.get("wan_auto_audio", True) and not has_audio_stream(raw_combined):
            actual_dur = probe_video_info(raw_combined)[2]
            try_add_mmaudio_foley(raw_combined, prompt_txt, actual_dur, seed)

        if job.get("upscale_2k") or job.get("upscale_4k"):
            upscale_mp4_to_2k_ai(raw_combined, out_mp4, upscale_4k=bool(job.get("upscale_4k")))
        else:
            os.replace(raw_combined, out_mp4)

        print(f"[STUDIO_DONE] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def free_voice_clone_vram():
    """Temporarily park Voice Clone (:8910) models from VRAM so MiniMax H3 33B BF16 gets all 80 GB VRAM."""
    try:
        req = urllib.request.Request("http://127.0.0.1:8910/v1/gpu/free?only_voice=1", method="POST")
        with urllib.request.urlopen(req, timeout=8) as r:
            print("[STUDIO] Temporarily parked Voice Clone VRAM ->", r.read().decode("utf-8", "replace"), flush=True)
    except Exception:
        pass


def flush_comfy_vram_to_idle_1gb():
    """
    Automatically flush ComfyUI's ~66 GB DynamicVRAM / comfy_aimdo CUDA virtual memory pool
    immediately after every video render finishes so idle GPU VRAM drops cleanly back to < 1 GB
    (~0.4-0.9 GB), while respawning a clean background ComfyUI listener (~416 MiB) ready for the next job.
    """
    try:
        my_pids = {os.getpid(), os.getppid()}
        other_runners = []
        for proc_dir in Path("/proc").iterdir():
            if not proc_dir.name.isdigit():
                continue
            pid = int(proc_dir.name)
            if pid in my_pids:
                continue
            try:
                args = [a for a in (proc_dir / "cmdline").read_text(encoding="utf-8", errors="ignore").split("\x00") if a]
            except Exception:
                continue
            if not args:
                continue
            if Path(args[0]).name.startswith("python") and any("colab_remote_runner.py" in a for a in args[1:]) and "--flush-vram" not in args:
                other_runners.append(pid)
        if other_runners:
            print(f"[STUDIO-VRAM] Có tiến trình render khác đang chạy ({other_runners}), giữ nguyên ComfyUI VRAM.", flush=True)
            return
    except Exception:
        pass

    try:
        req = urllib.request.Request(f"{API_BASE}/queue", method="GET")
        with urllib.request.urlopen(req, timeout=3) as r:
            q = json.loads(r.read().decode("utf-8"))
        if q.get("queue_running") or q.get("queue_pending"):
            print("[STUDIO-VRAM] Hàng đợi ComfyUI đang có tác vụ tiếp theo, giữ nguyên VRAM.", flush=True)
            return
    except Exception:
        pass

    for path, payload in (
        ("/history", {"clear": True}),
        ("/free", {"unload_models": True, "free_memory": True}),
    ):
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{API_BASE}{path}",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=4).read()
        except Exception:
            pass

    for flag_p in (Path("/content/comfy_active_h3_mode.txt"), Path("/content/comfy_active_wan22_mode.txt")):
        flag_p.unlink(missing_ok=True)

    # Recycle idle ComfyUI server to release comfy_aimdo's reserved CUDA virtual memory pool (66 GB -> ~0.4 GB)
    subprocess.run("pkill -f 'main.py --listen 127.0.0.1 --port 8188' || true", shell=True)
    for _ in range(20):
        if subprocess.call("pgrep -f 'main.py --listen 127.0.0.1 --port 8188' >/dev/null", shell=True) != 0:
            break
        time.sleep(0.25)

    vram_gb_str = "< 1.0"
    try:
        used_mib = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=4,
            ).splitlines()[0].strip()
        )
        vram_gb_str = f"{used_mib / 1024.0:.2f}"
    except Exception:
        pass

    if (COMFY_DIR / "main.py").is_file():
        with open("/content/comfyui_studio.log", "a") as lf:
            subprocess.Popen(
                _build_comfy_launch_cmd(),
                cwd=str(COMFY_DIR),
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                close_fds=True,
                start_new_session=True,
            )
    print(
        f"[STUDIO-VRAM] 🧹 Đã tự động xả trắng VRAM GPU sau khi render xong (ComfyUI về ~0.4 GB | Tổng VRAM GPU: {vram_gb_str} GB / 80.0 GB)!",
        flush=True,
    )


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: studio_runner.py <job_json_path>")
    if sys.argv[1] == "--flush-vram":
        flush_comfy_vram_to_idle_1gb()
        return
    free_voice_clone_vram()
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        if job["model"] == "upscale_only_2k":
            upscale_mp4_to_2k_ai(Path(job["remote_source_video"]), Path(job["remote_out"]), upscale_4k=bool(job.get("upscale_4k")))
        elif job["model"].startswith("wan22_"):
            run_wan22_all_in_one(job)
        elif job["model"].startswith("minimax_h3"):
            dm = COMFY_DIR / "models" / "diffusion_models"
            wan_present = (dm / "wan2.2_fun_vace_high_noise_14B_bf16.safetensors").is_file()
            h3_present = any(
                (dm / fn).is_file()
                for fn in (
                    "minimax_h3_ref2va_pruned_bf16.safetensors",
                    "minimax_h3_fl2va_pruned_bf16.safetensors",
                    "minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
                    "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
                )
            )
            if wan_present and not h3_present:
                m_old = job["model"]
                if m_old == "minimax_h3_inpaint":
                    job["model"] = "wan22_vace_inpaint"
                elif m_old == "minimax_h3_fl2va":
                    job["model"] = "wan22_flf_i2v" if job.get("remote_images") else "wan22_t2v"
                else:
                    job["model"] = "wan22_vace_multiref"
                print(f"[STUDIO] Auto-routed {m_old} -> {job['model']} on active Wan 2.2 14B MoE Colab VM!", flush=True)
                run_wan22_all_in_one(job)
            else:
                # All durations (5s, 10s, 15s, 30s, 40s, 50s, 60s..150s) execute in 1 single un-stitched pass!
                run_minimax_h3(job)
        else:
            sys.exit(f"Unsupported model: {job['model']}")
    finally:
        flush_comfy_vram_to_idle_1gb()


if __name__ == "__main__":
    main()
