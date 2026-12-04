import os
import re
import sys
import uuid
import json
import time
import shutil
import hashlib
import threading
import subprocess
from datetime import datetime
from typing import List, Optional

import cv2
from PIL import Image
import imageio_ffmpeg
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from engine import (
    APP_DIR,
    JOBS_DIR,
    OUTPUTS_DIR,
    PRESETS_DIR,
    enhance_photo_hd,
    process_photo_layers,
    prepare_audio_and_beats,
    build_dynamic_storyboard,
)

os.makedirs(JOBS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

PARENT_GRADU_DIR = os.path.dirname(APP_DIR)

app = FastAPI(title="FamilyMart Comic Video Generator")
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")

JOBS = {}
JOBS_LOCK = threading.Lock()


def update_job(job_id: str, **kwargs):
    with JOBS_LOCK:
        if job_id not in JOBS:
            JOBS[job_id] = {"job_id": job_id}
        JOBS[job_id].update(kwargs)
        JOBS[job_id]["updated_at"] = time.time()


def get_job(job_id: str):
    with JOBS_LOCK:
        return dict(JOBS.get(job_id, {}))


def list_sample_photos_in_gradu():
    """Find unique individual photos in parent gradu folder (skipping collages & exact MD5 duplicates)."""
    if not os.path.isdir(PARENT_GRADU_DIR):
        return []
    seen = set()
    items = []
    for fname in sorted(os.listdir(PARENT_GRADU_DIR)):
        low = fname.lower()
        if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        if "collage" in low:
            continue
        fpath = os.path.join(PARENT_GRADU_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        items.append({"name": fname, "path": fpath})
    return items


@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(os.path.join(APP_DIR, "static", "index.html"))


@app.get("/api/presets")
def api_presets():
    presets = []
    if os.path.exists(os.path.join(PRESETS_DIR, "tears_of_joy.mp3")):
        presets.append({
            "id": "tears_of_joy",
            "name": "Tears of Joy (Graduation)",
        })
    if os.path.exists(os.path.join(PRESETS_DIR, "jingels.mp3")):
        presets.append({
            "id": "jingels",
            "name": "Jingles FamilyMart",
        })
    samples = list_sample_photos_in_gradu()
    outputs = []
    for fname in sorted(os.listdir(OUTPUTS_DIR), reverse=True):
        if fname.lower().endswith(".mp4"):
            fp = os.path.join(OUTPUTS_DIR, fname)
            outputs.append({
                "name": fname,
                "size_mb": round(os.path.getsize(fp) / (1024 * 1024), 2),
                "url": f"/api/outputs/{fname}",
                "mtime": datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%d %b %Y %H:%M"),
            })
    return {
        "presets": presets,
        "sample_photo_count": len(samples),
        "outputs": outputs[:12],
    }


def _run_prepare_pipeline(job_id: str, saved_photo_paths: list, audio_src_path: str, is_tears: bool, config: dict):
    job_dir = os.path.join(JOBS_DIR, job_id)
    hd_dir = os.path.join(job_dir, "hd")
    bg_dir = os.path.join(job_dir, "bg")
    fg_dir = os.path.join(job_dir, "fg")
    for d in (hd_dir, bg_dir, fg_dir):
        os.makedirs(d, exist_ok=True)

    try:
        total_p = len(saved_photo_paths)
        photos_meta = []
        enable_hd = bool(config.get("enable_hd", True))
        enable_25d = bool(config.get("enable_25d", True))

        for idx, (orig_name, fpath) in enumerate(saved_photo_paths, 1):
            pct = int(5 + (idx - 1) / max(total_p, 1) * 65)
            step_txt = "Poles HD & 2.5D Parallax" if enable_25d else "Poles HD Cerah"
            update_job(job_id, stage="preparing", percent=pct, message=f"{step_txt} foto {idx}/{total_p}...")

            pil_img = Image.open(fpath)
            bgr_hd = enhance_photo_hd(pil_img, enable_hd=enable_hd)
            pid = f"F{idx:02d}"
            cv2.imwrite(os.path.join(hd_dir, f"{pid}.jpg"), bgr_hd, [cv2.IMWRITE_JPEG_QUALITY, 93])

            layer_info = process_photo_layers(bgr_hd, enable_25d=enable_25d)
            if layer_info["mode"] == "true_25d":
                cv2.imwrite(os.path.join(bg_dir, f"{pid}.jpg"), layer_info["bg_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 90])
                Image.fromarray(layer_info["fg_rgba"]).save(os.path.join(fg_dir, f"{pid}.png"), optimize=False)

            photos_meta.append({
                "id": pid,
                "name": orig_name,
                "orient": layer_info["orient"],
                "mode": layer_info["mode"],
                "pos_y": layer_info["pos_y"],
                "sig": layer_info["sig"],
            })

        update_job(job_id, stage="analyzing_audio", percent=78, message="Menganalisis beat & menyusun audio musik...")
        audio_wav = os.path.join(job_dir, "audio.wav")
        beat = prepare_audio_and_beats(
            src_audio_path=audio_src_path,
            out_wav_path=audio_wav,
            main_duration=float(config.get("main_duration", 60)),
            closing_duration=float(config.get("closing_duration", 60)),
            has_closing_title=bool(config.get("has_closing_title", True)),
            is_tears_of_joy=is_tears,
            duck_db=float(config.get("duck_db", -3.3)),
            fps=30,
        )

        update_job(job_id, stage="building_plan", percent=92, message="Menyusun storyboard komik terkunci beat...")
        plan = build_dynamic_storyboard(photos_meta, beat, config, job_id)
        with open(os.path.join(job_dir, "plan.json"), "w", encoding="utf-8") as f:
            json.dump(plan, f)

        # Save lightweight metadata for fast text updates without re-running AI
        n_25d = sum(1 for p in photos_meta if p["mode"] == "true_25d")
        update_job(
            job_id,
            stage="ready_preview",
            percent=100,
            plan_ready=True,
            message=f"Siap! {total_p} foto ({n_25d} layer 2.5D AI) • {beat['bpm']:.1f} BPM • Durasi {int(round(beat['total_duration']))} detik",
            bpm=beat["bpm"],
            total_duration=beat["total_duration"],
            photo_count=total_p,
            parallax_count=n_25d,
            scene_count=len(plan["scenes"]),
        )
    except Exception as e:
        update_job(job_id, stage="error", error=str(e), message=f"Gagal memproses: {e}")


@app.post("/api/prepare")
async def api_prepare(
    config_json: str = Form(...),
    use_samples: str = Form("0"),
    photos: Optional[List[UploadFile]] = File(default=None),
    custom_audio: Optional[UploadFile] = File(default=None),
):
    try:
        config = json.loads(config_json)
    except Exception:
        raise HTTPException(status_code=400, detail="config_json tidak valid")

    job_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    job_dir = os.path.join(JOBS_DIR, job_id)
    raw_dir = os.path.join(job_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    saved_photos = []
    seen_hashes = set()
    dup_skipped = 0

    if use_samples == "1":
        for idx, item in enumerate(list_sample_photos_in_gradu()):
            dst = os.path.join(raw_dir, f"sample_{idx:03d}_{os.path.basename(item['path'])}")
            shutil.copy2(item["path"], dst)
            saved_photos.append((item["name"], dst))
    elif photos:
        for idx, up in enumerate(photos):
            data = await up.read()
            if not data:
                continue
            h = hashlib.md5(data).hexdigest()
            if h in seen_hashes:
                dup_skipped += 1
                continue
            seen_hashes.add(h)
            ext = os.path.splitext(up.filename or ".jpg")[1] or ".jpg"
            dst = os.path.join(raw_dir, f"up_{idx:03d}{ext}")
            with open(dst, "wb") as f:
                f.write(data)
            saved_photos.append((up.filename or f"photo_{idx+1}", dst))

    if not saved_photos:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Silakan upload minimal 1 foto terlebih dahulu.")

    # Resolve audio source
    is_tears = False
    if custom_audio and custom_audio.filename:
        ext = os.path.splitext(custom_audio.filename)[1] or ".mp3"
        audio_src = os.path.join(raw_dir, f"custom_audio{ext}")
        with open(audio_src, "wb") as f:
            f.write(await custom_audio.read())
    else:
        preset_id = config.get("music_preset", "tears_of_joy")
        if preset_id == "jingels" and os.path.exists(os.path.join(PRESETS_DIR, "jingels.mp3")):
            audio_src = os.path.join(PRESETS_DIR, "jingels.mp3")
        else:
            audio_src = os.path.join(PRESETS_DIR, "tears_of_joy.mp3")
            is_tears = True

    update_job(
        job_id,
        stage="preparing",
        percent=2,
        message=f"Menerima {len(saved_photos)} foto unik" + (f" ({dup_skipped} duplikat dilewati)..." if dup_skipped else "..."),
        plan_ready=False,
        video_ready=False,
        error=None,
        config=config,
    )

    t = threading.Thread(
        target=_run_prepare_pipeline,
        args=(job_id, saved_photos, audio_src, is_tears, config),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id, "photo_count": len(saved_photos), "duplicates_skipped": dup_skipped}


@app.post("/api/jobs/{job_id}/update-text")
async def api_update_text(job_id: str, request: Request):
    """Instantly update Head Title & Subtitle in plan.json without re-running AI photo processing!"""
    plan_path = os.path.join(JOBS_DIR, job_id, "plan.json")
    if not os.path.exists(plan_path):
        raise HTTPException(status_code=404, detail="Job tidak ditemukan")
    body = await request.json()
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    for k in ("title_line1", "title_line2", "title_line3", "subtitle_line1", "subtitle_line2"):
        if k in body:
            plan[k] = body[k]
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    return {"ok": True}


def _run_render_mp4(job_id: str, base_url: str, quality: str):
    job_dir = os.path.join(JOBS_DIR, job_id)
    plan_path = os.path.join(job_dir, "plan.json")
    audio_wav = os.path.join(job_dir, "audio.wav")
    frames_dir = os.path.join(job_dir, "frames")

    try:
        with open(plan_path, "r", encoding="utf-8") as f:
            plan = json.load(f)
        fps = int(plan.get("fps", 30))
        total_dur = float(plan["total_duration"])
        total_frames = int(round(total_dur * fps))

        if os.path.exists(frames_dir):
            shutil.rmtree(frames_dir)
        os.makedirs(frames_dir, exist_ok=True)

        workers = 4
        update_job(job_id, stage="rendering", percent=1, message=f"Menjalankan {workers} worker render Full HD (0/{total_frames} frame)...", fps=0.0, eta_sec=0)

        engine_py = os.path.join(APP_DIR, "engine.py")
        t0 = time.time()
        procs = []
        for wid in range(workers):
            cmd = [
                sys.executable, engine_py,
                "--worker", str(wid),
                "--workers", str(workers),
                "--base-url", base_url,
                "--job-id", job_id,
                "--frames-dir", frames_dir,
                "--total-frames", str(total_frames),
            ]
            procs.append(subprocess.Popen(cmd))
            time.sleep(0.45)

        while any(p.poll() is None for p in procs):
            time.sleep(1.2)
            done = len([fn for fn in os.listdir(frames_dir) if fn.endswith(".jpg")])
            elapsed = max(time.time() - t0, 0.1)
            eff_fps = done / elapsed
            eta = (total_frames - done) / max(eff_fps, 0.5)
            pct = int(min(82, (done / max(total_frames, 1)) * 82))
            update_job(
                job_id,
                stage="rendering",
                percent=pct,
                fps=round(eff_fps, 1),
                eta_sec=int(round(eta + total_dur * 0.45)),
                message=f"Merender frame Full HD: {done}/{total_frames} ({eff_fps:.1f} fps)",
            )

        for wid, p in enumerate(procs):
            if p.returncode != 0:
                raise RuntimeError(f"Worker render #{wid} gagal (exit code {p.returncode})")

        missing = [i for i in range(total_frames) if not os.path.exists(os.path.join(frames_dir, f"frame_{i:05d}.jpg"))]
        if missing:
            raise RuntimeError(f"Ada {len(missing)} frame gagal dirender.")

        update_job(job_id, stage="encoding", percent=86, message="Menggabungkan frame & musik ke MP4 Full HD (FFmpeg)...")

        slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{plan.get('title_line1','')}_{plan.get('title_line2','')}_{plan.get('title_line3','')}").strip("_")
        if not slug:
            slug = "COMIC_VIDEO"
        out_name = f"{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        out_mp4 = os.path.join(OUTPUTS_DIR, out_name)

        crf = "23" if quality == "compact" else "17"
        preset = "fast" if quality == "compact" else "medium"
        ab = "160k" if quality == "compact" else "192k"

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y",
            "-framerate", str(fps),
            "-i", os.path.join(frames_dir, "frame_%05d.jpg"),
            "-i", audio_wav,
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", crf,
            "-pix_fmt", "yuv420p",
            "-r", str(fps),
            "-c:a", "aac",
            "-b:a", ab,
            "-shortest",
            "-t", f"{total_dur:.3f}",
            "-movflags", "+faststart",
            out_mp4,
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        # Clean up temp frames folder to save disk space
        shutil.rmtree(frames_dir, ignore_errors=True)
        size_mb = round(os.path.getsize(out_mp4) / (1024 * 1024), 2)
        total_elapsed = int(round(time.time() - t0))

        update_job(
            job_id,
            stage="done",
            percent=100,
            video_ready=True,
            video_name=out_name,
            video_url=f"/api/outputs/{out_name}",
            video_size_mb=size_mb,
            message=f"Video Full HD selesai dalam {total_elapsed} detik! ({size_mb} MB)",
        )
    except Exception as e:
        update_job(job_id, stage="error", error=str(e), message=f"Render gagal: {e}")


@app.post("/api/jobs/{job_id}/render")
async def api_render(job_id: str, request: Request):
    job_dir = os.path.join(JOBS_DIR, job_id)
    if not os.path.exists(os.path.join(job_dir, "plan.json")):
        raise HTTPException(status_code=404, detail="Job belum siap dirender")
    cur = get_job(job_id)
    if cur.get("stage") in ("rendering", "encoding"):
        return {"status": "already_running"}
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    quality = body.get("quality", cur.get("config", {}).get("quality", "high"))
    base_url = str(request.base_url).rstrip("/")
    t = threading.Thread(target=_run_render_mp4, args=(job_id, base_url, quality), daemon=True)
    t.start()
    return {"status": "started", "job_id": job_id}


@app.get("/api/jobs/{job_id}/status")
def api_status(job_id: str):
    st = get_job(job_id)
    if not st:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan")
    # Omit internal raw config if unneeded
    return st


@app.get("/api/jobs/{job_id}/plan.json")
def api_plan(job_id: str):
    fp = os.path.join(JOBS_DIR, job_id, "plan.json")
    if not os.path.exists(fp):
        raise HTTPException(status_code=404, detail="Plan tidak ditemukan")
    return FileResponse(fp, media_type="application/json")


@app.get("/api/jobs/{job_id}/audio.wav")
def api_audio(job_id: str):
    fp = os.path.join(JOBS_DIR, job_id, "audio.wav")
    if not os.path.exists(fp):
        raise HTTPException(status_code=404, detail="Audio tidak ditemukan")
    return FileResponse(fp, media_type="audio/wav")


@app.get("/api/jobs/{job_id}/assets/{kind}/{filename}")
def api_asset(job_id: str, kind: str, filename: str):
    if kind not in ("hd", "bg", "fg"):
        raise HTTPException(status_code=400, detail="Invalid asset kind")
    safe_name = os.path.basename(filename)
    fp = os.path.join(JOBS_DIR, job_id, kind, safe_name)
    if not os.path.exists(fp):
        raise HTTPException(status_code=404, detail="Asset tidak ditemukan")
    return FileResponse(fp)


@app.get("/api/outputs/{filename}")
def api_output_file(filename: str):
    safe = os.path.basename(filename)
    fp = os.path.join(OUTPUTS_DIR, safe)
    if not os.path.exists(fp):
        raise HTTPException(status_code=404, detail="Video tidak ditemukan")
    return FileResponse(fp, media_type="video/mp4", filename=safe)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8765"))
    print(f"\n============================================================")
    print(f"  FAMILYMART COMIC VIDEO GENERATOR WEB STUDIO")
    print(f"  Buka di browser: http://127.0.0.1:{port}")
    print(f"============================================================\n")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
