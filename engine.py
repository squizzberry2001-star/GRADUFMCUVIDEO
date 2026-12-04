import os
import sys
import json
import math
import time
import base64
import shutil
import hashlib
import argparse
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageOps
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
import imageio_ffmpeg

APP_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(APP_DIR, "jobs")
OUTPUTS_DIR = os.path.join(APP_DIR, "outputs")
PRESETS_DIR = os.path.join(APP_DIR, "presets")

CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

_REMBG_SESSION = None


def get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session
        _REMBG_SESSION = new_session("u2netp")
    return _REMBG_SESSION


def find_browser():
    for p in CHROME_PATHS:
        if os.path.exists(p):
            return p
    raise RuntimeError("Google Chrome atau Microsoft Edge tidak ditemukan di sistem ini.")


# ================= 1. HD PHOTO ENHANCEMENT (PRESERVING REAL FACES & POSES) =================
def enhance_photo_hd(pil_img: Image.Image, enable_hd: bool = True) -> np.ndarray:
    """
    Polishes uploaded photos to HD clear & bright while preserving 100% authentic faces & poses.
    Returns BGR uint8 numpy array.
    """
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = pil_img.size
    long_edge = max(w, h)
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Target crisp HD resolution (max 1920px long edge for fast crisp rendering)
    target_long = 1920 if long_edge >= 1400 else max(1600, long_edge)
    if enable_hd and long_edge < 2200:
        bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h=3.0, hColor=4.2, templateWindowSize=7, searchWindowSize=21)
    elif enable_hd:
        bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h=1.8, hColor=2.6, templateWindowSize=7, searchWindowSize=15)

    scale = target_long / float(long_edge)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    bgr = cv2.resize(bgr, (new_w, new_h), interpolation=interp)

    if not enable_hd:
        return bgr

    # Gentle daylight-warm white balance
    f = bgr.astype(np.float32)
    bm, gm, rm = f[:, :, 0].mean(), f[:, :, 1].mean(), f[:, :, 2].mean()
    avg = (bm + gm + rm) / 3.0
    gains = [
        np.clip(1.0 + 0.38 * (avg / max(bm, 1.0) - 1.0) - 0.010, 0.92, 1.08),
        np.clip(1.0 + 0.38 * (avg / max(gm, 1.0) - 1.0) - 0.004, 0.93, 1.07),
        np.clip(1.0 + 0.38 * (avg / max(rm, 1.0) - 1.0) + 0.016, 0.94, 1.09),
    ]
    for c in range(3):
        f[:, :, c] = np.clip(f[:, :, c] * gains[c], 0, 255)
    bgr = f.astype(np.uint8)

    # Adaptive luminance lift + shadow recovery + gentle CLAHE
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    Lf = L.astype(np.float32) / 255.0
    med = float(np.median(Lf))
    gamma = 0.88 if med < 0.48 else (0.91 if med < 0.56 else 0.95)
    Lb = np.power(np.clip(Lf, 0.0, 1.0), gamma)
    Lb = np.clip(Lb + 0.072 * np.power(1.0 - Lb, 2.4) * Lb * 4.0, 0.0, 1.0)
    Lb = np.clip(Lb + 0.026 * np.sin(2.0 * math.pi * (Lb - 0.5)), 0.0, 1.0)
    Lu8 = np.clip(Lb * 255.0, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=1.42, tileGridSize=(8, 8))
    L_final = cv2.addWeighted(Lu8, 0.62, clahe.apply(Lu8), 0.38, 0)
    bgr = cv2.cvtColor(cv2.merge([L_final, A, B]), cv2.COLOR_LAB2BGR)

    # Selective natural vibrance
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    hsv[:, :, 1] = np.clip(sat * (1.0 + 0.16 * (1.0 - sat * 0.65)) * 255.0, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.02, 0, 255)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Crisp dual-scale HD clarity + sharpening
    blur_w = cv2.GaussianBlur(bgr, (0, 0), sigmaX=12.0)
    bgr = cv2.addWeighted(bgr, 1.09, blur_w, -0.09, 0)
    blur_f = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.15)
    bgr = cv2.addWeighted(bgr, 1.44, blur_f, -0.44, 0)
    return bgr


# ================= 2. AI 2.5D PARALLAX SEPARATION & FACE-SAFE FRAMING =================
def process_photo_layers(bgr_hd: np.ndarray, enable_25d: bool = True):
    """
    Returns dict: {
      mode: 'true_25d' | '3d_camera',
      pos_y: int (30..75, vertical framing center so heads are never cut off),
      fg_rgba: np.ndarray or None,
      bg_bgr: np.ndarray or None,
      sig: small color/edge vector for detecting consecutive pose-snap pairs!
    }
    """
    h, w = bgr_hd.shape[:2]
    orient = "portrait" if h > w * 1.05 else "landscape"

    # Compute compact visual signature (16x16 LAB downscale) to detect similar consecutive poses!
    small_sig = cv2.resize(bgr_hd, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    small_sig = small_sig / (np.linalg.norm(small_sig) + 1e-6)

    # Default smart pos_y using saliency/upper-middle heuristic
    pos_y = 54 if orient == "portrait" else 60
    if not enable_25d:
        return {"orient": orient, "mode": "3d_camera", "pos_y": pos_y, "fg_rgba": None, "bg_bgr": None, "sig": small_sig}

    from rembg import remove
    session = get_rembg_session()
    rgb_hd = cv2.cvtColor(bgr_hd, cv2.COLOR_BGR2RGB)
    mask_raw = np.array(remove(Image.fromarray(rgb_hd), session=session, only_mask=True))
    if mask_raw.ndim == 3:
        mask_raw = mask_raw[:, :, 0]
    mf = mask_raw.astype(np.float32) / 255.0

    # Smoothstep clean threshold removes wispy ghosts
    alpha_f = np.clip((mf - 0.38) / 0.38, 0.0, 1.0)
    bin_m = (alpha_f > 0.35).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    keep = np.zeros_like(bin_m)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_a = areas.max()
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= max(max_a * 0.08, w * h * 0.01):
                keep[labels == lbl] = 1

    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    keep_soft = cv2.GaussianBlur(keep.astype(np.float32), (9, 9), 0)
    alpha_final = np.clip((alpha_f * keep_soft - 0.05) / 0.90, 0.0, 1.0)
    alpha_u8 = (alpha_final * 255.0).astype(np.uint8)

    cov = float(np.mean(alpha_u8 > 128))
    ys, xs = np.where(alpha_u8 > 110)
    if len(ys) > 200:
        y0 = float(ys.min()) / h
        y1 = float(ys.max()) / h
        cy = float(ys.mean()) / h
        # Bias slightly upward from mass center so heads/caps are always safely inside frame!
        smart_y = int(round(np.clip((0.35 * y0 + 0.65 * cy) * 100.0 + (8 if orient == "landscape" else 4), 38, 74)))
        pos_y = smart_y

    # Only enable separated true_25d when segmentation cleanly captures subjects (13%..70% coverage)
    if cov < 0.13 or cov > 0.72:
        return {"orient": orient, "mode": "3d_camera", "pos_y": pos_y, "fg_rgba": None, "bg_bgr": None, "sig": small_sig}

    fg_rgba = np.dstack([rgb_hd, alpha_u8])
    inp_bin = (alpha_u8 > 50).astype(np.uint8) * 255
    dk = max(13, int(round(min(w, h) * 0.018)))
    if dk % 2 == 0:
        dk += 1
    inp_mask = cv2.dilate(inp_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk)), iterations=1)
    sw, sh = max(64, w // 2), max(64, h // 2)
    inpainted = cv2.resize(
        cv2.inpaint(
            cv2.resize(bgr_hd, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(inp_mask, (sw, sh), interpolation=cv2.INTER_NEAREST),
            inpaintRadius=12,
            flags=cv2.INPAINT_TELEA,
        ),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    soft_inp = cv2.GaussianBlur(inp_mask.astype(np.float32) / 255.0, (25, 25), 0)[:, :, None]
    bg_clean = (inpainted.astype(np.float32) * soft_inp + bgr_hd.astype(np.float32) * (1.0 - soft_inp)).astype(np.uint8)
    bg_dof = cv2.GaussianBlur(bg_clean, (0, 0), sigmaX=1.4)

    return {
        "orient": orient,
        "mode": "true_25d",
        "pos_y": pos_y,
        "fg_rgba": fg_rgba,
        "bg_bgr": bg_dof,
        "sig": small_sig,
    }


# ================= 3. UNIVERSAL AUDIO PREP & REAL DSP BEAT DETECTION =================
def detect_bpm_and_phase(mono: np.ndarray, sr: int):
    """Detects exact BPM (90..150) and beat phase offset from any song via kick+clap onset flux."""
    dur = len(mono) / sr
    sos_k = butter(3, [40, 165], btype="band", fs=sr, output="sos")
    sos_m = butter(3, [900, 4500], btype="band", fs=sr, output="sos")
    k_sig = sosfilt(sos_k, mono)
    m_sig = sosfilt(sos_m, mono)

    hop = 220  # ~5ms resolution
    fs_env = sr / hop
    n_fr = len(mono) // hop
    k_env = np.sqrt(np.mean(k_sig[:n_fr * hop].reshape(n_fr, hop) ** 2, axis=1))
    m_env = np.sqrt(np.mean(m_sig[:n_fr * hop].reshape(n_fr, hop) ** 2, axis=1))
    flux = np.maximum(0, np.diff(k_env, prepend=k_env[0])) * 1.4 + np.maximum(0, np.diff(m_env, prepend=m_env[0])) * 0.8

    # Coarse autocorrelation over 90..150 BPM
    f_zero = flux - flux.mean()
    ac = np.correlate(f_zero, f_zero, mode="full")[len(f_zero) - 1:]
    min_lag = int(round(fs_env * 60.0 / 150.0))
    max_lag = int(round(fs_env * 60.0 / 90.0))
    best_lag = min_lag + int(np.argmax(ac[min_lag:max_lag + 1]))
    est_bpm = 60.0 * fs_env / max(best_lag, 1)

    # Fine BPM + phase grid search around est_bpm +- 2.5 BPM
    best_score, best_bpm, best_phase = -1.0, est_bpm, 0.0
    max_scan = min(dur - 1.0, 55.0)
    for bpm in np.linspace(max(85.0, est_bpm - 2.5), min(155.0, est_bpm + 2.5), 101):
        period = 60.0 / bpm
        for phase in np.linspace(0.0, period, 24, endpoint=False):
            times = np.arange(phase, max_scan, period)
            if len(times) < 4:
                continue
            idxs = np.clip(np.round(times * fs_env).astype(int), 0, n_fr - 1)
            s = float(np.mean([flux[max(0, i - 2):min(n_fr, i + 3)].max() for i in idxs]))
            if s > best_score:
                best_score, best_bpm, best_phase = s, float(bpm), float(phase)
    return best_bpm, best_phase


def prepare_audio_and_beats(
    src_audio_path: str,
    out_wav_path: str,
    main_duration: float,
    closing_duration: float,
    has_closing_title: bool,
    is_tears_of_joy: bool = False,
    duck_db: float = -3.3,
    fps: int = 30,
):
    SR = 44100
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_raw = out_wav_path + ".raw.wav"
    subprocess.run([ff, "-y", "-i", src_audio_path, "-vn", "-ar", str(SR), "-ac", "2", tmp_raw], check=True, capture_output=True)
    sr, data = wavfile.read(tmp_raw)
    os.remove(tmp_raw)
    stereo = data.astype(np.float32) / 32768.0
    if stereo.ndim == 1:
        stereo = np.stack([stereo, stereo], axis=1)

    total_duration = float(main_duration + (closing_duration if has_closing_title else 0.0))
    n_total = int(round(total_duration * SR))

    if is_tears_of_joy:
        bpm, phase = 123.980, 0.2521
    else:
        bpm, phase = detect_bpm_and_phase(stereo.mean(axis=1), SR)

    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec

    # Snap closing_start cleanly to the nearest musical bar near main_duration!
    closing_bar = max(8, int(round((main_duration - phase) / bar_sec)))
    closing_start = round(phase + closing_bar * bar_sec, 4)

    # Assemble exact-length stereo audio
    final_chord_sec = None
    if is_tears_of_joy and len(stereo) >= int(135.5 * SR) and 55.0 <= total_duration <= 136.0:
        # Use Tears of Joy's iconic real final band chord at Bar 68 (131.886s -> 135.486s)!
        # Choose target final chord bar so natural 1.7..3.6s ringout lands cleanly at total_duration
        target_end_bar = int(math.floor((total_duration - 1.65 - phase) / bar_sec))
        # Align splice on a harmonic 4-bar / 8-bar boundary if trimming needed
        if target_end_bar < 68:
            bars_to_skip = 68 - target_end_bar
            bar_a = min(max(16, target_end_bar - 10), 31)
            bar_b = bar_a + bars_to_skip
            t_a = phase + bar_a * bar_sec
            t_b = phase + bar_b * bar_sec
            i_a = int(round(t_a * SR))
            i_b = int(round(t_b * SR))
            xf = int(round(0.050 * SR))
            n_b = n_total - i_a
            part_a = stereo[:i_a + xf]
            part_b = stereo[max(0, i_b - xf):i_b + n_b]
            if len(part_b) < n_b + xf:
                part_b = np.vstack([part_b, np.zeros((n_b + xf - len(part_b), 2), dtype=np.float32)])
            out = np.zeros((n_total, 2), dtype=np.float32)
            out[:i_a - xf] = part_a[:i_a - xf]
            ang = np.linspace(0.0, np.pi * 0.5, 2 * xf, dtype=np.float32)[:, None]
            out[i_a - xf:i_a + xf] = part_a[i_a - xf:i_a + xf] * np.cos(ang) + part_b[:2 * xf] * np.sin(ang)
            out[i_a + xf:] = part_b[2 * xf:2 * xf + (n_total - (i_a + xf))]
            final_chord_sec = round(phase + target_end_bar * bar_sec, 4)
        else:
            out = stereo[:n_total].copy()
            if len(out) < n_total:
                out = np.vstack([out, np.zeros((n_total - len(out), 2), dtype=np.float32)])
            final_chord_sec = round(phase + 68 * bar_sec, 4)
    else:
        # Universal audio fit: trim if longer, smooth bar-aligned loop crossfade if shorter!
        if len(stereo) >= n_total:
            out = stereo[:n_total].copy()
        else:
            out = np.zeros((n_total, 2), dtype=np.float32)
            xf = int(round(0.25 * SR))
            src_len = len(stereo)
            pos = 0
            first = True
            while pos < n_total:
                rem = n_total - pos
                take = min(src_len, rem)
                if first:
                    out[pos:pos + take] = stereo[:take]
                    first = False
                else:
                    ov = min(xf, pos, take)
                    ang = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)[:, None]
                    out[pos - ov:pos] = out[pos - ov:pos] * np.cos(ang) + stereo[:ov] * np.sin(ang)
                    if take > ov:
                        out[pos:pos + take - ov] = stereo[ov:take]
                    pos -= ov
                pos += take
        final_chord_sec = round(total_duration - 2.0, 4)

    # Normalize cleanly to -0.8 dBTP (0.91)
    peak = float(np.max(np.abs(out))) + 1e-8
    out = out * (0.91 / peak)

    # Apply classy warm debriefing ducking during Closing Debriefing section if enabled
    if has_closing_title and closing_duration >= 10.0 and duck_db < -0.2:
        duck_gain = float(10.0 ** (duck_db / 20.0))
        t_vec = np.arange(n_total, dtype=np.float32) / SR
        gain = np.ones(n_total, dtype=np.float32)
        d0 = closing_start + 0.3
        d1 = min(d0 + 2.0, total_duration - 3.0)
        swell_end = final_chord_sec if (final_chord_sec and final_chord_sec > d1 + 2.0) else (total_duration - 2.5)
        swell_start = max(d1 + 0.5, swell_end - 2.2)

        m1 = (t_vec >= d0) & (t_vec < d1)
        gain[m1] = 1.0 - (1.0 - duck_gain) * (0.5 - 0.5 * np.cos(np.pi * (t_vec[m1] - d0) / max(d1 - d0, 0.1)))
        gain[(t_vec >= d1) & (t_vec < swell_start)] = duck_gain
        m2 = (t_vec >= swell_start) & (t_vec < swell_end)
        swell_target = min(0.92, duck_gain + 0.22)
        gain[m2] = duck_gain + (swell_target - duck_gain) * (0.5 - 0.5 * np.cos(np.pi * (t_vec[m2] - swell_start) / max(swell_end - swell_start, 0.1)))
        gain[t_vec >= swell_end] = swell_target
        out *= gain[:, None]

    # Anti-click fade-in + silky fade-out
    fi = int(0.05 * SR)
    fo = int(min(1.6, total_duration * 0.1) * SR)
    out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None] ** 1.5

    pcm = np.clip(out * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(out_wav_path, SR, pcm)

    # Per-frame (30fps) kick/bass & onset pulse map
    total_frames = int(round(total_duration * fps))
    mono = out.mean(axis=1)
    sos_k = butter(3, [40, 165], btype="band", fs=SR, output="sos")
    k_sig = sosfilt(sos_k, mono)
    spf = SR / fps
    bass_f = np.zeros(total_frames, dtype=np.float32)
    for fi_idx in range(total_frames):
        s0 = int(round(fi_idx * spf))
        s1 = min(n_total, int(round((fi_idx + 1) * spf)))
        bass_f[fi_idx] = float(np.sqrt(np.mean(k_sig[s0:s1] ** 2)))

    ref_slice = bass_f[:min(total_frames, int(main_duration * fps))]
    bass_norm = np.clip(bass_f / (np.percentile(ref_slice, 98) + 1e-6), 0.0, 1.0)
    kick_onset = np.maximum(0.0, np.diff(bass_norm, prepend=bass_norm[0]))
    nz = kick_onset[kick_onset > 0.008]
    kick_onset = np.clip(kick_onset / (np.percentile(nz, 95) if len(nz) > 10 else 0.1), 0.0, 1.0)
    pulse = np.zeros(total_frames, dtype=np.float32)
    val = 0.0
    for i in range(total_frames):
        val = max(float(kick_onset[i]), val * 0.72)
        pulse[i] = val

    return {
        "bpm": round(bpm, 3),
        "beat_sec": round(beat_sec, 4),
        "bar_sec": round(bar_sec, 4),
        "phase_sec": round(phase, 4),
        "closing_bar": closing_bar,
        "closing_start": closing_start,
        "final_chord_sec": final_chord_sec,
        "total_duration": round(total_duration, 3),
        "bass": [round(float(x), 3) for x in bass_norm],
        "pulse": [round(float(x), 3) for x in pulse],
    }


# ================= 4. SMART DYNAMIC STORYBOARD GENERATOR =================
def build_dynamic_storyboard(photos: list, beat: dict, config: dict, job_id: str):
    """
    Turns ANY uploaded set of 1..40+ photos into a beat-locked Pop-Art Comic Book storyboard:
    - Intro Cover (Bar 00..03) with 4 corner teasers + Head Title + Subtitle
    - Dynamic body scenes locked to musical bars (auto-pairing portraits into splits/trios,
      auto-detecting similar consecutive shots into live pose-snaps, full-canvas heroes for landscapes)
    - Living 12-Panel Comic Wall (last 4 bars of main highlight)
    - Optional Extended Closing Debriefing Title Screen (~30s/60s)
    """
    phase = beat["phase_sec"]
    bar_sec = beat["bar_sec"]
    bar_t = lambda n: round(phase + n * bar_sec, 4)

    n_photos = len(photos)
    if n_photos == 0:
        raise ValueError("Minimal upload 1 foto untuk membuat video.")

    def ref_photo(p):
        return {
            "id": p["id"],
            "hd": f"/api/jobs/{job_id}/assets/hd/{p['id']}.jpg",
            "bg": f"/api/jobs/{job_id}/assets/bg/{p['id']}.jpg" if p["mode"] == "true_25d" else None,
            "fg": f"/api/jobs/{job_id}/assets/fg/{p['id']}.png" if p["mode"] == "true_25d" else None,
            "mode": p["mode"],
            "pos_y": p["pos_y"],
            "orient": p["orient"],
        }

    # Pick 4 well-spaced intro corner teasers
    intro_teasers = []
    for k in range(4):
        p = photos[(k * max(1, n_photos // 4)) % n_photos]
        intro_teasers.append({"url": f"/api/jobs/{job_id}/assets/hd/{p['id']}.jpg", "pos_y": p["pos_y"]})

    # Smart grouping of uploaded photos into dynamic comic scene units
    scene_units = []
    i = 0
    while i < n_photos:
        p0 = photos[i]
        # Check if next photo is very similar in composition/color -> Comic Action Pose-Snap!
        is_sim_next = False
        if i + 1 < n_photos and photos[i + 1]["orient"] == p0["orient"]:
            sim = float(np.dot(p0["sig"], photos[i + 1]["sig"]))
            if sim > 0.965:
                is_sim_next = True

        if p0["orient"] == "landscape":
            if is_sim_next:
                scene_units.append({"type": "hero_snap", "photos": [ref_photo(p0), ref_photo(photos[i + 1])]})
                i += 2
            else:
                scene_units.append({"type": "hero_single", "photos": [ref_photo(p0)]})
                i += 1
        else:
            # Portrait photo! Look ahead to form Dual Snap, Dual Split, or Trio Spread
            if is_sim_next and i + 2 < n_photos and photos[i + 2]["orient"] == "portrait":
                scene_units.append({
                    "type": "dual_snap",
                    "photos": [ref_photo(p0), ref_photo(photos[i + 1]), ref_photo(photos[i + 2])]
                })
                i += 3
            elif i + 1 < n_photos and photos[i + 1]["orient"] == "portrait":
                scene_units.append({
                    "type": "dual_split",
                    "photos": [ref_photo(p0), ref_photo(photos[i + 1])]
                })
                i += 2
            else:
                # Single portrait -> showcase in glorious Trio Comic Spread with 2 flanking photos!
                flank1 = photos[(i - 1) % n_photos]
                flank2 = photos[(i + 1) % n_photos]
                scene_units.append({
                    "type": "trio_spread",
                    "photos": [ref_photo(p0), ref_photo(flank1), ref_photo(flank2)]
                })
                i += 1

    # Distribute musical bars cleanly across Intro (4 bars) + Body Scenes + Living Comic Wall (4 bars)
    closing_bar = beat["closing_bar"]
    intro_bars = 4
    wall_bars = 4 if closing_bar >= 14 else 2
    wall_bar = max(intro_bars + 2, closing_bar - wall_bars)
    body_bars_total = wall_bar - intro_bars

    # If user uploaded very few photos (e.g. 2-3), cycle scenes gracefully so video stays lively;
    # if many scenes (> body_bars_total // 2), allocate minimum 1-2 bars each!
    while len(scene_units) < max(3, body_bars_total // 4):
        scene_units.append(dict(scene_units[len(scene_units) % len(scene_units)]))
    if len(scene_units) > body_bars_total:
        scene_units = scene_units[:body_bars_total]

    # Allocate integer bar counts to each scene summing EXACTLY to body_bars_total!
    n_sc = len(scene_units)
    base_b = body_bars_total // n_sc
    rem_b = body_bars_total % n_sc
    bar_allocs = [base_b + (1 if k < rem_b else 0) for k in range(n_sc)]

    # Assign vibrant FamilyMart comic themes cleanly across 3 visual acts
    theme_order = ["cafe", "kitchen", "pos", "pride"]
    scenes_out = []
    cur_bar = intro_bars
    prev_theme = None
    for idx, (unit, b_cnt) in enumerate(zip(scene_units, bar_allocs)):
        act_idx = min(3, int(idx * 3 / max(n_sc, 1)))
        if idx == n_sc - 1 and n_sc >= 4:
            theme = "pride"
        else:
            theme = theme_order[act_idx]
        t0 = bar_t(cur_bar)
        t1 = bar_t(cur_bar + b_cnt)
        t_snap = bar_t(cur_bar + max(1, b_cnt // 2)) if unit["type"] in ("hero_snap", "dual_snap") else None
        wipe_in = (idx == 0) or (theme != prev_theme and theme != "pride")
        scenes_out.append({
            "type": unit["type"],
            "theme": theme,
            "t_start": t0,
            "t_end": t1,
            "t_snap": t_snap,
            "wipe_in": wipe_in,
            "photos": unit["photos"],
        })
        prev_theme = theme
        cur_bar += b_cnt

    # Living 12-Panel Comic Wall photos (cycles cleanly if < 12 uploads)
    wall_photos = []
    for k in range(12):
        p = photos[k % n_photos]
        # Slightly higher crop for portrait cells inside horizontal 4x3 wall grid so faces stay centered
        wy = max(36, p["pos_y"] - (12 if p["orient"] == "portrait" else 2))
        wall_photos.append({"url": f"/api/jobs/{job_id}/assets/hd/{p['id']}.jpg", "pos_y": wy})

    return {
        "job_id": job_id,
        "fps": 30,
        "main_duration": config["main_duration"],
        "closing_duration": config["closing_duration"] if config["has_closing_title"] else 0,
        "total_duration": beat["total_duration"],
        "has_closing_title": bool(config["has_closing_title"]),
        "title_line1": config.get("title_line1", "THE FUTURE OF"),
        "title_line2": config.get("title_line2", "FAMILYMART"),
        "title_line3": config.get("title_line3", "INDONESIA"),
        "subtitle_line1": config.get("subtitle_line1", ""),
        "subtitle_line2": config.get("subtitle_line2", ""),
        "beat": beat,
        "intro_teasers": intro_teasers,
        "scenes": scenes_out,
        "wall_start": bar_t(wall_bar),
        "closing_start": beat["closing_start"],
        "wall_photos": wall_photos,
        "audio_url": f"/api/jobs/{job_id}/audio.wav",
    }


# ================= 5. CHROME RENDER WORKER CLI (CALLED BY APP SUBPROCESSES) =================
def run_render_worker(worker_id: int, num_workers: int, base_url: str, job_id: str, frames_dir: str, total_frames: int):
    from playwright.sync_api import sync_playwright
    browser_exe = find_browser()
    indices = list(range(worker_id, total_frames, num_workers))
    url = f"{base_url}/static/comic_engine.html?job={job_id}"
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=browser_exe,
            headless=True,
            args=["--no-sandbox", "--force-device-scale-factor=1", "--hide-scrollbars"],
        )
        context = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page = context.new_page()
        page.goto(url, wait_until="load")
        page.evaluate("() => window.__readyPromise")
        cdp = context.new_cdp_session(page)
        for idx in indices:
            page.evaluate("(f) => window.renderFrame(f)", idx)
            res = cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 94, "fromSurface": True})
            with open(os.path.join(frames_dir, f"frame_{idx:05d}.jpg"), "wb") as f:
                f.write(base64.b64decode(res["data"]))
        browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--base-url", type=str, required=True)
    ap.add_argument("--job-id", type=str, required=True)
    ap.add_argument("--frames-dir", type=str, required=True)
    ap.add_argument("--total-frames", type=int, required=True)
    args = ap.parse_args()
    run_render_worker(args.worker, args.workers, args.base_url, args.job_id, args.frames_dir, args.total_frames)
