// Pure In-Browser 1920x1080 Pop-Art Comic Book & Parallax Renderer (Canvas 2D)
// Runs identically for Live Preview (requestAnimationFrame) and Deterministic 30fps MP4 Export!

const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, t) => a + (b - a) * t;
const norm = (t, t0, t1) => clamp((t - t0) / Math.max(t1 - t0, 1e-6), 0, 1);
const easeOutCubic = x => 1 - Math.pow(1 - clamp(x), 3);
const easeInOutCubic = x => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const easeOutBack = (x, s = 1.85) => { x = clamp(x); const c3 = s + 1; return 1 + c3 * Math.pow(x - 1, 3) + s * Math.pow(x - 1, 2); };
const easeOutElastic = x => { x = clamp(x); return (x === 0 || x === 1) ? x : Math.pow(2, -10 * x) * Math.sin((x * 10 - 0.75) * (2 * Math.PI / 3)) + 1; };

// ================= 1. IN-BROWSER HD CLEAR & BRIGHT PHOTO ENHANCER =================
export async function processUploadedPhoto(file, enableHd = true) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const w0 = bmp.width, h0 = bmp.height;
  const longEdge = Math.max(w0, h0);
  const targetLong = Math.min(1920, Math.max(1280, longEdge));
  const sc = targetLong / longEdge;
  const w = Math.round(w0 * sc), h = Math.round(h0 * sc);

  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();

  if (enableHd) {
    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;
    const nPx = w * h;

    // Step 1: Sample channel means & luminance median for gentle daylight-warm white balance
    let sumR = 0, sumG = 0, sumB = 0;
    const lumHist = new Uint32Array(256);
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      sumR += r; sumG += g; sumB += b;
      lumHist[Math.min(255, (0.299 * r + 0.587 * g + 0.114 * b) | 0)]++;
    }
    const meanR = sumR / nPx, meanG = sumG / nPx, meanB = sumB / nPx;
    const avg = (meanR + meanG + meanB) / 3;
    const gR = clamp(1 + 0.36 * (avg / Math.max(1, meanR) - 1) + 0.014, 0.94, 1.09);
    const gG = clamp(1 + 0.36 * (avg / Math.max(1, meanG) - 1) - 0.004, 0.93, 1.07);
    const gB = clamp(1 + 0.36 * (avg / Math.max(1, meanB) - 1) - 0.010, 0.92, 1.08);

    // Find median luminance -> adaptive brightening gamma (preserves highlights, lifts dim indoor rooms!)
    let cum = 0, medL = 128;
    for (let l = 0; l < 256; l++) { cum += lumHist[l]; if (cum >= nPx * 0.5) { medL = l; break; } }
    const gamma = medL < 120 ? 0.87 : (medL < 142 ? 0.91 : 0.95);

    // Precompute tone LUT (gamma + shadow lift for faces under caps + mild punch S-curve)
    const lut = new Float32Array(256);
    for (let v = 0; v < 256; v++) {
      let x = Math.pow(v / 255, gamma);
      x = clamp(x + 0.075 * Math.pow(1 - x, 2.4) * x * 4.0);
      x = clamp(x + 0.028 * Math.sin(2 * Math.PI * (x - 0.5)));
      lut[v] = x * 255;
    }

    // Apply WB + tone curve + selective vibrance
    for (let i = 0; i < d.length; i += 4) {
      let r = lut[Math.min(255, Math.round(d[i] * gR))];
      let g = lut[Math.min(255, Math.round(d[i + 1] * gG))];
      let b = lut[Math.min(255, Math.round(d[i + 2] * gB))];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      const sat = mx > 1 ? (mx - mn) / mx : 0;
      const vib = 1.0 + 0.16 * (1.0 - sat * 0.65);
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      d[i]     = clamp(Math.round(luma + (r - luma) * vib), 0, 255);
      d[i + 1] = clamp(Math.round(luma + (g - luma) * vib), 0, 255);
      d[i + 2] = clamp(Math.round(luma + (b - luma) * vib), 0, 255);
    }

    // Subtle crisp 3x3 unsharp mask (HD detail polish without harshness)
    const copy = new Uint8ClampedArray(d);
    const amt = 0.36;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w * 4;
      for (let x = 1; x < w - 1; x++) {
        const idx = row + x * 4;
        for (let c = 0; c < 3; c++) {
          const blur = (
            copy[idx - w * 4 + c] + copy[idx + w * 4 + c] +
            copy[idx - 4 + c] + copy[idx + 4 + c] + copy[idx + c] * 2
          ) / 6;
          d[idx + c] = clamp(Math.round(copy[idx + c] + (copy[idx + c] - blur) * amt), 0, 255);
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  // Compute 16x16 visual signature for consecutive Pose-Snap detection + face-safe vertical center posY
  const sCv = document.createElement("canvas");
  sCv.width = 16; sCv.height = 16;
  const sCtx = sCv.getContext("2d", { willReadFrequently: true });
  sCtx.drawImage(cv, 0, 0, 16, 16);
  const sd = sCtx.getImageData(0, 0, 16, 16).data;
  const sig = new Float32Array(16 * 16 * 3);
  let normSq = 0;
  // Estimate subject vertical energy (rows with highest contrast/saturation -> avoids empty ceilings!)
  let wSum = 0, ySum = 0;
  for (let y = 0; y < 16; y++) {
    let rowEnergy = 0;
    for (let x = 0; x < 16; x++) {
      const k = (y * 16 + x) * 4;
      const r = sd[k], g = sd[k + 1], b = sd[k + 2];
      const o = (y * 16 + x) * 3;
      sig[o] = r; sig[o + 1] = g; sig[o + 2] = b;
      normSq += r * r + g * g + b * b;
      const sat = Math.max(r, g, b) - Math.min(r, g, b);
      const dark = 255 - (0.3 * r + 0.59 * g + 0.11 * b);
      rowEnergy += sat * 1.4 + dark * 0.7;
    }
    // Slight preference against extreme ceiling row 0..2
    const weight = rowEnergy * (y < 3 ? 0.35 : 1.0);
    wSum += weight;
    ySum += weight * ((y + 0.5) / 16);
  }
  const invN = 1 / (Math.sqrt(normSq) + 1e-6);
  for (let i = 0; i < sig.length; i++) sig[i] *= invN;

  const orient = h > w * 1.05 ? "portrait" : "landscape";
  const estCenter = wSum > 0 ? (ySum / wSum) * 100 : (orient === "portrait" ? 56 : 62);
  const posY = Math.round(clamp(estCenter, 42, 72));

  return { canvas: cv, width: w, height: h, orient, posY, sig };
}

function dotSig(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// ================= 2. DYNAMIC BEAT-LOCKED STORYBOARD BUILDER =================
export function buildStoryboard(photos, beat, config) {
  const n = photos.length;
  if (n === 0) throw new Error("Upload minimal 1 foto.");

  const phase = beat.phase_sec;
  const barSec = beat.bar_sec;
  const barT = k => phase + k * barSec;

  const introTeasers = [];
  for (let k = 0; k < 4; k++) {
    introTeasers.push(photos[(k * Math.max(1, Math.floor(n / 4))) % n]);
  }

  // Group photos intelligently into comic spreads + automatic pose-snap pairs!
  const units = [];
  let i = 0;
  while (i < n) {
    const p0 = photos[i];
    const simNext = (i + 1 < n && photos[i + 1].orient === p0.orient && dotSig(p0.sig, photos[i + 1].sig) > 0.962);
    if (p0.orient === "landscape") {
      if (simNext) {
        units.push({ type: "hero_snap", photos: [p0, photos[i + 1]] });
        i += 2;
      } else {
        units.push({ type: "hero_single", photos: [p0] });
        i += 1;
      }
    } else {
      if (simNext && i + 2 < n && photos[i + 2].orient === "portrait") {
        units.push({ type: "dual_snap", photos: [p0, photos[i + 1], photos[i + 2]] });
        i += 3;
      } else if (i + 1 < n && photos[i + 1].orient === "portrait") {
        units.push({ type: "dual_split", photos: [p0, photos[i + 1]] });
        i += 2;
      } else {
        units.push({
          type: "trio_spread",
          photos: [p0, photos[(i - 1 + n) % n], photos[(i + 1) % n]],
        });
        i += 1;
      }
    }
  }

  const closingBar = beat.closing_bar;
  const introBars = 4;
  const wallBars = closingBar >= 14 ? 4 : 2;
  const wallBar = Math.max(introBars + 2, closingBar - wallBars);
  const bodyBarsTotal = wallBar - introBars;

  while (units.length < Math.max(3, Math.floor(bodyBarsTotal / 4))) {
    units.push({ ...units[units.length % units.length] });
  }
  const activeUnits = units.slice(0, bodyBarsTotal);

  const nSc = activeUnits.length;
  const baseB = Math.floor(bodyBarsTotal / nSc);
  const remB = bodyBarsTotal % nSc;

  const themeOrder = ["cafe", "kitchen", "pos", "pride"];
  const scenes = [];
  let curBar = introBars;
  let prevTheme = null;
  for (let idx = 0; idx < nSc; idx++) {
    const u = activeUnits[idx];
    const bCnt = baseB + (idx < remB ? 1 : 0);
    const actIdx = Math.min(3, Math.floor((idx * 3) / Math.max(1, nSc)));
    const theme = (idx === nSc - 1 && nSc >= 4) ? "pride" : themeOrder[actIdx];
    const t0 = barT(curBar);
    const t1 = barT(curBar + bCnt);
    const tSnap = (u.type === "hero_snap" || u.type === "dual_snap") ? barT(curBar + Math.max(1, Math.floor(bCnt / 2))) : null;
    const wipeIn = idx === 0 || (theme !== prevTheme && theme !== "pride");
    scenes.push({ type: u.type, theme, t_start: t0, t_end: t1, t_snap: tSnap, wipe_in: wipeIn, photos: u.photos });
    prevTheme = theme;
    curBar += bCnt;
  }

  const wallPhotos = [];
  for (let k = 0; k < 12; k++) wallPhotos.push(photos[k % n]);

  return {
    fps: 30,
    total_duration: beat.total_duration,
    has_closing_title: Boolean(config.has_closing_title),
    enable_parallax: Boolean(config.enable_parallax),
    title_line1: config.title_line1 || "",
    title_line2: config.title_line2 || "",
    title_line3: config.title_line3 || "",
    subtitle_line1: config.subtitle_line1 || "",
    subtitle_line2: config.subtitle_line2 || "",
    beat,
    introTeasers,
    scenes,
    wall_start: barT(wallBar),
    closing_start: beat.closing_start,
    wallPhotos,
  };
}

// ================= 3. CINEMA-GRADE 1920x1080 CANVAS 2D COMIC ENGINE =================
const THEME_COLORS = {
  intro:   ["#00b856", "#0082cf", "#003e70"],
  cafe:    ["#00b856", "#007d42", "#182620"],
  kitchen: ["#ff8b26", "#e84e0f", "#5c1900"],
  pos:     ["#00a2f3", "#006db8", "#00335c"],
  pride:   ["#00b856", "#008cd6", "#003d66"],
  finale:  ["#006db8", "#0d1620", "#080d14"],
};

const STAR_SPECS = [
  ["#FFD400", "#00A850", 10, 1793, 121, 65],
  ["#FFD400", "#008CD6", 8,  960,  144, 60],
  ["#00D968", "#FFD400", 10, 1400, 118, 62],
  ["#FFD400", "#FF6B1A", 10, 1793, 123, 65],
  ["#FFD400", "#00D968", 8,  960,  944, 62],
  ["#008CD6", "#FFD400", 10, 124,  955, 62],
  ["#FFD400", "#00A850", 10, 1795, 955, 62],
  ["#00D968", "#FFFFFF", 8,  124,  120, 60],
];

export class ComicCanvasRenderer {
  constructor(canvas, plan) {
    this.canvas = canvas;
    this.canvas.width = 1920;
    this.canvas.height = 1080;
    this.ctx = canvas.getContext("2d", { alpha: false });
    this.plan = plan;

    // Pre-build halftone dot pattern & comic starburst path for blazing-fast 60fps rendering!
    this.halftoneDark = this._makeDotPattern(16, 2.2, "rgba(17,19,23,0.23)");
    this.halftoneGreen = this._makeDotPattern(16, 2.2, "rgba(0,217,104,0.24)");
    this.halftonePanel = this._makeDotPattern(10, 1.8, "rgba(17,19,23,0.22)");

    // Precompute flash/wipe/shake event lists from plan
    const b = plan.beat;
    const beatT = k => b.phase_sec + k * b.beat_sec;
    this.slashCuts = [];
    this.flashPops = [
      { t: beatT(5), d: 0.22, a: 0.45 },
      { t: beatT(6), d: 0.22, a: 0.50 },
      { t: beatT(7), d: 0.22, a: 0.45 },
    ];
    this.impactShakes = [beatT(5), beatT(6), beatT(7)];

    for (const sc of plan.scenes) {
      if (sc.wipe_in) {
        this.slashCuts.push(sc.t_start);
        this.impactShakes.push(sc.t_start);
      } else {
        this.flashPops.push({ t: sc.t_start, d: 0.22, a: 0.48 });
      }
      if (sc.t_snap) {
        this.flashPops.push({ t: sc.t_snap, d: 0.26, a: 0.72 });
        this.impactShakes.push(sc.t_snap);
      }
    }
    this.slashCuts.push(plan.wall_start);
    this.impactShakes.push(plan.wall_start);
    if (plan.has_closing_title) {
      this.flashPops.push({ t: plan.closing_start, d: 0.38, a: 0.72 });
      this.impactShakes.push(plan.closing_start);
    }
    if (b.final_chord_sec) {
      this.flashPops.push({ t: b.final_chord_sec, d: 0.55, a: 0.55 });
    }
  }

  updateText(cfg) {
    this.plan.title_line1 = cfg.title_line1 || "";
    this.plan.title_line2 = cfg.title_line2 || "";
    this.plan.title_line3 = cfg.title_line3 || "";
    this.plan.subtitle_line1 = cfg.subtitle_line1 || "";
    this.plan.subtitle_line2 = cfg.subtitle_line2 || "";
  }

  _makeDotPattern(size, r, color) {
    const c = document.createElement("canvas");
    c.width = size; c.height = size;
    const x = c.getContext("2d");
    x.fillStyle = color;
    x.beginPath();
    x.arc(size / 2, size / 2, r, 0, Math.PI * 2);
    x.fill();
    return this.ctx.createPattern(c, "repeat");
  }

  _getBeatEnv(t, frameIdx) {
    const b = this.plan.beat;
    const endCut = (b.final_chord_sec || this.plan.total_duration) + 0.35;
    if (t < b.phase_sec || t > endCut) {
      return { beatKick: 0, downKick: 0, groovePulse: 0, beatIndex: 0, beatSign: 1 };
    }
    const bf = (t - b.phase_sec) / b.beat_sec;
    const bIdx = Math.floor(bf);
    const bFrac = bf - bIdx;
    const beatKick = Math.exp(-bFrac * 6.8);
    const downKick = (bIdx % 4 === 0) ? Math.exp(-bFrac * 5.2) : 0;
    const fClamp = Math.min(frameIdx, b.pulse.length - 1);
    const audioPulse = b.pulse[fClamp] || 0;
    const audioBass = b.bass[fClamp] || 0.5;
    const groovePulse = clamp(0.55 * beatKick + 0.45 * audioPulse, 0, 1) * (0.65 + 0.35 * audioBass);
    return { beatKick, downKick, groovePulse, beatIndex: bIdx, beatSign: (bIdx % 2 === 0 ? 1 : -1) };
  }

  _drawBackdrop(themeName, angleDeg) {
    const ctx = this.ctx;
    const cols = THEME_COLORS[themeName] || THEME_COLORS.intro;
    const g = ctx.createRadialGradient(960, 486, 60, 960, 486, 1180);
    g.addColorStop(0, cols[0]);
    g.addColorStop(0.56, cols[1]);
    g.addColorStop(1, cols[2]);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 1920, 1080);

    // Rotating comic sunburst rays
    ctx.save();
    ctx.translate(960, 540);
    ctx.rotate((angleDeg * Math.PI) / 180);
    ctx.fillStyle = "rgba(255,255,255,0.12)";
    const rays = 18;
    const step = (Math.PI * 2) / rays;
    for (let i = 0; i < rays; i++) {
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.arc(0, 0, 1450, i * step, i * step + step * 0.5);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();

    // Ben-Day halftone dots overlay
    ctx.fillStyle = this.halftoneDark;
    ctx.fillRect(0, 0, 1920, 1080);
  }

  _drawStarburstPoly(cx, cy, scale, rotDeg, opacity = 0.22) {
    if (scale <= 0.01) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate((rotDeg * Math.PI) / 180);
    ctx.scale(scale, scale);
    ctx.globalAlpha = opacity;
    const spikes = 12;
    ctx.beginPath();
    for (let i = 0; i < spikes * 2; i++) {
      const ang = (i * Math.PI) / spikes - Math.PI / 2;
      const r = (i % 2 === 0) ? (440 + 35 * Math.sin(i * 2.1)) : (178 + 20 * Math.cos(i * 1.7));
      const x = Math.cos(ang) * r, y = Math.sin(ang) * r;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = "#FFD400";
    ctx.fill();
    ctx.lineWidth = 7;
    ctx.strokeStyle = "#111317";
    ctx.stroke();
    ctx.restore();
  }

  _drawGraphicStar(cx, cy, radius, fillHex, innerHex, spikes, t, tStart, bEnv, baseRot = -8) {
    const p = norm(t, tStart, tStart + 0.38);
    if (p <= 0) return;
    const sc = easeOutBack(p, 2.1) * (1 + 0.24 * bEnv.groovePulse);
    const rot = baseRot + (t - tStart) * 32 + bEnv.beatIndex * 18;
    const ctx = this.ctx;
    ctx.save();
    ctx.globalAlpha = clamp(p * 3);
    ctx.translate(cx, cy);
    ctx.rotate((rot * Math.PI) / 180);
    ctx.scale(sc, sc);

    const drawPoly = (rOut, rIn, fill, sw) => {
      ctx.beginPath();
      for (let i = 0; i < spikes * 2; i++) {
        const ang = (i * Math.PI) / spikes - Math.PI / 2;
        const r = i % 2 === 0 ? rOut : rIn;
        const x = Math.cos(ang) * r, y = Math.sin(ang) * r;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = sw;
      ctx.strokeStyle = "#111317";
      ctx.stroke();
    };
    ctx.shadowColor = "#111317";
    ctx.shadowOffsetX = 7;
    ctx.shadowOffsetY = 7;
    drawPoly(radius, radius * 0.44, fillHex, 6);
    ctx.shadowColor = "transparent";
    drawPoly(radius * 0.46, radius * 0.21, innerHex, 3);
    ctx.restore();
  }

  _drawCoverPhoto(photo, x, y, w, h, zoom = 1.04, panX = 0, panY = 0, customPosY = null) {
    const ctx = this.ctx;
    const img = photo.canvas;
    const iw = photo.width, ih = photo.height;
    const baseScale = Math.max(w / iw, h / ih);
    const dw = iw * baseScale * zoom;
    const dh = ih * baseScale * zoom;
    const posY = (customPosY !== null ? customPosY : photo.posY) / 100;
    const dx = x + (w - dw) * 0.5 + panX;
    const dy = y + (h - dh) * posY + panY;
    ctx.drawImage(img, dx, dy, dw, dh);
  }

  _drawComicPanel({
    x, y, w, h, rotDeg = 0, tx = 0, ty = 0, panelScale = 1,
    photo, photoZoom = 1.05, panX = 0, panY = 0,
    shineP = -1, borderW = 9, shadowOff = 14, customPosY = null,
  }) {
    const ctx = this.ctx;
    ctx.save();
    ctx.translate(x + w / 2 + tx, y + h / 2 + ty);
    ctx.rotate((rotDeg * Math.PI) / 180);
    ctx.scale(panelScale, panelScale);

    const hw = w / 2, hh = h / 2;

    // Hard comic offset drop shadow
    ctx.fillStyle = "#111317";
    ctx.fillRect(-hw + shadowOff, -hh + shadowOff, w, h);

    // Panel background & clipped photo
    ctx.save();
    ctx.beginPath();
    ctx.rect(-hw, -hh, w, h);
    ctx.clip();
    ctx.fillStyle = "#141820";
    ctx.fillRect(-hw, -hh, w, h);

    if (photo) {
      this._drawCoverPhoto(photo, -hw, -hh, w, h, photoZoom, panX, panY, customPosY);
    }

    // Subtle corner comic halftone vignette
    ctx.save();
    ctx.globalAlpha = 0.26;
    ctx.fillStyle = this.halftonePanel;
    ctx.fillRect(-hw, -hh, w, 34);
    ctx.fillRect(-hw, hh - 34, w, 34);
    ctx.restore();

    // Diagonal comic shine sweep
    if (shineP > 0 && shineP < 1) {
      const sx = lerp(-hw - w * 0.5, hw + w * 0.6, easeInOutCubic(shineP));
      ctx.save();
      ctx.transform(1, 0, -0.38, 1, sx, 0);
      const sg = ctx.createLinearGradient(-w * 0.22, 0, w * 0.22, 0);
      sg.addColorStop(0, "rgba(255,255,255,0)");
      sg.addColorStop(0.5, "rgba(255,255,255,0.28)");
      sg.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = sg;
      ctx.fillRect(-w * 0.22, -hh * 1.4, w * 0.44, h * 1.4);
      ctx.restore();
    }
    ctx.restore();

    // Inner crisp white trim + thick comic ink outer border
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(255,255,255,0.92)";
    ctx.strokeRect(-hw + borderW / 2 + 2, -hh + borderW / 2 + 2, w - borderW - 4, h - borderW - 4);
    ctx.lineWidth = borderW;
    ctx.strokeStyle = "#111317";
    ctx.strokeRect(-hw, -hh, w, h);
    ctx.restore();
  }

  _drawComicText3D(text, cx, cy, fontSize, fill, shadowColor, strokeW, rotDeg, scale, alpha, offX = 11, offY = 11) {
    if (!text || alpha <= 0.01) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(cx, cy);
    ctx.rotate((rotDeg * Math.PI) / 180);
    ctx.scale(scale, scale);
    ctx.font = `${fontSize}px 'Bangers', sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";

    // Auto-fit wide custom text safely inside 1720px
    const measured = ctx.measureText(text).width;
    if (measured > 1700) {
      const f = 1700 / measured;
      ctx.scale(f, f);
    }

    // Deep comic offset extrusion
    ctx.fillStyle = "#111317";
    ctx.fillText(text, offX + 5, offY + 5);
    ctx.fillStyle = shadowColor;
    ctx.fillText(text, offX, offY);
    ctx.fillStyle = "#111317";
    ctx.fillText(text, 6, 6);

    ctx.lineWidth = strokeW * 2;
    ctx.strokeStyle = "#111317";
    ctx.strokeText(text, 0, 0);
    ctx.fillStyle = fill;
    ctx.fillText(text, 0, 0);
    ctx.restore();
  }

  _drawSplitBrandTitle(text, cx, cy, fontSize, rotDeg, scale, alpha) {
    const clean = (text || "").trim();
    if (!clean || alpha <= 0.01) return;
    let leftTxt = clean, rightTxt = "";
    if (clean.toUpperCase() === "FAMILYMART") {
      leftTxt = "FAMILY"; rightTxt = "MART";
    } else {
      const parts = clean.split(/\s+/);
      if (parts.length >= 2) {
        const mid = Math.ceil(parts.length / 2);
        leftTxt = parts.slice(0, mid).join(" ") + " ";
        rightTxt = parts.slice(mid).join(" ");
      } else {
        const half = Math.ceil(clean.length / 2);
        leftTxt = clean.slice(0, half);
        rightTxt = clean.slice(half);
      }
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(cx, cy);
    ctx.rotate((rotDeg * Math.PI) / 180);
    ctx.scale(scale, scale);
    ctx.font = `${fontSize}px 'Bangers', sans-serif`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.lineJoin = "round";

    const wL = ctx.measureText(leftTxt).width;
    const wR = ctx.measureText(rightTxt).width;
    const totalW = wL + wR;
    if (totalW > 1720) {
      const f = 1720 / totalW;
      ctx.scale(f, f);
    }
    const x0 = -totalW / 2;

    const drawPart = (str, x, fill, shCol) => {
      ctx.fillStyle = "#111317"; ctx.fillText(str, x + 17, 17);
      ctx.fillStyle = shCol;     ctx.fillText(str, x + 12, 12);
      ctx.fillStyle = "#111317"; ctx.fillText(str, x + 6, 6);
      ctx.lineWidth = 12;
      ctx.strokeStyle = "#111317";
      ctx.strokeText(str, x, 0);
      ctx.fillStyle = fill;
      ctx.fillText(str, x, 0);
    };
    drawPart(leftTxt, x0, "#00D968", "#008CD6");
    if (rightTxt) drawPart(rightTxt, x0 + wL, "#36C2FF", "#00A850");
    ctx.restore();
  }

  _drawTitleLockup(t, tBase, bEnv, isClosing = false) {
    const ctx = this.ctx;
    const plan = this.plan;
    const BEAT = plan.beat.beat_sec;
    const idle = isClosing
      ? 1 + 0.011 * Math.sin((t - tBase) * 1.1) + 0.012 * bEnv.groovePulse * 0.5
      : 1 + 0.02 * bEnv.groovePulse;

    const tSt = isClosing ? tBase : plan.beat.phase_sec + plan.beat.bar_sec;
    const tL1 = isClosing ? tBase + 0.12 : plan.beat.phase_sec + 5 * BEAT;
    const tL2 = isClosing ? tBase + BEAT * 0.7 : plan.beat.phase_sec + 6 * BEAT;
    const tL3 = isClosing ? tBase + BEAT * 1.4 : plan.beat.phase_sec + 7 * BEAT;
    const tSub = isClosing ? tBase + BEAT * 2.4 : plan.beat.phase_sec + 2 * plan.beat.bar_sec;

    // 1. FamilyMart Stripe Bar
    const pSt = easeOutBack(norm(t, tSt, tSt + 0.44), 1.6);
    const aSt = clamp(norm(t, tSt, tSt + 0.16));
    if (aSt > 0.01) {
      ctx.save();
      ctx.globalAlpha = aSt;
      ctx.translate(960, 215);
      ctx.transform(1, 0, -0.28, 1, 0, 0);
      ctx.scale(Math.max(0.01, pSt), 1);
      const bw = 530, bh = 18;
      ctx.fillStyle = "#111317"; ctx.fillRect(-bw / 2 + 7, -bh / 2 + 7, bw, bh);
      ctx.fillStyle = "#00A850"; ctx.fillRect(-bw / 2, -bh / 2, bw * 0.47, bh);
      ctx.fillStyle = "#FFFFFF"; ctx.fillRect(-bw / 2 + bw * 0.47, -bh / 2, bw * 0.06, bh);
      ctx.fillStyle = "#008CD6"; ctx.fillRect(-bw / 2 + bw * 0.53, -bh / 2, bw * 0.47, bh);
      ctx.lineWidth = 5; ctx.strokeStyle = "#111317"; ctx.strokeRect(-bw / 2, -bh / 2, bw, bh);
      ctx.restore();
    }

    // 2. Title Line 1
    const p1 = easeOutBack(norm(t, tL1, tL1 + 0.46), 2.0);
    const a1 = clamp(norm(t, tL1, tL1 + 0.14));
    this._drawComicText3D(
      plan.title_line1, 960, 310 + lerp(-80, 0, p1),
      isClosing ? 106 : 102, "#FFFFFF", "#FFD400", 4.5, -2.0,
      lerp(0.35, 1.0, p1) * idle, a1, 10, 10
    );

    // 3. Brand Line 2 (Green + Blue Split)
    const p2 = easeOutBack(norm(t, tL2, tL2 + 0.50), 2.1);
    const a2 = clamp(norm(t, tL2, tL2 + 0.14));
    this._drawSplitBrandTitle(
      plan.title_line2, 960, 445,
      isClosing ? 176 : 170, lerp(5, -1.5, p2),
      lerp(0.25, 1.0, p2) * idle, a2
    );

    // 4. Banner Line 3 (INDONESIA)
    const l3 = (plan.title_line3 || "").trim();
    if (l3) {
      const p3 = easeOutBack(norm(t, tL3, tL3 + 0.48), 1.9);
      const a3 = clamp(norm(t, tL3, tL3 + 0.14));
      if (a3 > 0.01) {
        ctx.save();
        ctx.globalAlpha = a3;
        ctx.translate(960, 588 + lerp(75, 0, p3));
        ctx.rotate((-1.2 * Math.PI) / 180);
        ctx.transform(1, 0, -0.18, 1, 0, 0);
        const s3 = lerp(0.5, 1.0, p3) * idle;
        ctx.scale(s3, s3);

        ctx.font = `${isClosing ? 90 : 86}px 'Bangers', sans-serif`;
        const tw = Math.min(1400, ctx.measureText(l3).width);
        const bw = tw + 115, bh = 104;
        ctx.fillStyle = "#111317"; ctx.fillRect(-bw / 2 + 14, -bh / 2 + 14, bw, bh);
        ctx.fillStyle = "#00A850"; ctx.fillRect(-bw / 2 + 9, -bh / 2 + 9, bw, bh);
        ctx.fillStyle = "#111317"; ctx.fillRect(-bw / 2, -bh / 2, bw, bh);
        ctx.lineWidth = 6; ctx.strokeStyle = "#FFFFFF"; ctx.strokeRect(-bw / 2, -bh / 2, bw, bh);

        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#005EA8"; ctx.fillText(l3, 4, 7);
        ctx.fillStyle = "#FFD400"; ctx.fillText(l3, 0, 3);
        ctx.restore();
      }
    }

    // 5. Subtitle Comic Caption Box
    const s1 = (plan.subtitle_line1 || "").trim();
    const s2 = (plan.subtitle_line2 || "").trim();
    if (s1 || s2) {
      const pSub = easeOutBack(norm(t, tSub, tSub + 0.52), 1.45);
      const aSub = clamp(norm(t, tSub, tSub + 0.22));
      if (aSub > 0.01) {
        ctx.save();
        ctx.globalAlpha = aSub;
        ctx.translate(960, 775 + lerp(95, 0, pSub));
        ctx.scale(lerp(0.86, 1.0, pSub), lerp(0.86, 1.0, pSub));

        const bw = 1360, bh = (s1 && s2) ? 142 : 92;
        ctx.save();
        ctx.transform(1, 0, -0.07, 1, 0, 0);
        ctx.fillStyle = "#111317"; ctx.fillRect(-bw / 2 + 10, -bh / 2 + 10, bw, bh);
        ctx.fillStyle = "#FFFDF4"; ctx.fillRect(-bw / 2, -bh / 2, bw, bh);
        // Left green/blue accent stripe
        ctx.fillStyle = "#00A850"; ctx.fillRect(-bw / 2, -bh / 2, 18, bh / 2);
        ctx.fillStyle = "#008CD6"; ctx.fillRect(-bw / 2, 0, 18, bh / 2);
        ctx.lineWidth = 4; ctx.strokeStyle = "#111317";
        ctx.beginPath(); ctx.moveTo(-bw / 2 + 18, -bh / 2); ctx.lineTo(-bw / 2 + 18, bh / 2); ctx.stroke();
        ctx.lineWidth = 6; ctx.strokeRect(-bw / 2, -bh / 2, bw, bh);
        ctx.restore();

        const drawSubLine = (txt, yOff, emCol, lineAlpha) => {
          if (!txt || lineAlpha <= 0.01) return;
          ctx.save();
          ctx.globalAlpha = aSub * lineAlpha;
          ctx.font = "800 30px 'Plus Jakarta Sans', 'Montserrat', sans-serif";
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          const comma = txt.indexOf(",");
          const partA = (comma > 0 && comma < txt.length - 3) ? txt.slice(0, comma + 1) + " " : "";
          const partB = partA ? txt.slice(comma + 1).trim() : txt;
          const wA = ctx.measureText(partA).width;
          const wB = ctx.measureText(partB).width;
          const tot = wA + wB;
          const scFit = tot > 1240 ? 1240 / tot : 1;
          ctx.scale(scFit, scFit);
          const xStart = -tot / 2 + 8;

          // Yellow comic highlighter under emphasized second half
          ctx.fillStyle = "rgba(255,212,0,0.65)";
          ctx.fillRect(xStart + wA - 3, yOff + 2, wB + 6, 15);
          ctx.fillStyle = "#111317";
          if (partA) ctx.fillText(partA, xStart, yOff);
          ctx.fillStyle = emCol;
          ctx.fillText(partB, xStart + wA, yOff);
          ctx.restore();
        };

        const aLine1 = easeOutCubic(norm(t, tSub + 0.15, tSub + 0.60));
        const aLine2 = easeOutCubic(norm(t, tSub + BEAT * 1.4, tSub + BEAT * 2.4));
        if (s1 && s2) {
          drawSubLine(s1, -24, "#008A40", aLine1);
          drawSubLine(s2, 24, "#006BB8", aLine2);
        } else {
          drawSubLine(s1 || s2, 0, "#008A40", aLine1);
        }
        ctx.restore();
      }
    }
  }

  renderFrame(frameIdx) {
    const ctx = this.ctx;
    const plan = this.plan;
    const fps = plan.fps || 30;
    const t = frameIdx / fps;
    const b = plan.beat;
    const BEAT = b.beat_sec;
    const BAR = b.bar_sec;
    const beatT = k => b.phase_sec + k * BEAT;
    const bEnv = this._getBeatEnv(t, frameIdx);
    const cumP = b.cumPulse[Math.min(frameIdx, b.cumPulse.length - 1)] || 0;
    const pMult = plan.enable_parallax ? 1.0 : 0.25;

    // Determine active scene theme
    const introEnd = plan.scenes.length ? plan.scenes[0].t_start : plan.wall_start;
    let activeScene = null;
    let activeIdx = -1;
    let theme = "intro";
    if (t >= introEnd && t < plan.wall_start) {
      for (let i = 0; i < plan.scenes.length; i++) {
        if (t >= plan.scenes[i].t_start && t < plan.scenes[i].t_end) {
          activeScene = plan.scenes[i];
          activeIdx = i;
          theme = activeScene.theme;
          break;
        }
      }
      if (!activeScene) theme = "finale";
    } else if (t >= plan.wall_start) {
      theme = "finale";
    }

    // 1. Backdrop
    this._drawBackdrop(theme, t * 8.0 + cumP * 0.42);

    // 2. Beat-synced camera transform (shake + groove pulse + alternating micro-tilt)
    let shakeX = 0, shakeY = 0, shakeRot = 0;
    for (const it of this.impactShakes) {
      const dt = t - it;
      if (dt >= 0 && dt < 0.24) {
        const mag = (1 - dt / 0.24) * (1 - dt / 0.24) * 13.0;
        shakeX += Math.sin(dt * 95) * mag;
        shakeY += Math.cos(dt * 110) * mag * 0.65;
        shakeRot += Math.sin(dt * 80) * mag * 0.08;
      }
    }
    let dropStr = 1.0;
    if (t < introEnd) dropStr = 0.35;
    else if (plan.has_closing_title && t >= plan.closing_start + 1.2 && t < (b.final_chord_sec || plan.total_duration)) dropStr = 0.20;
    else if (t >= (b.final_chord_sec || plan.total_duration - 1.5)) dropStr = 0.08;

    const camScale = 1 + (0.015 * bEnv.groovePulse + 0.008 * bEnv.downKick) * dropStr;
    const camTilt = (0.42 * bEnv.beatSign * bEnv.groovePulse) * dropStr;
    const camY = (-4.5 * bEnv.groovePulse) * dropStr;

    ctx.save();
    ctx.translate(960 + shakeX, 540 + shakeY + camY);
    ctx.rotate(((shakeRot + camTilt) * Math.PI) / 180);
    ctx.scale(camScale, camScale);
    ctx.translate(-960, -540);

    // ================= DRAW ACTIVE SCENE =================
    if (t < introEnd) {
      // Corner photo strips popping ON BEATS 0, 1, 2, 3
      const tSpecs = [
        { x: 42, y: 48, w: 360, h: 238, dx: -420, dy: -120, rot: -6, t0: beatT(0) },
        { x: 1518, y: 48, w: 360, h: 238, dx: 420, dy: -120, rot: 5, t0: beatT(1) },
        { x: 42, y: 829, w: 305, h: 205, dx: -420, dy: 120, rot: 4.5, t0: beatT(2) },
        { x: 1583, y: 824, w: 295, h: 210, dx: 420, dy: 120, rot: -5, t0: beatT(3) },
      ];
      tSpecs.forEach((sp, i) => {
        const a = clamp(norm(t, sp.t0, sp.t0 + 0.16));
        if (a <= 0.01) return;
        const p = easeOutBack(norm(t, sp.t0, sp.t0 + 0.42), 1.5);
        const outPush = easeInOutCubic(norm(t, beatT(4), beatT(6))) * 20;
        const ox = sp.dx < 0 ? -outPush : outPush;
        ctx.save();
        ctx.globalAlpha = a;
        this._drawComicPanel({
          x: sp.x, y: sp.y, w: sp.w, h: sp.h,
          rotDeg: sp.rot,
          tx: lerp(sp.dx, 0, p) + ox,
          ty: lerp(sp.dy, 0, p) + Math.sin(t * 2.6 + i * 1.6) * 7,
          panelScale: 1 + 0.03 * bEnv.groovePulse,
          photo: plan.introTeasers[i],
          photoZoom: 1.04,
          borderW: 7, shadowOff: 10,
        });
        ctx.restore();
      });

      const bSc = easeOutElastic(norm(t, beatT(4), beatT(6))) * (1 + 0.08 * bEnv.groovePulse);
      this._drawStarburstPoly(960, 415, bSc, t * 14 + cumP * 0.5, 0.22);
      this._drawTitleLockup(t, b.phase_sec, bEnv, false);
      this._drawGraphicStar(255, 465, 56, "#FFD400", "#FFFFFF", 8, t, beatT(6), bEnv, -12);
      this._drawGraphicStar(1660, 465, 60, "#00D968", "#FFD400", 10, t, beatT(7), bEnv, 10);

    } else if (activeScene) {
      const sc = activeScene;
      const idx = activeIdx;
      const pSc = norm(t, sc.t_start, sc.t_end);
      const tilt = (idx % 2 === 0 ? -1.0 : 1.0);
      const dir = (idx % 2 === 0 ? 1 : -1);
      const sp = STAR_SPECS[idx % STAR_SPECS.length];
      const kickZoom = 0.024 * bEnv.groovePulse * pMult;

      if (sc.type === "hero_snap" && sc.photos.length >= 2) {
        const pIn = easeOutBack(norm(t, sc.t_start, sc.t_start + 0.46), 1.35);
        const snapped = t >= sc.t_snap;
        const swapKick = snapped ? 0.032 * Math.exp(-(t - sc.t_snap) * 6.5) : 0;
        this._drawComicPanel({
          x: 75, y: 68, w: 1770, h: 942,
          rotDeg: tilt + 0.4 * bEnv.beatSign * bEnv.groovePulse,
          ty: lerp(90, 0, pIn) - 6.0 * bEnv.groovePulse,
          panelScale: lerp(0.88, 1.0, pIn),
          photo: snapped ? sc.photos[1] : sc.photos[0],
          photoZoom: lerp(1.04, 1.17, pSc) + kickZoom + swapKick,
          panX: lerp(-26 * dir, 28 * dir, pSc) * pMult + 4 * bEnv.beatSign * bEnv.groovePulse,
          panY: lerp(10, -14, pSc) * pMult - 4 * bEnv.groovePulse,
          shineP: norm(t, sc.t_snap, sc.t_snap + 0.72),
        });
        this._drawGraphicStar(sp[3], sp[4], sp[5], sp[0], sp[1], sp[2], t, sc.t_snap, bEnv, 10);

      } else if (sc.type === "dual_snap" && sc.photos.length >= 3) {
        const pL = easeOutBack(norm(t, sc.t_start, sc.t_start + 0.44), 1.35);
        const pR = easeOutBack(norm(t, sc.t_start + BEAT * 0.5, sc.t_start + BEAT * 0.5 + 0.44), 1.35);
        const snapped = t >= sc.t_snap;
        const bL = (bEnv.beatIndex % 2 === 0 ? -7 : 2) * bEnv.groovePulse;
        const bR = (bEnv.beatIndex % 2 === 1 ? -7 : 2) * bEnv.groovePulse;
        this._drawComicPanel({
          x: 76, y: 74, w: 860, h: 930, rotDeg: -1.6,
          tx: lerp(-950, 0, pL), ty: bL,
          photo: snapped ? sc.photos[1] : sc.photos[0],
          photoZoom: lerp(1.04, 1.15, pSc) + kickZoom,
          panX: lerp(14, -14, pSc) * pMult, panY: lerp(8, -12, pSc) * pMult,
        });
        this._drawComicPanel({
          x: 984, y: 74, w: 860, h: 930, rotDeg: 1.5,
          tx: lerp(950, 0, pR), ty: bR,
          photo: sc.photos[2],
          photoZoom: lerp(1.05, 1.18, pSc) + kickZoom,
          panX: lerp(-20, 22, pSc) * pMult, panY: lerp(12, -14, pSc) * pMult,
          shineP: norm(t, sc.t_snap, sc.t_snap + 0.75),
        });
        this._drawGraphicStar(960, 144, 60, sp[0], sp[1], sp[2], t, sc.t_snap, bEnv, -8);

      } else if (sc.type === "dual_split" && sc.photos.length >= 2) {
        const pL = easeOutBack(norm(t, sc.t_start, sc.t_start + 0.44), 1.35);
        const pR = easeOutBack(norm(t, sc.t_start + BEAT, sc.t_start + BEAT + 0.44), 1.35);
        const bL = (bEnv.beatIndex % 2 === 0 ? -7.5 : 2.5) * bEnv.groovePulse;
        const bR = (bEnv.beatIndex % 2 === 1 ? -7.5 : 2.5) * bEnv.groovePulse;
        this._drawComicPanel({
          x: 76, y: 74, w: 860, h: 930, rotDeg: -1.6,
          ty: lerp(180, 0, pL) + bL,
          photo: sc.photos[0],
          photoZoom: lerp(1.04, 1.16, pSc) + kickZoom,
          panX: lerp(-16, 18, pSc) * pMult, panY: lerp(8, -10, pSc) * pMult,
        });
        this._drawComicPanel({
          x: 984, y: 74, w: 860, h: 930, rotDeg: 1.6,
          ty: lerp(-180, 0, pR) + bR,
          photo: sc.photos[1],
          photoZoom: lerp(1.04, 1.17, pSc) + kickZoom,
          panX: lerp(16, -20, pSc) * pMult, panY: lerp(12, -12, pSc) * pMult,
          shineP: norm(t, sc.t_start + BAR, sc.t_start + BAR + 0.75),
        });
        this._drawGraphicStar(960, 944, 62, sp[0], sp[1], sp[2], t, sc.t_start + BAR, bEnv, -8);

      } else if (sc.type === "trio_spread" && sc.photos.length >= 3) {
        const pC = easeOutBack(norm(t, sc.t_start, sc.t_start + 0.42), 1.4);
        const pL = easeOutBack(norm(t, sc.t_start + BEAT, sc.t_start + BEAT + 0.42), 1.35);
        const pR = easeOutBack(norm(t, sc.t_start + 2 * BEAT, sc.t_start + 2 * BEAT + 0.42), 1.35);
        const bSide = 5 * bEnv.beatSign * bEnv.groovePulse;
        this._drawComicPanel({
          x: 66, y: 128, w: 430, h: 820, rotDeg: -3.2,
          tx: lerp(-520, 0, pL), ty: bSide,
          photo: sc.photos[1], photoZoom: lerp(1.05, 1.14, pSc) + kickZoom * 0.6,
          panX: lerp(10, -10, pSc) * pMult,
        });
        this._drawComicPanel({
          x: 1424, y: 128, w: 430, h: 820, rotDeg: 3.2,
          tx: lerp(520, 0, pR), ty: -bSide,
          photo: sc.photos[2], photoZoom: lerp(1.05, 1.14, pSc) + kickZoom * 0.6,
          panX: lerp(-10, 10, pSc) * pMult,
        });
        this._drawComicPanel({
          x: 510, y: 66, w: 900, h: 948, rotDeg: -0.8,
          ty: lerp(150, 0, pC) - 7 * bEnv.groovePulse,
          panelScale: lerp(0.86, 1.0, pC),
          photo: sc.photos[0], photoZoom: lerp(1.04, 1.18, pSc) + kickZoom,
          panX: lerp(-16, 20, pSc) * pMult, panY: lerp(12, -14, pSc) * pMult,
          shineP: norm(t, sc.t_start + BAR * 1.5, sc.t_start + BAR * 1.5 + 0.75),
        });
        this._drawGraphicStar(1400, 118, 62, sp[0], sp[1], sp[2], t, sc.t_start + BAR * 1.5, bEnv, 10);

      } else {
        const pIn = easeOutBack(norm(t, sc.t_start, sc.t_start + 0.45), 1.3);
        const pullOut = (idx % 3 === 2);
        this._drawComicPanel({
          x: 75, y: 68, w: 1770, h: 942,
          rotDeg: tilt + 0.35 * bEnv.beatSign * bEnv.groovePulse,
          ty: -6.2 * bEnv.groovePulse,
          panelScale: lerp(0.88, 1.0, pIn),
          photo: sc.photos[0],
          photoZoom: lerp(pullOut ? 1.16 : 1.04, pullOut ? 1.04 : 1.16, pSc) + kickZoom,
          panX: lerp(-28 * dir, 28 * dir, pSc) * pMult + 4 * bEnv.beatSign * bEnv.groovePulse,
          panY: lerp(8, -10, pSc) * pMult - 4 * bEnv.groovePulse,
          shineP: norm(t, sc.t_start + BAR, sc.t_start + BAR + 0.75),
        });
        this._drawGraphicStar(sp[3], sp[4], sp[5], sp[0], sp[1], sp[2], t, sc.t_start + BAR * 0.6, bEnv, 9 * tilt);
      }

    } else {
      // ================= LIVING 12-PANEL COMIC WALL + CLOSING DEBRIEFING TITLE =================
      const T_WALL = plan.wall_start;
      const T_CLOSE = plan.closing_start;
      const T_END = b.final_chord_sec || (plan.total_duration - 1.5);
      const inClosing = plan.has_closing_title && t >= T_CLOSE;

      let wScale = 0.96, wX = 0, wRot = 0;
      if (!inClosing) {
        const pWall = norm(t, T_WALL, plan.has_closing_title ? T_CLOSE : T_END);
        wScale = lerp(1.22, 0.95, easeOutCubic(pWall));
        wX = lerp(32, 0, easeInOutCubic(pWall));
        wRot = lerp(-1.8, 0, easeInOutCubic(pWall));
      } else {
        const dtC = t - T_CLOSE;
        wScale = 0.95 + 0.025 * Math.sin(dtC * 0.16);
        wX = 20 * Math.sin(dtC * 0.12);
        wRot = 0.8 * Math.sin(dtC * 0.14);
      }

      // Draw 4x3 Living Comic Wall
      ctx.save();
      ctx.translate(960 + wX, 540);
      ctx.rotate((wRot * Math.PI) / 180);
      ctx.scale(wScale, wScale);
      const wallW = 2120, wallH = 1220;
      ctx.fillStyle = "#111317";
      ctx.fillRect(-wallW / 2, -wallH / 2, wallW, wallH);

      const gap = 18, pad = 22;
      const cellW = (wallW - pad * 2 - gap * 3) / 4;
      const cellH = (wallH - pad * 2 - gap * 2) / 3;

      for (let i = 0; i < 12; i++) {
        const r = Math.floor(i / 4), c = i % 4;
        const cx = -wallW / 2 + pad + c * (cellW + gap);
        const cy = -wallH / 2 + pad + r * (cellH + gap);
        const ph = plan.wallPhotos[i];
        const dir = (i % 2 === 0 ? 1 : -1);
        const activeCell = !inClosing && ((i % 2) === (bEnv.beatIndex % 2)) && (t < T_END);
        const speed = inClosing ? 0.35 : 1.05;
        const tRef = inClosing ? (t - T_CLOSE) : t;
        const px = Math.sin(tRef * speed + i * 0.75) * 11 * dir;
        const py = Math.cos(tRef * (speed * 0.8) + i * 1.1) * 6 * dir;
        const pz = 1.06 + (activeCell ? 0.045 * bEnv.groovePulse : 0.015 * Math.sin(tRef * 0.8 + i));
        const wy = Math.max(36, ph.posY - (ph.orient === "portrait" ? 12 : 2));

        ctx.save();
        ctx.beginPath();
        ctx.rect(cx, cy, cellW, cellH);
        ctx.clip();
        this._drawCoverPhoto(ph, cx, cy, cellW, cellH, pz, px, py, wy);
        ctx.restore();

        ctx.lineWidth = 6;
        ctx.strokeStyle = (activeCell && bEnv.groovePulse > 0.55) ? "#FFD400" : "#FFFDF4";
        ctx.strokeRect(cx, cy, cellW, cellH);
      }
      ctx.restore();

      // Closing Debriefing Vignette + Title Lockup
      if (plan.has_closing_title) {
        const pVign = easeInOutCubic(norm(t, T_CLOSE - 0.30, T_CLOSE + 0.55));
        if (pVign > 0.01) {
          ctx.save();
          ctx.globalAlpha = pVign;
          const vg = ctx.createRadialGradient(960, 540, 80, 960, 540, 1180);
          vg.addColorStop(0, "rgba(0, 74, 128, 0.80)");
          vg.addColorStop(1, "rgba(8, 18, 30, 0.93)");
          ctx.fillStyle = vg;
          ctx.fillRect(0, 0, 1920, 1080);
          ctx.globalAlpha = pVign * 0.90;
          ctx.fillStyle = this.halftoneGreen;
          ctx.fillRect(0, 0, 1920, 1080);
          ctx.restore();
        }
        if (t >= T_CLOSE - 0.05) {
          const dtC = Math.max(0, t - T_CLOSE);
          const cBurst = easeOutElastic(norm(t, T_CLOSE, T_CLOSE + 1.15)) * (1 + 0.04 * Math.sin(dtC * 1.6) + 0.025 * bEnv.groovePulse);
          this._drawStarburstPoly(960, 420, cBurst, dtC * 6.5, 0.22);
          this._drawTitleLockup(t, T_CLOSE, bEnv, true);
          const gentleEnv = { groovePulse: bEnv.groovePulse * 0.35, beatIndex: 0 };
          this._drawGraphicStar(232, 438, 56, "#FFD400", "#FFFFFF", 8, t, T_CLOSE + BEAT * 1.2, gentleEnv, -12);
          this._drawGraphicStar(1685, 438, 58, "#00D968", "#FFD400", 10, t, T_CLOSE + BEAT * 1.6, gentleEnv, 10);
        }
      }
    }

    ctx.restore(); // End camera rig

    // 3. Global Comic Page Outer Frame
    ctx.lineWidth = 11;
    ctx.strokeStyle = "#FFFDF4";
    ctx.strokeRect(20, 20, 1880, 1040);
    ctx.lineWidth = 8;
    ctx.strokeStyle = "#111317";
    ctx.strokeRect(14, 14, 1892, 1052);

    // 4. White Comic Impact Flashes
    let flashA = 0;
    for (const fp of this.flashPops) {
      const dt = t - fp.t;
      if (dt >= 0 && dt < fp.d) flashA = Math.max(flashA, fp.a * Math.pow(1 - dt / fp.d, 1.8));
    }
    if (flashA > 0.005) {
      ctx.save();
      ctx.globalAlpha = flashA;
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, 1920, 1080);
      ctx.restore();
    }

    // 5. Diagonal 3-Color Comic Ink-Slash Wipes
    for (const ct of this.slashCuts) {
      const dt = t - ct;
      if (dt >= -0.26 && dt <= 0.26) {
        const p = (dt + 0.26) / 0.52;
        const bx = lerp(-900, 2350, easeInOutCubic(p));
        const bars = [
          { x: bx - 360, w: 560, col: "#00A850" },
          { x: bx + 180, w: 340, col: "#FFD400" },
          { x: bx + 500, w: 560, col: "#008CD6" },
        ];
        ctx.save();
        ctx.transform(1, 0, -0.28, 1, 150, 0);
        for (const bar of bars) {
          ctx.fillStyle = bar.col;
          ctx.fillRect(bar.x, -120, bar.w, 1320);
          ctx.lineWidth = 8;
          ctx.strokeStyle = "#111317";
          ctx.strokeRect(bar.x, -120, bar.w, 1320);
        }
        ctx.restore();
        break;
      }
    }

    // 6. Final Smooth Curtain Fade-Out
    const fadeA = easeInOutCubic(norm(t, plan.total_duration - 1.35, plan.total_duration - 0.02));
    if (fadeA > 0.004) {
      ctx.save();
      ctx.globalAlpha = fadeA;
      ctx.fillStyle = "#0a0f14";
      ctx.fillRect(0, 0, 1920, 1080);
      ctx.restore();
    }
  }
}
