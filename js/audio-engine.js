// In-Browser Audio Beat-Sync Engine (Web Audio API)
// Supports built-in Tears of Joy (exact 123.98 BPM graduation anthem with natural final chord),
// Jingles FamilyMart, and ANY user-uploaded MP3/WAV/M4A with automatic BPM & kick-pulse extraction!

const SR = 44100;

function encodeWavFromAudioBuffer(buffer) {
  const numCh = Math.min(2, buffer.numberOfChannels);
  const len = buffer.length;
  const bytesPerSample = 2;
  const blockAlign = numCh * bytesPerSample;
  const dataSize = len * blockAlign;
  const ab = new ArrayBuffer(44 + dataSize);
  const v = new DataView(ab);

  const wrStr = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
  wrStr(0, "RIFF");
  v.setUint32(4, 36 + dataSize, true);
  wrStr(8, "WAVE");
  wrStr(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, numCh, true);
  v.setUint32(24, buffer.sampleRate, true);
  v.setUint32(28, buffer.sampleRate * blockAlign, true);
  v.setUint16(32, blockAlign, true);
  v.setUint16(34, 16, true);
  wrStr(36, "data");
  v.setUint32(40, dataSize, true);

  const ch0 = buffer.getChannelData(0);
  const ch1 = numCh > 1 ? buffer.getChannelData(1) : ch0;
  let off = 44;
  for (let i = 0; i < len; i++) {
    const s0 = Math.max(-1, Math.min(1, ch0[i]));
    v.setInt16(off, s0 < 0 ? s0 * 32768 : s0 * 32767, true);
    off += 2;
    if (numCh > 1) {
      const s1 = Math.max(-1, Math.min(1, ch1[i]));
      v.setInt16(off, s1 < 0 ? s1 * 32768 : s1 * 32767, true);
      off += 2;
    }
  }
  return new Blob([ab], { type: "audio/wav" });
}

// Simple 2nd-order bandpass filter (kick/bass 45..165Hz) directly on Float32Array
function bandpassKick(mono, sr) {
  const f0 = 95.0;
  const Q = 0.85;
  const w0 = (2 * Math.PI * f0) / sr;
  const alpha = Math.sin(w0) / (2 * Q);
  const b0 = alpha, b1 = 0, b2 = -alpha;
  const a0 = 1 + alpha, a1 = -2 * Math.cos(w0), a2 = 1 - alpha;
  const nb0 = b0 / a0, nb1 = b1 / a0, nb2 = b2 / a0, na1 = a1 / a0, na2 = a2 / a0;

  const out = new Float32Array(mono.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < mono.length; i++) {
    const x0 = mono[i];
    const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
    out[i] = y0;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
  }
  return out;
}

function detectBpmAndPhase(mono, sr) {
  const kSig = bandpassKick(mono, sr);
  const hop = Math.round(sr / 100); // 10ms = 100 Hz
  const nFr = Math.floor(mono.length / hop);
  const env = new Float32Array(nFr);
  for (let i = 0; i < nFr; i++) {
    let sum = 0;
    const base = i * hop;
    for (let j = 0; j < hop; j++) { const v = kSig[base + j]; sum += v * v; }
    env[i] = Math.sqrt(sum / hop);
  }
  const flux = new Float32Array(nFr);
  let meanFlux = 0;
  for (let i = 1; i < nFr; i++) {
    const d = Math.max(0, env[i] - env[i - 1]);
    flux[i] = d;
    meanFlux += d;
  }
  meanFlux /= Math.max(1, nFr);

  // Autocorrelation for 90..150 BPM
  const maxFrames = Math.min(nFr, 4500);
  const minLag = Math.round(100 * 60 / 150); // 40
  const maxLag = Math.round(100 * 60 / 90);  // 67
  let bestLag = 50, bestAc = -1;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let acc = 0;
    for (let i = 0; i < maxFrames - lag; i++) {
      acc += (flux[i] - meanFlux) * (flux[i + lag] - meanFlux);
    }
    if (acc > bestAc) { bestAc = acc; bestLag = lag; }
  }
  const estBpm = 6000 / bestLag;

  // Fine BPM + phase search
  const scanSec = Math.min(mono.length / sr - 1.0, 45.0);
  let bestScore = -1, bestBpm = estBpm, bestPhase = 0;
  for (let bpm = Math.max(88, estBpm - 2.0); bpm <= Math.min(152, estBpm + 2.0); bpm += 0.1) {
    const period = 60.0 / bpm;
    for (let pStep = 0; pStep < 16; pStep++) {
      const phase = (pStep / 16) * period;
      let sc = 0, cnt = 0;
      for (let t = phase; t < scanSec; t += period) {
        const idx = Math.min(nFr - 1, Math.round(t * 100));
        let lm = 0;
        for (let k = Math.max(0, idx - 2); k <= Math.min(nFr - 1, idx + 2); k++) {
          if (flux[k] > lm) lm = flux[k];
        }
        sc += lm;
        cnt++;
      }
      if (cnt > 4 && sc / cnt > bestScore) {
        bestScore = sc / cnt;
        bestBpm = bpm;
        bestPhase = phase;
      }
    }
  }
  return { bpm: Math.round(bestBpm * 100) / 100, phase: Math.round(bestPhase * 1000) / 1000 };
}

function percentile(arr, p) {
  if (!arr.length) return 1;
  const copy = Array.from(arr).sort((a, b) => a - b);
  return copy[Math.min(copy.length - 1, Math.floor((p / 100) * copy.length))] || 1e-5;
}

export async function prepareAudioTrack({
  presetId,
  customAudioFile,
  mainDuration,
  closingDuration,
  hasClosingTitle,
  duckDb,
  fps = 30,
}) {
  let arrayBuf;
  let isTearsOfJoy = false;
  if (customAudioFile) {
    arrayBuf = await customAudioFile.arrayBuffer();
  } else {
    const url = presetId === "jingels" ? "/presets/jingels.mp3" : "/presets/tears_of_joy.mp3";
    isTearsOfJoy = presetId !== "jingels";
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Gagal memuat audio preset (${resp.status})`);
    arrayBuf = await resp.arrayBuffer();
  }

  // Decode into 44.1kHz stereo using OfflineAudioContext
  const tempCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SR });
  let decoded;
  try {
    decoded = await tempCtx.decodeAudioData(arrayBuf.slice(0));
  } finally {
    await tempCtx.close();
  }

  // Resample cleanly to 44100 Hz if browser decoded at 48000 Hz
  let srcBuf = decoded;
  if (decoded.sampleRate !== SR) {
    const resLen = Math.ceil(decoded.duration * SR);
    const offCtx = new OfflineAudioContext(2, resLen, SR);
    const srcNode = offCtx.createBufferSource();
    srcNode.buffer = decoded;
    srcNode.connect(offCtx.destination);
    srcNode.start(0);
    srcBuf = await offCtx.startRendering();
  }

  const srcL = srcBuf.getChannelData(0);
  const srcR = srcBuf.numberOfChannels > 1 ? srcBuf.getChannelData(1) : srcL;
  const srcLen = srcBuf.length;

  const totalDuration = mainDuration + (hasClosingTitle ? closingDuration : 0);
  const nTotal = Math.round(totalDuration * SR);

  let bpm, phase;
  if (isTearsOfJoy) {
    bpm = 123.980;
    phase = 0.2521;
  } else {
    const monoProbe = new Float32Array(Math.min(srcLen, SR * 55));
    for (let i = 0; i < monoProbe.length; i++) monoProbe[i] = 0.5 * (srcL[i] + srcR[i]);
    const det = detectBpmAndPhase(monoProbe, SR);
    bpm = det.bpm;
    phase = det.phase;
  }

  const beatSec = 60.0 / bpm;
  const barSec = 4.0 * beatSec;
  const closingBar = Math.max(8, Math.round((mainDuration - phase) / barSec));
  const closingStart = Math.round((phase + closingBar * barSec) * 10000) / 10000;

  const outL = new Float32Array(nTotal);
  const outR = new Float32Array(nTotal);
  let finalChordSec = Math.round((totalDuration - 2.0) * 1000) / 1000;

  if (isTearsOfJoy && srcLen >= Math.floor(135.2 * SR) && totalDuration >= 55 && totalDuration <= 136) {
    // Seamless harmonic splice so real final band chord (Bar 68) lands cleanly right before totalDuration!
    const targetEndBar = Math.floor((totalDuration - 1.65 - phase) / barSec);
    if (targetEndBar < 68) {
      const barsSkip = 68 - targetEndBar;
      const barA = Math.min(Math.max(16, targetEndBar - 10), 31);
      const barB = barA + barsSkip;
      const iA = Math.round((phase + barA * barSec) * SR);
      const iB = Math.round((phase + barB * barSec) * SR);
      const xf = Math.round(0.050 * SR);

      for (let i = 0; i < iA - xf && i < nTotal; i++) {
        outL[i] = srcL[i] || 0;
        outR[i] = srcR[i] || 0;
      }
      for (let k = 0; k < 2 * xf; k++) {
        const idxOut = iA - xf + k;
        if (idxOut < 0 || idxOut >= nTotal) continue;
        const ang = (k / (2 * xf)) * (Math.PI * 0.5);
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const idxB = iB - xf + k;
        outL[idxOut] = (srcL[idxOut] || 0) * ca + (srcL[idxB] || 0) * sa;
        outR[idxOut] = (srcR[idxOut] || 0) * ca + (srcR[idxB] || 0) * sa;
      }
      for (let idxOut = iA + xf; idxOut < nTotal; idxOut++) {
        const idxB = iB + (idxOut - iA);
        outL[idxOut] = idxB < srcLen ? srcL[idxB] : 0;
        outR[idxOut] = idxB < srcLen ? srcR[idxB] : 0;
      }
      finalChordSec = Math.round((phase + targetEndBar * barSec) * 10000) / 10000;
    } else {
      for (let i = 0; i < nTotal; i++) {
        outL[i] = i < srcLen ? srcL[i] : 0;
        outR[i] = i < srcLen ? srcR[i] : 0;
      }
      finalChordSec = Math.round((phase + 68 * barSec) * 10000) / 10000;
    }
  } else {
    // Universal trim or smooth crossfade loop for any custom uploaded song
    if (srcLen >= nTotal) {
      outL.set(srcL.subarray(0, nTotal));
      outR.set(srcR.subarray(0, nTotal));
    } else {
      const xf = Math.round(0.25 * SR);
      let pos = 0, first = true;
      while (pos < nTotal) {
        const take = Math.min(srcLen, nTotal - pos);
        if (first) {
          outL.set(srcL.subarray(0, take), pos);
          outR.set(srcR.subarray(0, take), pos);
          pos += take;
          first = false;
        } else {
          const ov = Math.min(xf, pos, take);
          for (let k = 0; k < ov; k++) {
            const ang = (k / ov) * (Math.PI * 0.5);
            const ca = Math.cos(ang), sa = Math.sin(ang);
            outL[pos - ov + k] = outL[pos - ov + k] * ca + srcL[k] * sa;
            outR[pos - ov + k] = outR[pos - ov + k] * ca + srcR[k] * sa;
          }
          const rem = Math.min(srcLen - ov, nTotal - pos);
          if (rem > 0) {
            outL.set(srcL.subarray(ov, ov + rem), pos);
            outR.set(srcR.subarray(ov, ov + rem), pos);
            pos += rem;
          } else break;
        }
      }
    }
  }

  // Normalize peak to -0.8 dBTP (0.91)
  let peak = 1e-6;
  for (let i = 0; i < nTotal; i++) {
    const a = Math.max(Math.abs(outL[i]), Math.abs(outR[i]));
    if (a > peak) peak = a;
  }
  const normGain = 0.91 / peak;

  // Apply warm Closing Debriefing volume ducking + smooth fades
  const doDuck = hasClosingTitle && closingDuration >= 10 && duckDb < -0.2;
  const duckGain = doDuck ? Math.pow(10, duckDb / 20) : 1.0;
  const d0 = closingStart + 0.3;
  const d1 = Math.min(d0 + 2.0, totalDuration - 3.0);
  const swellEnd = (finalChordSec && finalChordSec > d1 + 2.0) ? finalChordSec : (totalDuration - 2.5);
  const swellStart = Math.max(d1 + 0.5, swellEnd - 2.2);
  const swellTarget = Math.min(0.92, duckGain + 0.22);

  const fiSamples = Math.round(0.05 * SR);
  const foSamples = Math.round(Math.min(1.6, totalDuration * 0.1) * SR);

  for (let i = 0; i < nTotal; i++) {
    let g = normGain;
    if (doDuck) {
      const t = i / SR;
      if (t >= d0 && t < d1) {
        const p = (t - d0) / Math.max(0.1, d1 - d0);
        g *= 1.0 - (1.0 - duckGain) * (0.5 - 0.5 * Math.cos(Math.PI * p));
      } else if (t >= d1 && t < swellStart) {
        g *= duckGain;
      } else if (t >= swellStart && t < swellEnd) {
        const p = (t - swellStart) / Math.max(0.1, swellEnd - swellStart);
        g *= duckGain + (swellTarget - duckGain) * (0.5 - 0.5 * Math.cos(Math.PI * p));
      } else if (t >= swellEnd) {
        g *= swellTarget;
      }
    }
    if (i < fiSamples) g *= i / fiSamples;
    if (i >= nTotal - foSamples) g *= Math.pow((nTotal - i) / foSamples, 1.5);
    outL[i] *= g;
    outR[i] *= g;
  }

  // Construct final AudioBuffer for WebCodecs AudioEncoder + WAV Blob for Live Preview <audio>
  const offFinal = new OfflineAudioContext(2, nTotal, SR);
  const finalBuf = offFinal.createBuffer(2, nTotal, SR);
  finalBuf.getChannelData(0).set(outL);
  finalBuf.getChannelData(1).set(outR);
  const wavBlob = encodeWavFromAudioBuffer(finalBuf);
  const audioUrl = URL.createObjectURL(wavBlob);

  // Extract exact 30fps bass & kick-onset pulse curves
  const totalFrames = Math.round(totalDuration * fps);
  const monoOut = new Float32Array(nTotal);
  for (let i = 0; i < nTotal; i++) monoOut[i] = 0.5 * (outL[i] + outR[i]);
  const kickSig = bandpassKick(monoOut, SR);

  const spf = SR / fps;
  const bassRaw = new Float32Array(totalFrames);
  for (let fi = 0; fi < totalFrames; fi++) {
    const s0 = Math.round(fi * spf);
    const s1 = Math.min(nTotal, Math.round((fi + 1) * spf));
    let sum = 0;
    for (let j = s0; j < s1; j++) sum += kickSig[j] * kickSig[j];
    bassRaw[fi] = Math.sqrt(sum / Math.max(1, s1 - s0));
  }
  const refLen = Math.min(totalFrames, Math.round(mainDuration * fps));
  const p98 = percentile(bassRaw.subarray(0, refLen), 98);
  const bassNorm = new Float32Array(totalFrames);
  const onsetRaw = new Float32Array(totalFrames);
  const nzOnset = [];
  for (let i = 0; i < totalFrames; i++) {
    bassNorm[i] = Math.min(1, bassRaw[i] / (p98 + 1e-6));
    const d = i > 0 ? Math.max(0, bassNorm[i] - bassNorm[i - 1]) : 0;
    onsetRaw[i] = d;
    if (d > 0.008) nzOnset.push(d);
  }
  const p95On = nzOnset.length > 10 ? percentile(nzOnset, 95) : 0.1;
  const pulse = new Float32Array(totalFrames);
  const cumPulse = new Float32Array(totalFrames);
  let val = 0, acc = 0;
  for (let i = 0; i < totalFrames; i++) {
    const k = Math.min(1, onsetRaw[i] / (p95On + 1e-6));
    val = Math.max(k, val * 0.72);
    pulse[i] = val;
    acc += val;
    cumPulse[i] = acc;
  }

  return {
    audioBuffer: finalBuf,
    audioUrl,
    beat: {
      bpm,
      beat_sec: beatSec,
      bar_sec: barSec,
      phase_sec: phase,
      closing_bar: closingBar,
      closing_start: closingStart,
      final_chord_sec: finalChordSec,
      total_duration: totalDuration,
      bass: bassNorm,
      pulse,
      cumPulse,
    },
  };
}
