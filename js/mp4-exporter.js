// Hardware-Accelerated In-Browser Full HD MP4 Exporter
// Primary: WebCodecs (H.264 VideoEncoder + AAC AudioEncoder) + mp4-muxer -> faster-than-realtime genuine .mp4!
// Fallback: MediaRecorder (video/mp4 or video/webm) for browsers without WebCodecs.

import { Muxer, ArrayBufferTarget } from "./mp4-muxer.mjs";

async function findSupportedVideoConfig(width, height, fps, bitrate) {
  const codecs = ["avc1.640028", "avc1.4d002a", "avc1.420028"];
  const accels = ["prefer-hardware", "no-preference"];
  for (const hardwareAcceleration of accels) {
    for (const codec of codecs) {
      const cfg = { codec, width, height, bitrate, framerate: fps, hardwareAcceleration };
      try {
        const res = await VideoEncoder.isConfigSupported(cfg);
        if (res && res.supported) return cfg;
      } catch (_) {}
    }
  }
  return null;
}

async function findSupportedAudioConfig(sampleRate, numberOfChannels, bitrate) {
  const cfg = { codec: "mp4a.40.2", sampleRate, numberOfChannels, bitrate };
  try {
    const res = await AudioEncoder.isConfigSupported(cfg);
    if (res && res.supported) return cfg;
  } catch (_) {}
  return null;
}

async function exportWithWebCodecs(renderer, audioBuffer, quality, onProgress, signal) {
  const fps = renderer.plan.fps || 30;
  const totalDur = renderer.plan.total_duration;
  const totalFrames = Math.round(totalDur * fps);
  const width = 1920, height = 1080;
  const videoBitrate = quality === "compact" ? 3_800_000 : 10_500_000;
  const audioBitrate = quality === "compact" ? 128_000 : 192_000;

  const vCfg = await findSupportedVideoConfig(width, height, fps, videoBitrate);
  const aCfg = await findSupportedAudioConfig(audioBuffer.sampleRate, 2, audioBitrate);
  if (!vCfg || !aCfg) return null; // trigger fallback

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: { codec: "avc", width, height },
    audio: { codec: "aac", numberOfChannels: 2, sampleRate: audioBuffer.sampleRate },
    fastStart: "in-memory",
    firstTimestampBehavior: "offset",
  });

  let encodeError = null;
  const videoEncoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: e => { encodeError = e; },
  });
  videoEncoder.configure(vCfg);

  const audioEncoder = new AudioEncoder({
    output: (chunk, meta) => muxer.addAudioChunk(chunk, meta),
    error: e => { encodeError = e; },
  });
  audioEncoder.configure(aCfg);

  // 1. Encode all stereo audio chunks into AAC cleanly (takes ~0.5s!)
  onProgress(2, "Encoding audio AAC...", "");
  const sr = audioBuffer.sampleRate;
  const ch0 = audioBuffer.getChannelData(0);
  const ch1 = audioBuffer.numberOfChannels > 1 ? audioBuffer.getChannelData(1) : ch0;
  const chunkLen = 1024;
  const totalSamples = audioBuffer.length;

  for (let off = 0; off < totalSamples; off += chunkLen) {
    if (signal?.aborted) throw new Error("Dibatalkan");
    if (encodeError) throw encodeError;
    const len = Math.min(chunkLen, totalSamples - off);
    const planar = new Float32Array(len * 2);
    planar.set(ch0.subarray(off, off + len), 0);
    planar.set(ch1.subarray(off, off + len), len);

    const aData = new AudioData({
      format: "f32-planar",
      sampleRate: sr,
      numberOfFrames: len,
      numberOfChannels: 2,
      timestamp: Math.round((off / sr) * 1_000_000),
      data: planar,
    });
    audioEncoder.encode(aData);
    aData.close();
    if (audioEncoder.encodeQueueSize > 32) {
      await new Promise(r => setTimeout(r, 4));
    }
  }
  await audioEncoder.flush();
  audioEncoder.close();

  // 2. Render & hardware-encode all 1920x1080 frames deterministically!
  const t0 = performance.now();
  const frameDurUs = Math.round(1_000_000 / fps);
  const canvas = renderer.canvas;

  for (let f = 0; f < totalFrames; f++) {
    if (signal?.aborted) {
      videoEncoder.close();
      throw new Error("Dibatalkan");
    }
    if (encodeError) throw encodeError;

    // Backpressure so GPU queue stays smooth & memory stays low
    while (videoEncoder.encodeQueueSize > 8) {
      await new Promise(r => setTimeout(r, 4));
    }

    renderer.renderFrame(f);
    const vf = new VideoFrame(canvas, {
      timestamp: Math.round((f / fps) * 1_000_000),
      duration: frameDurUs,
    });
    videoEncoder.encode(vf, { keyFrame: f % 60 === 0 });
    vf.close();

    if (f % 15 === 0 || f === totalFrames - 1) {
      const elapsed = Math.max(0.1, (performance.now() - t0) / 1000);
      const effFps = (f + 1) / elapsed;
      const eta = Math.max(0, Math.round((totalFrames - f - 1) / Math.max(effFps, 1)));
      const pct = Math.min(97, Math.round(5 + ((f + 1) / totalFrames) * 92));
      onProgress(pct, `Merender ${f + 1}/${totalFrames} frame (${effFps.toFixed(1)} fps)`, eta);
      // Yield to browser paint loop so progress bar updates smoothly
      await new Promise(r => setTimeout(r, 0));
    }
  }

  onProgress(98, "Finalisasi MP4...", 0);
  await videoEncoder.flush();
  videoEncoder.close();
  muxer.finalize();

  return {
    blob: new Blob([target.buffer], { type: "video/mp4" }),
    ext: "mp4",
  };
}

async function exportWithMediaRecorder(renderer, audioBuffer, quality, onProgress, signal) {
  const fps = renderer.plan.fps || 30;
  const totalDur = renderer.plan.total_duration;
  const canvasStream = renderer.canvas.captureStream(fps);

  const actx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: audioBuffer.sampleRate });
  const dest = actx.createMediaStreamDestination();
  const src = actx.createBufferSource();
  src.buffer = audioBuffer;
  src.connect(dest);

  const combined = new MediaStream([
    ...canvasStream.getVideoTracks(),
    ...dest.stream.getAudioTracks(),
  ]);

  const candidates = [
    { mime: "video/mp4;codecs=avc1,mp4a.40.2", ext: "mp4" },
    { mime: "video/webm;codecs=vp9,opus", ext: "webm" },
    { mime: "video/webm;codecs=vp8,opus", ext: "webm" },
    { mime: "video/webm", ext: "webm" },
  ];
  const chosen = candidates.find(c => MediaRecorder.isTypeSupported(c.mime)) || { mime: "", ext: "webm" };
  const bitrate = quality === "compact" ? 3_800_000 : 10_000_000;
  const rec = new MediaRecorder(combined, chosen.mime ? { mimeType: chosen.mime, videoBitsPerSecond: bitrate } : { videoBitsPerSecond: bitrate });
  const chunks = [];
  rec.ondataavailable = e => { if (e.data && e.data.size > 0) chunks.push(e.data); };

  return await new Promise((resolve, reject) => {
    let raf = 0;
    const tStart = performance.now();
    rec.onstop = async () => {
      cancelAnimationFrame(raf);
      try { src.stop(); } catch (_) {}
      await actx.close();
      if (signal?.aborted) return reject(new Error("Dibatalkan"));
      resolve({ blob: new Blob(chunks, { type: chosen.mime || "video/webm" }), ext: chosen.ext });
    };
    rec.onerror = e => reject(e.error || new Error("MediaRecorder error"));

    rec.start(500);
    src.start(0);

    const step = () => {
      if (signal?.aborted) { rec.stop(); return; }
      const elapsed = (performance.now() - tStart) / 1000;
      const f = Math.min(Math.round(elapsed * fps), Math.round(totalDur * fps) - 1);
      renderer.renderFrame(f);
      const pct = Math.min(99, Math.round((elapsed / totalDur) * 100));
      onProgress(pct, `Merekam real-time ${Math.floor(elapsed)}/${Math.round(totalDur)} dtk`, Math.max(0, Math.round(totalDur - elapsed)));
      if (elapsed >= totalDur) {
        rec.stop();
        return;
      }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
  });
}

export async function exportVideoFile(renderer, audioBuffer, quality, onProgress, signal) {
  if (typeof VideoEncoder === "function" && typeof AudioEncoder === "function") {
    try {
      const res = await exportWithWebCodecs(renderer, audioBuffer, quality, onProgress, signal);
      if (res) return res;
    } catch (e) {
      if (signal?.aborted) throw e;
      console.warn("WebCodecs fallback to MediaRecorder:", e);
    }
  }
  return await exportWithMediaRecorder(renderer, audioBuffer, quality, onProgress, signal);
}
