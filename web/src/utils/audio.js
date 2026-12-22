/**
 * Pure-browser audio utilities:
 *  - Downsample Float32 PCM chunks to 16 kHz mono 16-bit WAV (no ffmpeg needed!)
 *  - Synthesize subtle walkie-talkie radio chirps using Web Audio API
 */

function mergeBuffers(chunks) {
  const total = chunks.reduce((sum, arr) => sum + arr.length, 0);
  const merged = new Float32Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

function downsampleBuffer(buffer, inputRate, targetRate) {
  if (targetRate >= inputRate) return buffer;
  const ratio = inputRate / targetRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
      accum += buffer[i];
      count++;
    }
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

function writeString(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

export function encodeWav16k(floatChunks, inputSampleRate) {
  const targetRate = 16000;
  const merged = mergeBuffers(floatChunks);
  const samples = downsampleBuffer(merged, inputSampleRate, targetRate);

  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true); // Byte rate
  view.setUint16(32, 2, true); // Block align
  view.setUint16(34, 16, true); // Bits per sample
  writeString(view, 36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  return new Blob([view], { type: "audio/wav" });
}

let sharedChirpCtx = null;

function getChirpContext() {
  if (!sharedChirpCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    sharedChirpCtx = new AudioCtx();
  }
  if (sharedChirpCtx.state === "suspended") {
    sharedChirpCtx.resume().catch(() => {});
  }
  return sharedChirpCtx;
}

/** Play a subtle retro walkie-talkie chirp ("tx", "roger", or "error"). */
export function playChirp(type, enabled = true) {
  if (!enabled) return;
  try {
    const ctx = getChirpContext();
    const now = ctx.currentTime;

    const tone = (freq, start, dur, gainPeak = 0.055, wave = "sine") => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = wave;
      osc.frequency.setValueAtTime(freq, now + start);
      gain.gain.setValueAtTime(0.0001, now + start);
      gain.gain.linearRampToValueAtTime(gainPeak, now + start + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + start + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + start);
      osc.stop(now + start + dur + 0.02);
    };

    if (type === "tx") {
      tone(980, 0, 0.045, 0.05);
      tone(1320, 0.05, 0.055, 0.055);
    } else if (type === "roger") {
      tone(1480, 0, 0.05, 0.045);
      tone(1040, 0.06, 0.08, 0.045);
    } else if (type === "error") {
      tone(320, 0, 0.09, 0.05, "triangle");
      tone(220, 0.1, 0.14, 0.05, "triangle");
    }
  } catch {
    // AudioContext blocked or unavailable — harmless
  }
}
