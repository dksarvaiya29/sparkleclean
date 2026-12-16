import {
  ALL_FORMATS,
  BlobSource,
  EncodedPacketSink,
  Input,
  InputAudioTrack,
  InputVideoTrack,
  VideoSample,
  VideoSampleSink
} from 'mediabunny';
import { ArrayBufferTarget, Muxer } from 'mp4-muxer';
import {
  buildRegionFromBox,
  buildSparkleAlphaAndMask,
  clampByte,
  DEFAULT_MASK_GROW,
  detectWatermarkRegion,
  DetectedRegion,
  formatAspectRatio,
  reverseAlphaAndMicroInpaint
} from './sparkleTemplate';

export interface CalibratedVideoWatermark {
  region: DetectedRegion;
  alphaMap: Float32Array;
  binaryMask: Uint8Array;
  logoColor: [number, number, number];
  peakOpacity: number;
  maskPixels: number;
}

export interface VideoSpecs {
  filename: string;
  width: number;
  height: number;
  aspectRatio: string;
  fps: number;
  duration: number;
  packetCount: number;
  estimatedTotalFrames: number;
  inputBitrate: number;
  videoCodec: string;
  hasAudio: boolean;
  audioCodec: string | null;
  audioChannels: number;
  audioSampleRate: number;
  rotation: number;
  colorSpace: VideoColorSpaceInit;
}

export interface VideoSession {
  file: File;
  input: Input;
  videoTrack: InputVideoTrack;
  audioTrack: InputAudioTrack | null;
  videoSink: VideoSampleSink;
  specs: VideoSpecs;
  meanData: Uint8ClampedArray;
  calibration: CalibratedVideoWatermark;
}

export interface VideoProgressInfo {
  frame: number;
  totalFrames: number;
  processingFps: number;
  etaSeconds: number;
  phase: 'decoding' | 'finalizing';
}

export interface VideoExportResult {
  blob: Blob;
  url: string;
  filename: string;
  frameCount: number;
  elapsedMs: number;
  codecLabel: string;
  targetBitrate: number;
}

/**
 * Pure calibration builder from a temporal-mean frame and an explicit or auto-detected region.
 */
export function buildCalibratedPatchFromMean(
  meanData: Uint8ClampedArray,
  W: number,
  H: number,
  overrideBox?: { centerX: number; centerY: number; starSize: number } | null,
  maskGrow = DEFAULT_MASK_GROW
): CalibratedVideoWatermark {
  const region = overrideBox
    ? buildRegionFromBox(W, H, overrideBox.centerX, overrideBox.centerY, overrideBox.starSize, 0.25, {
        detected: true,
        confidence: 1,
        deltaL: 40,
        sourceLabel: 'Manual box'
      })
    : detectWatermarkRegion(meanData, W, H);

  const { winX, winY, winW, winH } = region;
  const patch = new Uint8ClampedArray(winW * winH * 4);
  for (let py = 0; py < winH; py++) {
    const srcByte = ((winY + py) * W + winX) * 4;
    const dstByte = py * winW * 4;
    patch.set(meanData.subarray(srcByte, srcByte + winW * 4), dstByte);
  }

  const { alphaMap, binaryMask, logoColor, peakOpacity } = buildSparkleAlphaAndMask(
    patch,
    winW,
    winH,
    region,
    maskGrow
  );

  let maskPixels = 0;
  for (let i = 0; i < binaryMask.length; i++) {
    maskPixels += binaryMask[i];
  }

  return {
    region,
    alphaMap,
    binaryMask,
    logoColor,
    peakOpacity,
    maskPixels
  };
}

/**
 * Pure multi-frame temporal calibration: averages 12-16 keyframes so moving background texture
 * attenuates while the static corner Gemini / OmniFlash sparkle reinforces cleanly.
 */
export function calibrateSparkleFromKeyframes(
  framesRgba: Uint8ClampedArray[],
  W: number,
  H: number,
  maskGrow = DEFAULT_MASK_GROW
): { meanData: Uint8ClampedArray; calibration: CalibratedVideoWatermark } {
  if (framesRgba.length === 0) {
    throw new Error('At least one keyframe is required for calibration');
  }
  const totalBytes = W * H * 4;
  const meanData = new Uint8ClampedArray(totalBytes);

  if (framesRgba.length === 1) {
    meanData.set(framesRgba[0]);
  } else {
    const accum = new Uint32Array(totalBytes);
    for (let f = 0; f < framesRgba.length; f++) {
      const frame = framesRgba[f];
      for (let i = 0; i < totalBytes; i++) {
        accum[i] += frame[i];
      }
    }
    const n = framesRgba.length;
    for (let i = 0; i < totalBytes; i++) {
      meanData[i] = Math.round(accum[i] / n);
    }
  }

  const calibration = buildCalibratedPatchFromMean(meanData, W, H, null, maskGrow);
  return { meanData, calibration };
}

/**
 * Pure per-frame restoration on a local patch window (winW x winH) using calibrated alphaMap,
 * followed by high-alpha YUV420 chroma & quantization-noise stabilization for compressed video frames.
 */
export function applyFrameReverseAlpha(
  patchData: Uint8ClampedArray,
  winW: number,
  winH: number,
  alphaMap: Float32Array,
  logoColor: [number, number, number]
): Uint8ClampedArray {
  const out = reverseAlphaAndMicroInpaint(patchData, winW, winH, alphaMap, logoColor);
  const total = winW * winH;

  // Estimate clean outer-ring chroma offset from pixels immediately bordering the mark (alpha <= 0.02)
  // so 4:2:0 subsampling chroma errors amplified by 1/(1-a) are suppressed cleanly.
  let bgDr = 0, bgDg = 0, bgDb = 0, bgCnt = 0;
  for (let i = 0; i < total; i++) {
    if (alphaMap[i] <= 0.02) {
      const p4 = i * 4;
      const lum = 0.299 * out[p4] + 0.587 * out[p4 + 1] + 0.114 * out[p4 + 2];
      bgDr += out[p4] - lum;
      bgDg += out[p4 + 1] - lum;
      bgDb += out[p4 + 2] - lum;
      bgCnt++;
    }
  }
  const avgDr = bgCnt > 0 ? bgDr / bgCnt : 0;
  const avgDg = bgCnt > 0 ? bgDg / bgCnt : 0;
  const avgDb = bgCnt > 0 ? bgDb / bgCnt : 0;

  // Suppress amplified 7x quantization & chroma speckles strictly on high-alpha pixels (a > 0.45)
  const snap = new Uint8ClampedArray(out);
  for (let y = 1; y < winH - 1; y++) {
    const row = y * winW;
    for (let x = 1; x < winW - 1; x++) {
      const idx = row + x;
      const a = alphaMap[idx];
      if (a <= 0.45) continue;

      const p4 = idx * 4;
      let sumL = 0, sumW = 0;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const n4 = (idx + oy * winW + ox) * 4;
          const lum = 0.299 * snap[n4] + 0.587 * snap[n4 + 1] + 0.114 * snap[n4 + 2];
          const w = (ox === 0 && oy === 0) ? 2 : (ox === 0 || oy === 0 ? 1.5 : 1);
          sumL += lum * w;
          sumW += w;
        }
      }

      const curL = 0.299 * snap[p4] + 0.587 * snap[p4 + 1] + 0.114 * snap[p4 + 2];
      const smoothL = sumW > 0 ? sumL / sumW : curL;
      const lumaBlend = Math.min(0.62, (a - 0.45) * 1.45);
      const targetL = curL * (1 - lumaBlend) + smoothL * lumaBlend;

      const chromaBlend = Math.min(0.86, (a - 0.42) * 1.9);
      const curDr = snap[p4] - curL;
      const curDg = snap[p4 + 1] - curL;
      const curDb = snap[p4 + 2] - curL;

      out[p4] = clampByte(Math.round(targetL + curDr * (1 - chromaBlend) + avgDr * chromaBlend));
      out[p4 + 1] = clampByte(Math.round(targetL + curDg * (1 - chromaBlend) + avgDg * chromaBlend));
      out[p4 + 2] = clampByte(Math.round(targetL + curDb * (1 - chromaBlend) + avgDb * chromaBlend));
    }
  }

  return out;
}

/**
 * Pure 3-frame (t-1, t, t+1) temporal stabilization restricted strictly inside the watermark mask.
 * Eliminates high-frequency compression shimmer inside the restored mark without ghosting fast motion.
 */
export function temporalStabilizeMaskPatch(
  prevPatch: Uint8ClampedArray | null,
  currPatch: Uint8ClampedArray,
  nextPatch: Uint8ClampedArray | null,
  winW: number,
  winH: number,
  binaryMask: Uint8Array,
  alphaMap: Float32Array
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(currPatch);
  if (!prevPatch && !nextPatch) return out;

  const total = winW * winH;
  const motionThreshold = 26;

  for (let i = 0; i < total; i++) {
    const a = alphaMap[i];
    if (!binaryMask[i] && a <= 0.02) continue;

    const p4 = i * 4;
    const cR = currPatch[p4];
    const cG = currPatch[p4 + 1];
    const cB = currPatch[p4 + 2];
    const cL = 0.299 * cR + 0.587 * cG + 0.114 * cB;

    // Adaptive temporal blend strength scales modestly with alpha inside mark
    const maxNeighborWeight = Math.min(0.24, 0.1 + a * 0.16);
    let wCurr = 1.0;
    let sumR = cR;
    let sumG = cG;
    let sumB = cB;

    if (prevPatch) {
      const pL = 0.299 * prevPatch[p4] + 0.587 * prevPatch[p4 + 1] + 0.114 * prevPatch[p4 + 2];
      const d = Math.abs(cL - pL);
      if (d < motionThreshold) {
        const w = maxNeighborWeight * (1 - d / motionThreshold);
        sumR += prevPatch[p4] * w;
        sumG += prevPatch[p4 + 1] * w;
        sumB += prevPatch[p4 + 2] * w;
        wCurr += w;
      }
    }

    if (nextPatch) {
      const nL = 0.299 * nextPatch[p4] + 0.587 * nextPatch[p4 + 1] + 0.114 * nextPatch[p4 + 2];
      const d = Math.abs(cL - nL);
      if (d < motionThreshold) {
        const w = maxNeighborWeight * (1 - d / motionThreshold);
        sumR += nextPatch[p4] * w;
        sumG += nextPatch[p4 + 1] * w;
        sumB += nextPatch[p4 + 2] * w;
        wCurr += w;
      }
    }

    if (wCurr > 1.0) {
      out[p4] = clampByte(Math.round(sumR / wCurr));
      out[p4 + 1] = clampByte(Math.round(sumG / wCurr));
      out[p4 + 2] = clampByte(Math.round(sumB / wCurr));
    }
  }

  return out;
}

export function disposeVideoSession(session: VideoSession | null): void {
  if (!session) return;
  try {
    session.input.dispose();
  } catch {
    // ignore cleanup errors
  }
}

export function getCleanVideoFilename(name: string): string {
  const dot = name.lastIndexOf('.');
  const base = dot > 0 ? name.slice(0, dot) : name;
  return `${base}_clean.mp4`;
}

/**
 * Pure monotonic microsecond timestamp normalizer for MP4 muxing.
 * Handles negative AAC priming / edit-list pre-roll timestamps (e.g. -0.021333s),
 * non-finite values, zero/negative durations, and small non-monotonic container jitter
 * so `mp4-muxer`'s strict `timestamp >= 0` & monotonic invariants never fail.
 */
export function createTimestampNormalizerUs(options: {
  fallbackDurationUs?: number;
  strictlyIncreasing?: boolean;
} = {}): (timestampSec: number, durationSec: number) => { timestampUs: number; durationUs: number } {
  const fallbackDur = Math.max(1, Math.round(options.fallbackDurationUs ?? 21333));
  const strictlyIncreasing = Boolean(options.strictlyIncreasing);
  let shiftUs: number | null = null;
  let lastUs = -1;

  return (timestampSec: number, durationSec: number) => {
    const rawUs = Number.isFinite(timestampSec)
      ? Math.round(timestampSec * 1_000_000)
      : lastUs >= 0
        ? lastUs + fallbackDur
        : 0;

    if (shiftUs === null) {
      shiftUs = rawUs < 0 ? -rawUs : 0;
    }

    let timestampUs = Math.max(0, rawUs + shiftUs);
    if (lastUs >= 0) {
      const minNext = strictlyIncreasing ? lastUs + 1 : lastUs;
      if (timestampUs < minNext) {
        timestampUs = minNext;
      }
    }
    lastUs = timestampUs;

    const durationUs =
      Number.isFinite(durationSec) && durationSec > 0
        ? Math.max(1, Math.round(durationSec * 1_000_000))
        : fallbackDur;

    return { timestampUs, durationUs };
  };
}

/**
 * Inspects a local video file (.mp4, .mov, .webm) via mediabunny + WebCodecs,
 * samples 12-16 evenly spaced keyframes cleanly, and calibrates the corner sparkle watermark.
 */
export async function inspectVideoFile(file: File): Promise<VideoSession> {
  if (typeof VideoDecoder === 'undefined' || typeof VideoEncoder === 'undefined') {
    throw new Error('WebCodecs is not supported in this browser. Please use a modern Chromium or Edge browser.');
  }

  const input = new Input({
    source: new BlobSource(file),
    formats: ALL_FORMATS
  });

  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack) {
      throw new Error('No video track found in this file.');
    }

    const canDecode = await videoTrack.canDecode();
    if (!canDecode) {
      throw new Error('This browser cannot decode the video codec in this file.');
    }

    const audioTrack = await input.getPrimaryAudioTrack();
    const width = await videoTrack.getDisplayWidth();
    const height = await videoTrack.getDisplayHeight();
    const rotation = await videoTrack.getRotation();
    const colorSpace = await videoTrack.getColorSpace();
    const duration = Math.max(0.05, await videoTrack.computeDuration());
    const packetStats = await videoTrack.computePacketStats(512);
    const fpsMetrics = await videoTrack.computeFrameRateMetrics({ targetPacketCount: 256 });
    const codecRaw = await videoTrack.getCodec();

    const fps = Number.isFinite(fpsMetrics.bestGuessFrameRate) && fpsMetrics.bestGuessFrameRate > 1
      ? Math.round(fpsMetrics.bestGuessFrameRate * 100) / 100
      : Number.isFinite(packetStats.averagePacketRate) && packetStats.averagePacketRate > 1
        ? Math.round(packetStats.averagePacketRate * 100) / 100
        : 30;

    const audioCodec = audioTrack ? await audioTrack.getCodec() : null;
    const audioChannels = audioTrack ? await audioTrack.getNumberOfChannels() : 0;
    const audioSampleRate = audioTrack ? await audioTrack.getSampleRate() : 0;

    const totalFrames = Math.max(1, packetStats.packetCount || Math.round(duration * fps));
    const specs: VideoSpecs = {
      filename: file.name,
      width,
      height,
      aspectRatio: formatAspectRatio(width, height),
      fps,
      duration,
      packetCount: packetStats.packetCount,
      estimatedTotalFrames: totalFrames,
      inputBitrate: Number.isFinite(packetStats.averageBitrate) ? packetStats.averageBitrate : 0,
      videoCodec: codecRaw ?? 'unknown',
      hasAudio: Boolean(audioTrack),
      audioCodec: audioCodec ?? null,
      audioChannels,
      audioSampleRate,
      rotation,
      colorSpace
    };

    const videoSink = new VideoSampleSink(videoTrack);

    // Sample 12-16 evenly spaced keyframes without retaining multiple VideoSamples in memory
    const sampleCount = Math.min(14, Math.max(4, totalFrames));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D context unavailable.');

    const totalBytes = width * height * 4;
    const accum = new Uint32Array(totalBytes);
    let captured = 0;

    for (let i = 0; i < sampleCount; i++) {
      const t = sampleCount === 1 ? 0 : (i / (sampleCount - 1)) * Math.max(0, duration - 1 / Math.max(1, fps));
      let sample: VideoSample | null = null;
      try {
        sample = await videoSink.getSample(t);
        if (!sample) continue;
        ctx.clearRect(0, 0, width, height);
        sample.draw(ctx, 0, 0, width, height);
        const img = ctx.getImageData(0, 0, width, height).data;
        for (let b = 0; b < totalBytes; b++) {
          accum[b] += img[b];
        }
        captured++;
      } finally {
        if (sample) sample.close();
      }
    }

    if (captured === 0) {
      throw new Error('Could not decode any preview frames from this video.');
    }

    const meanData = new Uint8ClampedArray(totalBytes);
    for (let b = 0; b < totalBytes; b++) {
      meanData[b] = Math.round(accum[b] / captured);
    }

    const calibration = buildCalibratedPatchFromMean(meanData, width, height);

    return {
      file,
      input,
      videoTrack,
      audioTrack,
      videoSink,
      specs,
      meanData,
      calibration
    };
  } catch (err) {
    input.dispose();
    throw err;
  }
}

/**
 * Decodes a single frame at `timeSec` for the interactive Before/After preview scrubber.
 * Guarantees immediate `sample.close()` cleanup.
 */
export async function renderVideoPreviewAtTime(
  session: VideoSession,
  timeSec: number,
  calibration: CalibratedVideoWatermark
): Promise<{
  beforeImageData: ImageData;
  afterImageData: ImageData;
  actualTimestamp: number;
}> {
  const { width, height, duration, fps } = session.specs;
  const clamped = Math.max(0, Math.min(Math.max(0, duration - 0.5 / Math.max(1, fps)), timeSec));

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable.');

  let sample: VideoSample | null = null;
  try {
    sample = await session.videoSink.getSample(clamped);
    if (!sample) {
      sample = await session.videoSink.getSample(0);
    }
    if (!sample) {
      throw new Error('Unable to decode video frame at selected timestamp.');
    }

    sample.draw(ctx, 0, 0, width, height);
    const beforeImageData = ctx.getImageData(0, 0, width, height);
    const afterData = new Uint8ClampedArray(beforeImageData.data);

    if (calibration.region.detected && calibration.maskPixels > 0) {
      const { winX, winY, winW, winH } = calibration.region;
      const patch = ctx.getImageData(winX, winY, winW, winH).data;
      const cleaned = applyFrameReverseAlpha(
        patch,
        winW,
        winH,
        calibration.alphaMap,
        calibration.logoColor
      );

      for (let py = 0; py < winH; py++) {
        const dstByte = ((winY + py) * width + winX) * 4;
        const srcByte = py * winW * 4;
        afterData.set(cleaned.subarray(srcByte, srcByte + winW * 4), dstByte);
      }
    }

    const afterImageData = new ImageData(afterData, width, height);
    return {
      beforeImageData,
      afterImageData,
      actualTimestamp: sample.timestamp
    };
  } finally {
    if (sample) sample.close();
  }
}

interface ChosenVideoCodec {
  muxerCodec: 'avc' | 'vp9' | 'av1';
  config: VideoEncoderConfig;
  label: string;
}

async function selectSupportedVideoEncoderConfig(
  width: number,
  height: number,
  fps: number,
  inputBitrate: number,
  colorSpace: VideoColorSpaceInit
): Promise<ChosenVideoCodec> {
  // Even dimensions required by H.264 / YUV420 encoders
  const encW = width % 2 === 0 ? width : width - 1;
  const encH = height % 2 === 0 ? height : height - 1;

  const minTarget =
    Math.max(encW, encH) > 2200 ? 35_000_000 : Math.max(encW, encH) >= 1000 ? 18_000_000 : 12_000_000;
  const bitrate = Math.round(Math.max(minTarget, inputBitrate > 0 ? inputBitrate * 1.15 : minTarget));

  const cs: VideoColorSpaceInit = {
    primaries: colorSpace.primaries ?? 'bt709',
    transfer: colorSpace.transfer ?? 'bt709',
    matrix: colorSpace.matrix ?? 'bt709',
    fullRange: colorSpace.fullRange ?? false
  };

  // High Profile H.264 priority list followed by Main/Baseline and VP9/AV1 fallback
  const candidates: Array<{ muxerCodec: 'avc' | 'vp9' | 'av1'; codec: string; label: string; avcFormat?: 'avc' }> = [
    { muxerCodec: 'avc', codec: 'avc1.640033', label: 'H.264 High L5.1', avcFormat: 'avc' },
    { muxerCodec: 'avc', codec: 'avc1.640032', label: 'H.264 High L5.0', avcFormat: 'avc' },
    { muxerCodec: 'avc', codec: 'avc1.64002a', label: 'H.264 High L4.2', avcFormat: 'avc' },
    { muxerCodec: 'avc', codec: 'avc1.4d4032', label: 'H.264 Main L5.0', avcFormat: 'avc' },
    { muxerCodec: 'avc', codec: 'avc1.4d402a', label: 'H.264 Main L4.2', avcFormat: 'avc' },
    { muxerCodec: 'avc', codec: 'avc1.42E028', label: 'H.264 Baseline L4.0', avcFormat: 'avc' },
    { muxerCodec: 'avc', codec: 'avc1.42E01E', label: 'H.264 Baseline L3.0', avcFormat: 'avc' },
    { muxerCodec: 'vp9', codec: 'vp09.00.41.08', label: 'VP9 L4.1' },
    { muxerCodec: 'vp9', codec: 'vp09.00.31.08', label: 'VP9 L3.1' },
    { muxerCodec: 'av1', codec: 'av01.0.08M.08', label: 'AV1 Main' }
  ];

  for (const cand of candidates) {
    const config: VideoEncoderConfig = {
      codec: cand.codec,
      width: encW,
      height: encH,
      bitrate,
      framerate: Math.max(1, Math.min(120, Math.round(fps))),
      bitrateMode: 'variable',
      latencyMode: 'quality'
    };
    if (cand.avcFormat) {
      config.avc = { format: cand.avcFormat };
    }
    try {
      const support = await VideoEncoder.isConfigSupported({ ...config });
      if (support.supported && support.config) {
        return {
          muxerCodec: cand.muxerCodec,
          config: support.config,
          label: cand.label
        };
      }
    } catch {
      // try next candidate
    }
  }

  // Last-resort minimal config without colorSpace/latency hints
  for (const cand of candidates) {
    const minimal: VideoEncoderConfig = {
      codec: cand.codec,
      width: encW,
      height: encH,
      bitrate: Math.min(bitrate, 12_000_000),
      framerate: 30
    };
    if (cand.avcFormat) minimal.avc = { format: cand.avcFormat };
    try {
      const support = await VideoEncoder.isConfigSupported(minimal);
      if (support.supported && support.config) {
        return {
          muxerCodec: cand.muxerCodec,
          config: support.config,
          label: cand.label
        };
      }
    } catch {
      // ignore
    }
  }

  void cs;
  throw new Error('No supported MP4 VideoEncoder configuration was found in this browser.');
}

/**
 * Full-resolution, frame-by-frame WebCodecs processing + MP4 muxing with audio passthrough
 * and 3-frame temporal stabilization inside the calibrated sparkle mask.
 */
export async function processAndExportVideo(
  session: VideoSession,
  calibration: CalibratedVideoWatermark,
  options: {
    onProgress?: (info: VideoProgressInfo) => void;
    abortSignal?: AbortSignal;
  } = {}
): Promise<VideoExportResult> {
  const { specs, videoSink, audioTrack } = session;
  const { width, height, fps, inputBitrate, colorSpace, estimatedTotalFrames } = specs;

  const chosen = await selectSupportedVideoEncoderConfig(width, height, fps, inputBitrate, colorSpace);
  const encW = chosen.config.width;
  const encH = chosen.config.height;

  // Determine whether audio can be copied directly into MP4
  let audioConfigForMuxer: { codec: 'aac' | 'opus'; numberOfChannels: number; sampleRate: number } | undefined;
  let audioDecoderConfig: AudioDecoderConfig | null = null;
  if (audioTrack && (specs.audioCodec === 'aac' || specs.audioCodec === 'opus')) {
    audioDecoderConfig = await audioTrack.getDecoderConfig();
    if (specs.audioChannels > 0 && specs.audioSampleRate > 0) {
      audioConfigForMuxer = {
        codec: specs.audioCodec,
        numberOfChannels: specs.audioChannels,
        sampleRate: specs.audioSampleRate
      };
    }
  }

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: {
      codec: chosen.muxerCodec,
      width: encW,
      height: encH,
      frameRate: Math.max(1, Math.round(fps))
    },
    audio: audioConfigForMuxer,
    fastStart: 'in-memory',
    firstTimestampBehavior: 'offset'
  });

  let encoderError: Error | null = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      muxer.addVideoChunk(chunk, meta);
    },
    error: (err) => {
      encoderError = err instanceof Error ? err : new Error(String(err));
    }
  });
  encoder.configure(chosen.config);

  const workCanvas = document.createElement('canvas');
  workCanvas.width = encW;
  workCanvas.height = encH;
  const workCtx = workCanvas.getContext('2d', { willReadFrequently: true });
  if (!workCtx) {
    encoder.close();
    throw new Error('Canvas 2D context unavailable.');
  }

  const startMs = performance.now();
  const totalFrames = Math.max(1, estimatedTotalFrames);
  const keyInterval = Math.max(15, Math.round(fps * 2));
  const shouldClean = calibration.region.detected && calibration.maskPixels > 0;
  const { winX, winY, winW, winH } = calibration.region;

  // Keep patch window exact size winW x winH inside even-rounded encoder dimensions
  const safeWinW = Math.min(winW, encW);
  const safeWinH = Math.min(winH, encH);
  const safeWinX = Math.max(0, Math.min(encW - safeWinW, winX));
  const safeWinY = Math.max(0, Math.min(encH - safeWinH, winY));

  interface BufferedFrame {
    sample: VideoSample;
    restoredPatch: Uint8ClampedArray | null;
    timestampUs: number;
    durationUs: number;
  }

  let prevRestoredPatch: Uint8ClampedArray | null = null;
  let currFrame: BufferedFrame | null = null;
  let frameIndex = 0;
  const normalizeVideoTs = createTimestampNormalizerUs({
    fallbackDurationUs: Math.max(1, Math.round((1 / Math.max(1, fps)) * 1_000_000)),
    strictlyIncreasing: true
  });

  const extractAndRestorePatch = (s: VideoSample): Uint8ClampedArray | null => {
    if (!shouldClean || safeWinW <= 0 || safeWinH <= 0) return null;
    workCtx.clearRect(0, 0, encW, encH);
    s.draw(workCtx, 0, 0, encW, encH);
    const patch = workCtx.getImageData(safeWinX, safeWinY, safeWinW, safeWinH).data;
    return applyFrameReverseAlpha(
      patch,
      winW,
      winH,
      calibration.alphaMap,
      calibration.logoColor
    );
  };

  const encodeBufferedFrame = async (
    targetFrame: BufferedFrame,
    nextPatch: Uint8ClampedArray | null
  ): Promise<void> => {
    if (encoderError) throw encoderError;
    if (options.abortSignal?.aborted) {
      throw new DOMException('Video export cancelled', 'AbortError');
    }

    // Backpressure wait so encoder queue never grows unbounded
    while (encoder.encodeQueueSize > 8) {
      if (encoderError) throw encoderError;
      if (options.abortSignal?.aborted) {
        throw new DOMException('Video export cancelled', 'AbortError');
      }
      await new Promise((r) => setTimeout(r, 8));
    }

    workCtx.clearRect(0, 0, encW, encH);
    targetFrame.sample.draw(workCtx, 0, 0, encW, encH);

    if (shouldClean && targetFrame.restoredPatch && safeWinW > 0 && safeWinH > 0) {
      const stabilized = temporalStabilizeMaskPatch(
        prevRestoredPatch,
        targetFrame.restoredPatch,
        nextPatch,
        winW,
        winH,
        calibration.binaryMask,
        calibration.alphaMap
      );
      const patchImg = new ImageData(new Uint8ClampedArray(stabilized), safeWinW, safeWinH);
      workCtx.putImageData(patchImg, safeWinX, safeWinY);
      prevRestoredPatch = targetFrame.restoredPatch;
    }

    const vf = new VideoFrame(workCanvas, {
      timestamp: targetFrame.timestampUs,
      duration: Math.max(1, targetFrame.durationUs)
    });

    try {
      encoder.encode(vf, { keyFrame: frameIndex % keyInterval === 0 });
    } finally {
      vf.close();
      targetFrame.sample.close();
    }

    frameIndex++;
    const elapsedSec = Math.max(0.05, (performance.now() - startMs) / 1000);
    const processingFps = frameIndex / elapsedSec;
    const remainingFrames = Math.max(0, totalFrames - frameIndex);
    const etaSeconds = processingFps > 0 ? remainingFrames / processingFps : 0;

    options.onProgress?.({
      frame: frameIndex,
      totalFrames: Math.max(totalFrames, frameIndex),
      processingFps,
      etaSeconds,
      phase: 'decoding'
    });
  };

  try {
    for await (const sample of videoSink.samples()) {
      if (options.abortSignal?.aborted) {
        sample.close();
        throw new DOMException('Video export cancelled', 'AbortError');
      }
      if (encoderError) {
        sample.close();
        throw encoderError;
      }

      const { timestampUs, durationUs } = normalizeVideoTs(sample.timestamp, sample.duration);
      const restoredPatch = extractAndRestorePatch(sample);
      const incoming: BufferedFrame = {
        sample,
        restoredPatch,
        timestampUs,
        durationUs
      };

      if (currFrame) {
        await encodeBufferedFrame(currFrame, incoming.restoredPatch);
      }
      currFrame = incoming;
    }

    if (currFrame) {
      await encodeBufferedFrame(currFrame, null);
      currFrame = null;
    }

    options.onProgress?.({
      frame: frameIndex,
      totalFrames: frameIndex,
      processingFps: frameIndex / Math.max(0.05, (performance.now() - startMs) / 1000),
      etaSeconds: 0,
      phase: 'finalizing'
    });

    await encoder.flush();
    if (encoderError) throw encoderError;

    // Copy original audio track verbatim without re-encoding, shifting negative priming timestamps cleanly >= 0
    if (audioTrack && audioConfigForMuxer) {
      const audioSink = new EncodedPacketSink(audioTrack);
      const fallbackAudioDurUs = Math.max(
        1,
        Math.round((1024 / Math.max(8000, audioConfigForMuxer.sampleRate)) * 1_000_000)
      );
      const normalizeAudioTs = createTimestampNormalizerUs({
        fallbackDurationUs: fallbackAudioDurUs,
        strictlyIncreasing: false
      });
      let firstAudio = true;
      for await (const pkt of audioSink.packets()) {
        if (options.abortSignal?.aborted) {
          throw new DOMException('Video export cancelled', 'AbortError');
        }
        if (!pkt.data || pkt.data.byteLength === 0) continue;
        const { timestampUs, durationUs } = normalizeAudioTs(pkt.timestamp, pkt.duration);
        const meta: EncodedAudioChunkMetadata | undefined =
          firstAudio && audioDecoderConfig ? { decoderConfig: audioDecoderConfig } : undefined;
        firstAudio = false;
        muxer.addAudioChunkRaw(
          pkt.data,
          pkt.type === 'delta' ? 'delta' : 'key',
          timestampUs,
          durationUs,
          meta
        );
      }
    }

    muxer.finalize();
    const buffer = target.buffer;
    const blob = new Blob([buffer], { type: 'video/mp4' });
    const url = URL.createObjectURL(blob);

    return {
      blob,
      url,
      filename: getCleanVideoFilename(specs.filename),
      frameCount: frameIndex,
      elapsedMs: Math.round(performance.now() - startMs),
      codecLabel: chosen.label,
      targetBitrate: chosen.config.bitrate ?? 0
    };
  } catch (err) {
    if (currFrame) {
      try {
        currFrame.sample.close();
      } catch {
        // ignore
      }
    }
    throw err;
  } finally {
    try {
      if (encoder.state !== 'closed') encoder.close();
    } catch {
      // ignore
    }
  }
}

/**
 * Generates a realistic local synthetic MP4 video (9:16 or 16:9) with animated textured gradients
 * and a static bottom-right 4-point Gemini sparkle watermark for instant testing without external assets.
 */
export async function createSampleVideoFile(preset: '9:16' | '16:9' = '9:16'): Promise<File> {
  if (typeof VideoEncoder === 'undefined') {
    throw new Error('WebCodecs VideoEncoder is required to generate the sample MP4.');
  }

  const W = preset === '9:16' ? 720 : 1280;
  const H = preset === '9:16' ? 1280 : 720;
  const fps = 30;
  const totalFrames = 45; // 1.5s crisp animated clip

  const chosen = await selectSupportedVideoEncoderConfig(W, H, fps, 12_000_000, {
    primaries: 'bt709',
    transfer: 'bt709',
    matrix: 'bt709',
    fullRange: false
  });

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: {
      codec: chosen.muxerCodec,
      width: W,
      height: H,
      frameRate: fps
    },
    fastStart: 'in-memory'
  });

  const encoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (err) => {
      console.error('Sample video encoder error:', err);
    }
  });
  encoder.configure(chosen.config);

  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable.');

  // Sparkle position: 48x48 box at 32px corner margin
  const boxSize = 48;
  const margin = 32;
  const cx = W - margin - boxSize * 0.5;
  const cy = H - margin - boxSize * 0.5;
  const starR = boxSize * 0.44;

  for (let f = 0; f < totalFrames; f++) {
    const t = f / totalFrames;
    const phase = t * Math.PI * 2;

    const grad = ctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, `hsl(${215 + Math.sin(phase) * 14}, 38%, 22%)`);
    grad.addColorStop(0.55, `hsl(${200 + Math.cos(phase) * 12}, 32%, 28%)`);
    grad.addColorStop(1, `hsl(${228 + Math.sin(phase + 1) * 10}, 28%, 19%)`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    // Subtle moving diagonal studio light bands so temporal calibration & stabilization are visibly tested
    ctx.save();
    ctx.globalAlpha = 0.16;
    ctx.fillStyle = '#93c5fd';
    for (let k = -2; k < 5; k++) {
      const shiftX = ((t * 240 + k * 220) % (W + 300)) - 150;
      ctx.beginPath();
      ctx.ellipse(shiftX, H * 0.52 + Math.sin(phase + k) * 90, 120, H * 0.45, 0.32, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Subtle texture grid lines near corner so preservation is verifiable
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    const offset = Math.round(t * 48);
    for (let x = offset % 32; x < W; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }
    ctx.restore();

    // Static semi-transparent 4-point Gemini sparkle in bottom-right corner
    ctx.save();
    ctx.translate(cx, cy);
    ctx.beginPath();
    ctx.moveTo(0, -starR);
    ctx.quadraticCurveTo(2, -2, starR, 0);
    ctx.quadraticCurveTo(2, 2, 0, starR);
    ctx.quadraticCurveTo(-2, 2, -starR, 0);
    ctx.quadraticCurveTo(-2, -2, 0, -starR);
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.78)';
    ctx.shadowColor = 'rgba(255, 255, 255, 0.45)';
    ctx.shadowBlur = 4;
    ctx.fill();
    ctx.restore();

    const vf = new VideoFrame(canvas, {
      timestamp: Math.round((f / fps) * 1_000_000),
      duration: Math.round((1 / fps) * 1_000_000)
    });
    encoder.encode(vf, { keyFrame: f % 15 === 0 });
    vf.close();
  }

  await encoder.flush();
  encoder.close();
  muxer.finalize();

  const fileName = preset === '9:16' ? 'sample-gemini-9x16.mp4' : 'sample-gemini-16x9.mp4';
  return new File([target.buffer], fileName, { type: 'video/mp4' });
}
