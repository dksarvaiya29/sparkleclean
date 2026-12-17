import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSparkleAlphaAndMask,
  computeRegion,
  DEFAULT_WM,
  detectWatermarkRegion,
  dilateMask,
  formatAspectRatio,
  generateSparkleTemplate,
  removeImageWatermark
} from './engine/sparkleTemplate.ts';
import {
  applyFrameReverseAlpha,
  calibrateSparkleFromKeyframes,
  createTimestampNormalizerUs,
  getCleanVideoFilename,
  temporalStabilizeMaskPatch
} from './engine/videoProcessor.ts';
import { ArrayBufferTarget, Muxer } from 'mp4-muxer';
import { buildZipBytes } from './engine/zip.ts';

function createSyntheticImageWithSparkle(
  W: number,
  H: number,
  opts: {
    boxSize?: number;
    margin?: number;
    opacity?: number;
    includeWatermark?: boolean;
    phaseShift?: number;
  } = {}
): { data: Uint8ClampedArray; truth: Uint8ClampedArray; cx: number; cy: number; boxSize: number } {
  const boxSize = opts.boxSize ?? 48;
  const margin = opts.margin ?? 32;
  const opacity = opts.opacity ?? 0.78;
  const includeWatermark = opts.includeWatermark ?? true;
  const phase = opts.phaseShift ?? 0;

  const data = new Uint8ClampedArray(W * H * 4);
  const truth = new Uint8ClampedArray(W * H * 4);
  const cx = W - margin - boxSize * 0.5;
  const cy = H - margin - boxSize * 0.5;

  const tpl = generateSparkleTemplate(boxSize, 0.56);
  const x0 = Math.round(cx - boxSize * 0.5);
  const y0 = Math.round(cy - boxSize * 0.5);

  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const p4 = (row + x) * 4;
      // Rich multi-frequency woven background texture + smooth color gradient
      const pat = Math.round(Math.sin((x + phase) * 0.35) * 16 + Math.cos((y - phase) * 0.35) * 16);
      const r = Math.max(12, Math.min(220, 68 + pat + Math.round((x / W) * 32)));
      const g = Math.max(12, Math.min(220, 86 + pat + Math.round((y / H) * 28)));
      const b = Math.max(12, Math.min(220, 118 + pat));

      truth[p4] = r;
      truth[p4 + 1] = g;
      truth[p4 + 2] = b;
      truth[p4 + 3] = 248;

      let a = 0;
      if (includeWatermark) {
        const tx = x - x0;
        const ty = y - y0;
        if (tx >= 0 && tx < boxSize && ty >= 0 && ty < boxSize) {
          a = tpl[ty * boxSize + tx] * opacity;
        }
      }

      data[p4] = Math.round(r * (1 - a) + 255 * a);
      data[p4 + 1] = Math.round(g * (1 - a) + 255 * a);
      data[p4 + 2] = Math.round(b * (1 - a) + 255 * a);
      data[p4 + 3] = 248;
    }
  }

  return { data, truth, cx, cy, boxSize };
}

test('formatAspectRatio detects all standard and custom ratios', () => {
  assert.equal(formatAspectRatio(1080, 1920), '9:16');
  assert.equal(formatAspectRatio(1920, 1080), '16:9');
  assert.equal(formatAspectRatio(1024, 1024), '1:1');
  assert.equal(formatAspectRatio(1080, 1350), '4:5');
  assert.equal(formatAspectRatio(1200, 1600), '3:4');
  assert.equal(formatAspectRatio(1600, 1200), '4:3');
  assert.equal(formatAspectRatio(2560, 1080), '21:9');
});

test('detectWatermarkRegion locates sparkles across 9:16, 16:9, 1:1, 4:5, and 4K resolutions', () => {
  const cases = [
    { W: 1080, H: 1920, boxSize: 48, margin: 32, label: '9:16 1080p 48@32' },
    { W: 1920, H: 1080, boxSize: 44, margin: 64, label: '16:9 1080p 44@64' },
    { W: 1024, H: 1024, boxSize: 96, margin: 82, label: '1:1 1K 96@82' },
    { W: 1080, H: 1350, boxSize: 42, margin: 32, label: '4:5 42@32' },
    { W: 3840, H: 2160, boxSize: 96, margin: 96, label: '4K 16:9 96@96' }
  ];

  for (const c of cases) {
    const { data, cx, cy, boxSize } = createSyntheticImageWithSparkle(c.W, c.H, {
      boxSize: c.boxSize,
      margin: c.margin
    });
    const det = detectWatermarkRegion(data, c.W, c.H);
    assert.equal(det.detected, true, `Expected watermark detected for ${c.label}`);
    assert.ok(
      Math.hypot(det.centerX - cx, det.centerY - cy) <= 10,
      `${c.label}: expected center near (${cx}, ${cy}), got (${det.centerX.toFixed(1)}, ${det.centerY.toFixed(1)})`
    );
    assert.ok(
      Math.abs(det.starSize - boxSize) <= boxSize * 0.3,
      `${c.label}: expected size near ${boxSize}, got ${det.starSize}`
    );
  }
});

test('clean image without watermark returns detected=false and pixel-identical output', () => {
  const { data } = createSyntheticImageWithSparkle(1080, 1920, { includeWatermark: false });
  const res = removeImageWatermark(data, 1080, 1920, { autoDetect: true });

  assert.equal(res.region.detected, false, 'Clean image must not trigger false positive detection');
  assert.equal(res.methodUsed, 'No watermark');
  assert.equal(res.maskPixels, 0);
  assert.deepEqual(Array.from(res.outputData), Array.from(data), 'Untouched image must be byte-identical');
});

test('Reverse Alpha + Micro-Inpaint removes sparkle while preserving underlying texture & alpha', () => {
  const { data, truth } = createSyntheticImageWithSparkle(1080, 1920, {
    boxSize: 48,
    margin: 32,
    opacity: 0.78
  });

  const t0 = performance.now();
  const res = removeImageWatermark(data, 1080, 1920, {
    quality: 'reverse-alpha',
    maskGrow: 3
  });
  const elapsed = performance.now() - t0;

  assert.equal(res.region.detected, true);
  assert.ok(res.maskPixels > 200, `Expected mask pixels > 200, got ${res.maskPixels}`);
  assert.ok(elapsed < 1000, `1080x1920 reverse alpha removal took ${elapsed.toFixed(1)}ms`);

  // Verify center bright white watermark was removed and matches underlying ground truth closely
  const cx = Math.round(res.region.centerX);
  const cy = Math.round(res.region.centerY);
  const centerIdx = (cy * 1080 + cx) * 4;
  assert.ok(
    Math.abs(res.outputData[centerIdx] - truth[centerIdx]) < 24,
    `Center red channel should restore close to truth (${res.outputData[centerIdx]} vs ${truth[centerIdx]})`
  );
  assert.equal(res.outputData[centerIdx + 3], 248, 'Original alpha must be preserved');

  // Verify pixels outside the region window are 100% untouched
  assert.equal(res.outputData[0], data[0]);
  assert.equal(res.outputData[400], data[400]);

  // Verify texture standard deviation inside restored mask preserves texture energy
  const { winX, winY, winW, winH } = res.region;
  let sumOut = 0, sumTruth = 0, cnt = 0;
  for (let py = 0; py < winH; py++) {
    for (let px = 0; px < winW; px++) {
      if (!res.mask[py * winW + px]) continue;
      const fullIdx = ((winY + py) * 1080 + (winX + px)) * 4;
      sumOut += res.outputData[fullIdx];
      sumTruth += truth[fullIdx];
      cnt++;
    }
  }
  const mOut = sumOut / cnt;
  const mTruth = sumTruth / cnt;
  let vOut = 0, vTruth = 0;
  for (let py = 0; py < winH; py++) {
    for (let px = 0; px < winW; px++) {
      if (!res.mask[py * winW + px]) continue;
      const fullIdx = ((winY + py) * 1080 + (winX + px)) * 4;
      vOut += (res.outputData[fullIdx] - mOut) ** 2;
      vTruth += (truth[fullIdx] - mTruth) ** 2;
    }
  }
  const stdOut = Math.sqrt(vOut / cnt);
  const stdTruth = Math.sqrt(vTruth / cnt);
  assert.ok(
    stdOut >= stdTruth * 0.65,
    `Expected restored area to preserve texture variance (${stdOut.toFixed(2)} vs ${stdTruth.toFixed(2)})`
  );
});

test('Manual brush override & Texture patch mode remove arbitrary marks deterministically', () => {
  const W = 720, H = 720;
  const { data } = createSyntheticImageWithSparkle(W, H, { includeWatermark: false });
  // Paint an arbitrary bright mark at (220, 220) + matching manualBrushMask
  const brushMask = new Uint8Array(W * H);
  for (let y = 210; y <= 230; y++) {
    for (let x = 210; x <= 230; x++) {
      if (Math.hypot(x - 220, y - 220) <= 10) {
        brushMask[y * W + x] = 1;
        const p4 = (y * W + x) * 4;
        data[p4] = 250;
        data[p4 + 1] = 250;
        data[p4 + 2] = 250;
      }
    }
  }

  const r1 = removeImageWatermark(data, W, H, { manualBrushMask: brushMask, maskGrow: 2 });
  const r2 = removeImageWatermark(data, W, H, { manualBrushMask: brushMask, maskGrow: 2 });
  assert.deepEqual(Array.from(r1.outputData), Array.from(r2.outputData), 'Brush removal must be deterministic');

  const c4 = (220 * W + 220) * 4;
  assert.ok(r1.outputData[c4] < 160, `Arbitrary mark at (220,220) should be removed, got R=${r1.outputData[c4]}`);
});

test('DEFAULT_WM, buildSparkleAlphaAndMask, and dilateMask behave consistently', () => {
  assert.deepEqual({ ...DEFAULT_WM }, { cx: 0.834, cy: 0.831, size: 0.085 });
  const reg = computeRegion(1024, 1024);
  const { data } = createSyntheticImageWithSparkle(1024, 1024, { boxSize: 88, margin: 82 });
  const patch = new Uint8ClampedArray(reg.winW * reg.winH * 4);
  for (let py = 0; py < reg.winH; py++) {
    const src = ((reg.winY + py) * 1024 + reg.winX) * 4;
    patch.set(data.subarray(src, src + reg.winW * 4), py * reg.winW * 4);
  }
  const res0 = buildSparkleAlphaAndMask(patch, reg.winW, reg.winH, reg, 0);
  const res3 = buildSparkleAlphaAndMask(patch, reg.winW, reg.winH, reg, 3);
  const c0 = res0.binaryMask.reduce((s, v) => s + v, 0);
  const c3 = res3.binaryMask.reduce((s, v) => s + v, 0);
  assert.ok(c0 > 300);
  assert.ok(c3 > c0);

  const tiny = new Uint8Array(25);
  tiny[12] = 1;
  const dilated = dilateMask(tiny, 5, 5, 1);
  assert.equal(dilated.reduce((s, v) => s + v, 0), 5);
});

test('Multi-frame video calibration & 3-frame temporal stabilization restore sparkle across moving frames', () => {
  const W = 540, H = 960; // 9:16 vertical video frame
  const keyframes: Uint8ClampedArray[] = [];
  for (let f = 0; f < 12; f++) {
    const frame = createSyntheticImageWithSparkle(W, H, {
      boxSize: 48,
      margin: 32,
      opacity: 0.78,
      phaseShift: f * 7
    });
    keyframes.push(frame.data);
  }

  const { calibration } = calibrateSparkleFromKeyframes(keyframes, W, H);
  assert.equal(calibration.region.detected, true, 'Static corner sparkle must calibrate across moving frames');
  assert.ok(
    Math.hypot(calibration.region.centerX - (W - 32 - 24), calibration.region.centerY - (H - 32 - 24)) <= 10,
    'Calibrated center must match 48x48 @ 32px corner margin'
  );

  // Restore 3 consecutive patches & run temporal stabilization
  const { winX, winY, winW, winH } = calibration.region;
  const extractPatch = (full: Uint8ClampedArray) => {
    const p = new Uint8ClampedArray(winW * winH * 4);
    for (let py = 0; py < winH; py++) {
      const s = ((winY + py) * W + winX) * 4;
      p.set(full.subarray(s, s + winW * 4), py * winW * 4);
    }
    return p;
  };

  const pPrev = applyFrameReverseAlpha(extractPatch(keyframes[0]), winW, winH, calibration.alphaMap, calibration.logoColor);
  const pCurr = applyFrameReverseAlpha(extractPatch(keyframes[1]), winW, winH, calibration.alphaMap, calibration.logoColor);
  const pNext = applyFrameReverseAlpha(extractPatch(keyframes[2]), winW, winH, calibration.alphaMap, calibration.logoColor);

  // Inject +10 codec shimmer at a single masked pixel in curr and confirm temporal stabilization damps it
  const maskedIdx = calibration.binaryMask.findIndex((v) => v === 1);
  assert.ok(maskedIdx >= 0);
  const noisyCurr = new Uint8ClampedArray(pCurr);
  noisyCurr[maskedIdx * 4] = Math.min(255, pCurr[maskedIdx * 4] + 10);

  const stab = temporalStabilizeMaskPatch(pPrev, noisyCurr, pNext, winW, winH, calibration.binaryMask, calibration.alphaMap);
  assert.ok(stab[maskedIdx * 4] <= noisyCurr[maskedIdx * 4], 'Temporal stabilization should damp isolated shimmer');
  assert.equal(getCleanVideoFilename('clip.9x16.mov'), 'clip.9x16_clean.mp4');
});

test('buildZipBytes generates valid ZIP archive headers', () => {
  const bytes = buildZipBytes([
    { name: 'one_clean.png', data: new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]) },
    { name: 'two_clean.png', data: new Uint8Array([1, 2, 3, 4]) }
  ]);
  assert.equal(bytes[0], 0x50);
  assert.equal(bytes[1], 0x4b);
  assert.equal(bytes[2], 0x03);
  assert.equal(bytes[3], 0x04);
  const eocdOff = bytes.length - 22;
  assert.equal(bytes[eocdOff], 0x50);
  assert.equal(bytes[eocdOff + 1], 0x4b);
  assert.equal(bytes[eocdOff + 2], 0x05);
  assert.equal(bytes[eocdOff + 3], 0x06);
});

test('createTimestampNormalizerUs shifts negative AAC priming timestamps and clamps non-monotonic/invalid values', () => {
  const normAudio = createTimestampNormalizerUs({ fallbackDurationUs: 21333, strictlyIncreasing: false });
  // Simulate AAC priming pre-roll packet at -0.021333s followed by 0s, 0.021333s, jittered 0.02s, and NaN duration
  const p0 = normAudio(-0.021333, 0.021333);
  const p1 = normAudio(0, 0.021333);
  const p2 = normAudio(0.021333, 0);
  const p3 = normAudio(0.015, -0.01);

  assert.equal(p0.timestampUs, 0);
  assert.equal(p0.durationUs, 21333);
  assert.equal(p1.timestampUs, 21333);
  assert.equal(p2.timestampUs, 42666);
  assert.equal(p2.durationUs, 21333);
  assert.ok(p3.timestampUs >= p2.timestampUs, 'Must remain monotonically non-decreasing');
  assert.ok(p3.durationUs >= 1, 'Duration must stay positive');

  const normVideo = createTimestampNormalizerUs({ fallbackDurationUs: 41667, strictlyIncreasing: true });
  const v0 = normVideo(-0.041667, 0.041667);
  const v1 = normVideo(-0.041667, 0.041667);
  assert.equal(v0.timestampUs, 0);
  assert.ok(v1.timestampUs > v0.timestampUs, 'Video timestamps must strictly increase');

  // Verify actual mp4-muxer accepts normalized negative-priming AAC packets without throwing
  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: { codec: 'avc', width: 64, height: 64, frameRate: 24 },
    audio: { codec: 'aac', numberOfChannels: 2, sampleRate: 48000 },
    fastStart: 'in-memory',
    firstTimestampBehavior: 'offset'
  });
  const normA = createTimestampNormalizerUs({ fallbackDurationUs: 21333, strictlyIncreasing: false });
  const a0 = normA(-0.021333, 0.021333);
  const a1 = normA(0, 0.021333);
  muxer.addAudioChunkRaw(new Uint8Array([0x21, 0x10, 0x04]), 'key', a0.timestampUs, a0.durationUs, {
    decoderConfig: { codec: 'mp4a.40.2', numberOfChannels: 2, sampleRate: 48000 }
  });
  muxer.addAudioChunkRaw(new Uint8Array([0x21, 0x10, 0x04]), 'key', a1.timestampUs, a1.durationUs);
  muxer.addVideoChunkRaw(new Uint8Array([0, 0, 0, 2, 0x65, 0x88]), 'key', v0.timestampUs, v0.durationUs, {
    decoderConfig: {
      codec: 'avc1.640033',
      codedWidth: 64,
      codedHeight: 64,
      colorSpace: { primaries: 'bt709', transfer: 'bt709', matrix: 'bt709', fullRange: false }
    }
  });
  muxer.finalize();
  assert.ok(target.buffer.byteLength > 0);
});

test('100% root removal eliminates faint ghost and rim halo on dark slate next to bright foreground objects', () => {
  const W = 540, H = 960;
  const boxSize = 80;
  const margin = 48;
  const cx = W - margin - boxSize * 0.5;
  const cy = H - margin - boxSize * 0.5;
  const tpl = generateSparkleTemplate(boxSize, 0.44);
  const x0 = Math.round(cx - boxSize * 0.5);
  const y0 = Math.round(cy - boxSize * 0.5);

  const renderFrame = (almondOffsetX: number): Uint8ClampedArray => {
    const buf = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const p4 = (y * W + x) * 4;
        const grain = ((x * 37 + y * 91) % 5) - 2;
        let bgR = 18 + grain;
        let bgG = 20 + grain;
        let bgB = 19 + grain;

        // Adjacent bright brown/orange almond touching top-left corner of the sparkle box
        const adx = (x - (cx - boxSize * 0.58 + almondOffsetX)) / 36;
        const ady = (y - (cy - boxSize * 0.52)) / 24;
        if (adx * adx + ady * ady <= 1.0) {
          bgR = 142;
          bgG = 78;
          bgB = 38;
        }

        let a = 0;
        const tx = x - x0;
        const ty = y - y0;
        if (tx >= 0 && tx < boxSize && ty >= 0 && ty < boxSize) {
          a = tpl[ty * boxSize + tx] * 0.72;
        }

        // Limited-range off-white video sparkle (232, 234, 238) rather than pure 255
        buf[p4] = Math.round(bgR * (1 - a) + 232 * a);
        buf[p4 + 1] = Math.round(bgG * (1 - a) + 234 * a);
        buf[p4 + 2] = Math.round(bgB * (1 - a) + 238 * a);
        buf[p4 + 3] = 255;
      }
    }
    return buf;
  };

  // Image case: static bright almond right next to sparkle corner
  const imgData = renderFrame(0);
  const imgRes = removeImageWatermark(imgData, W, H, { quality: 'reverse-alpha', maskGrow: 3 });
  assert.equal(imgRes.region.detected, true);

  // Measure interior sparkle slate pixels (away from almond) — must NOT leave a grey ghost star!
  let coreLumSum = 0, coreCnt = 0;
  for (let y = Math.round(cy - 10); y <= Math.round(cy + 10); y++) {
    for (let x = Math.round(cx - 4); x <= Math.round(cx + 12); x++) {
      const p4 = (y * W + x) * 4;
      coreLumSum += 0.299 * imgRes.outputData[p4] + 0.587 * imgRes.outputData[p4 + 1] + 0.114 * imgRes.outputData[p4 + 2];
      coreCnt++;
    }
  }
  const coreLum = coreLumSum / coreCnt;
  assert.ok(
    Math.abs(coreLum - 19) <= 3.5,
    `Image dark slate core should have zero faint star ghost (~19), got ${coreLum.toFixed(2)}`
  );

  // Video case: 12 frames where almond slides partway into corner in 4 frames
  const frames: Uint8ClampedArray[] = [];
  for (let f = 0; f < 12; f++) {
    frames.push(renderFrame(f >= 8 ? 22 : 0));
  }
  const { calibration } = calibrateSparkleFromKeyframes(frames, W, H);
  assert.equal(calibration.region.detected, true);

  const { winX, winY, winW, winH } = calibration.region;
  const f0Patch = new Uint8ClampedArray(winW * winH * 4);
  for (let py = 0; py < winH; py++) {
    const s = ((winY + py) * W + winX) * 4;
    f0Patch.set(frames[0].subarray(s, s + winW * 4), py * winW * 4);
  }
  const restored = applyFrameReverseAlpha(
    f0Patch,
    winW,
    winH,
    calibration.alphaMap,
    calibration.logoColor,
    calibration.binaryMask
  );

  const lcx = Math.round(calibration.region.centerX - winX);
  const lcy = Math.round(calibration.region.centerY - winY);
  let vCoreSum = 0, vCoreCnt = 0;
  let vArmSum = 0, vArmCnt = 0;
  for (let py = lcy - 8; py <= lcy + 8; py++) {
    for (let px = lcx - 4; px <= lcx + 10; px++) {
      const p4 = (py * winW + px) * 4;
      vCoreSum += 0.299 * restored[p4] + 0.587 * restored[p4 + 1] + 0.114 * restored[p4 + 2];
      vCoreCnt++;
    }
  }
  // Check bottom & right star contour arm region (where rim halo typically appears)
  for (let py = lcy + 14; py <= lcy + 28; py++) {
    for (let px = lcx - 4; px <= lcx + 4; px++) {
      const p4 = (py * winW + px) * 4;
      vArmSum += 0.299 * restored[p4] + 0.587 * restored[p4 + 1] + 0.114 * restored[p4 + 2];
      vArmCnt++;
    }
  }
  const vCoreLum = vCoreSum / vCoreCnt;
  const vArmLum = vArmSum / vArmCnt;
  assert.ok(
    Math.abs(vCoreLum - 19) <= 3.5,
    `Video core should have zero faint star ghost (~19), got ${vCoreLum.toFixed(2)}`
  );
  assert.ok(
    Math.abs(vArmLum - 19) <= 4.0,
    `Video arm contour should have zero rim halo (~19), got ${vArmLum.toFixed(2)}`
  );
});

test('Wide/beveled sparkle over blurry bokeh objects + H.264 dark ringing leaves zero white border or black tips', () => {
  const W = 540, H = 960;
  const boxSize = 58, margin = 44;
  const cx = W - margin - boxSize * 0.5;
  const cy = H - margin - boxSize * 0.5;

  const fullStarAlpha = (dx: number, dy: number) => {
    const starR = boxSize * 0.48;
    const u = Math.abs(dx) / starR, v = Math.abs(dy) / starR;
    if (u > 1.2 || v > 1.2) return 0;
    const dStar = Math.pow(u, 0.66) + Math.pow(v, 0.66);
    const edgeDist = (dStar - 1.0) * (starR * 0.45);
    const aa = 1.8;
    let base = 0;
    if (edgeDist <= -aa) base = 1;
    else if (edgeDist < aa) {
      const t = (aa - edgeDist) / (2 * aa);
      base = t * t * (3 - 2 * t);
    }
    const rimFactor = dStar >= 0.65 && dStar <= 1.02 ? 0.82 : 0.52;
    return base * rimFactor;
  };

  const renderBokehFrame = (shiftX: number) => {
    const buf = new Uint8ClampedArray(W * H * 4);
    const truth = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const p4 = (y * W + x) * 4;
        // Blurry tan chickpea bokeh sitting above the olive table corner
        const b1 = Math.exp(-(((x - (cx - 18 + shiftX)) ** 2) / 380 + ((y - (cy - 28)) ** 2) / 260));
        const b2 = Math.exp(-(((x - (cx + 26 + shiftX)) ** 2) / 420 + ((y - (cy - 20)) ** 2) / 260));
        const blob = Math.min(1, b1 * 0.85 + b2 * 0.8);
        const grain = ((x * 29 + y * 53) % 5) - 2;
        const bgR = Math.round(92 + blob * 102 + grain);
        const bgG = Math.round(96 + blob * 86 + grain);
        const bgB = Math.round(72 + blob * 50 + grain);
        truth[p4] = bgR;
        truth[p4 + 1] = bgG;
        truth[p4 + 2] = bgB;
        truth[p4 + 3] = 255;

        const a = fullStarAlpha(x - cx, y - cy);
        // Simulate H.264 sharpening dark undershoot (-12) right outside bright contour
        const edgeRing = a === 0 && fullStarAlpha((x - cx) * 0.91, (y - cy) * 0.91) > 0.05 ? -12 : 0;
        buf[p4] = Math.max(0, Math.min(255, Math.round(bgR * (1 - a) + 255 * a + edgeRing)));
        buf[p4 + 1] = Math.max(0, Math.min(255, Math.round(bgG * (1 - a) + 255 * a + edgeRing)));
        buf[p4 + 2] = Math.max(0, Math.min(255, Math.round(bgB * (1 - a) + 255 * a + edgeRing)));
        buf[p4 + 3] = 255;
      }
    }
    return { buf, truth };
  };

  // Image mode check
  const { buf, truth } = renderBokehFrame(0);
  const imgRes = removeImageWatermark(buf, W, H, { quality: 'reverse-alpha', maskGrow: 3 });
  assert.equal(imgRes.region.detected, true);

  let maxPosErr = 0;
  let minNegErr = 0;
  let sqErr = 0;
  let pxCnt = 0;
  for (let y = Math.round(cy - 34); y <= Math.round(cy + 34); y++) {
    for (let x = Math.round(cx - 34); x <= Math.round(cx + 34); x++) {
      const p4 = (y * W + x) * 4;
      const lOut = 0.299 * imgRes.outputData[p4] + 0.587 * imgRes.outputData[p4 + 1] + 0.114 * imgRes.outputData[p4 + 2];
      const lTru = 0.299 * truth[p4] + 0.587 * truth[p4 + 1] + 0.114 * truth[p4 + 2];
      const d = lOut - lTru;
      if (d > maxPosErr) maxPosErr = d;
      if (d < minNegErr) minNegErr = d;
      sqErr += d * d;
      pxCnt++;
    }
  }
  const rmse = Math.sqrt(sqErr / pxCnt);
  assert.ok(maxPosErr < 26, `Expected no unremoved white star border (<26), got +${maxPosErr.toFixed(1)}`);
  assert.ok(minNegErr > -18, `Expected zero pitch-black ringing tips (>-18), got ${minNegErr.toFixed(1)}`);
  assert.ok(rmse < 7.5, `Expected clean restoration RMSE < 7.5, got ${rmse.toFixed(2)}`);

  // Verify the beveled bright rim matches the inner core seamlessly (zero glowing white outline!)
  const lumAt = (x: number, y: number) => {
    const p4 = (Math.round(y) * W + Math.round(x)) * 4;
    return 0.299 * imgRes.outputData[p4] + 0.587 * imgRes.outputData[p4 + 1] + 0.114 * imgRes.outputData[p4 + 2];
  };
  const innerLum = lumAt(cx, cy);
  const rimDiffBottom = Math.abs(lumAt(cx, cy + 12) - lumAt(cx, cy + 20));
  const rimDiffRight = Math.abs(lumAt(cx + 10, cy + 2) - lumAt(cx + 18, cy + 2));
  assert.ok(rimDiffBottom < 12, `Bottom rim must match interior cleanly (<12), got ${rimDiffBottom.toFixed(1)} (core=${innerLum.toFixed(1)})`);
  assert.ok(rimDiffRight < 12, `Right rim must match interior cleanly (<12), got ${rimDiffRight.toFixed(1)}`);

  // Strict accuracy check on uniform grainy olive table (without overlapping top blob biasing ground truth)
  const flatBuf = new Uint8ClampedArray(W * H * 4);
  const flatTruth = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p4 = (y * W + x) * 4;
      const grain = ((x * 29 + y * 53) % 5) - 2;
      const bgR = 92 + grain, bgG = 96 + grain, bgB = 72 + grain;
      flatTruth[p4] = bgR; flatTruth[p4 + 1] = bgG; flatTruth[p4 + 2] = bgB; flatTruth[p4 + 3] = 255;
      const a = fullStarAlpha(x - cx, y - cy);
      const edgeRing = a === 0 && fullStarAlpha((x - cx) * 0.91, (y - cy) * 0.91) > 0.05 ? -12 : 0;
      flatBuf[p4] = Math.max(0, Math.min(255, Math.round(bgR * (1 - a) + 255 * a + edgeRing)));
      flatBuf[p4 + 1] = Math.max(0, Math.min(255, Math.round(bgG * (1 - a) + 255 * a + edgeRing)));
      flatBuf[p4 + 2] = Math.max(0, Math.min(255, Math.round(bgB * (1 - a) + 255 * a + edgeRing)));
      flatBuf[p4 + 3] = 255;
    }
  }
  const flatRes = removeImageWatermark(flatBuf, W, H, { quality: 'reverse-alpha', maskGrow: 3 });
  let fMax = 0, fMin = 0, fSq = 0, fCnt = 0;
  for (let y = Math.round(cy - 34); y <= Math.round(cy + 34); y++) {
    for (let x = Math.round(cx - 34); x <= Math.round(cx + 34); x++) {
      const p4 = (y * W + x) * 4;
      const d =
        (0.299 * flatRes.outputData[p4] + 0.587 * flatRes.outputData[p4 + 1] + 0.114 * flatRes.outputData[p4 + 2]) -
        (0.299 * flatTruth[p4] + 0.587 * flatTruth[p4 + 1] + 0.114 * flatTruth[p4 + 2]);
      if (d > fMax) fMax = d;
      if (d < fMin) fMin = d;
      fSq += d * d;
      fCnt++;
    }
  }
  assert.ok(fMax < 12, `Olive table wide/beveled rim maxPosErr must be <12, got +${fMax.toFixed(1)}`);
  assert.ok(fMin > -12, `Olive table H.264 ringing minNegErr must be >-12, got ${fMin.toFixed(1)}`);
  assert.ok(Math.sqrt(fSq / fCnt) < 3.5, `Olive table RMSE must be <3.5, got ${Math.sqrt(fSq / fCnt).toFixed(2)}`);

  // Video mode calibration + per-frame restoration check
  const frames: Uint8ClampedArray[] = [];
  for (let f = 0; f < 10; f++) {
    frames.push(renderBokehFrame((f - 5) * 4).buf);
  }
  const { calibration } = calibrateSparkleFromKeyframes(frames, W, H);
  assert.equal(calibration.region.detected, true);
  const { winX, winY, winW, winH } = calibration.region;
  const f5Patch = new Uint8ClampedArray(winW * winH * 4);
  for (let py = 0; py < winH; py++) {
    const s = ((winY + py) * W + winX) * 4;
    f5Patch.set(frames[5].subarray(s, s + winW * 4), py * winW * 4);
  }
  const vidRestored = applyFrameReverseAlpha(
    f5Patch,
    winW,
    winH,
    calibration.alphaMap,
    calibration.logoColor,
    calibration.binaryMask
  );

  let vMaxPos = 0;
  let vMinNeg = 0;
  for (let y = Math.round(cy - 32); y <= Math.round(cy + 32); y++) {
    for (let x = Math.round(cx - 32); x <= Math.round(cx + 32); x++) {
      const p4 = ((y - winY) * winW + (x - winX)) * 4;
      const t4 = (y * W + x) * 4;
      const lOut = 0.299 * vidRestored[p4] + 0.587 * vidRestored[p4 + 1] + 0.114 * vidRestored[p4 + 2];
      const lTru = 0.299 * truth[t4] + 0.587 * truth[t4 + 1] + 0.114 * truth[t4 + 2];
      const d = lOut - lTru;
      if (d > vMaxPos) vMaxPos = d;
      if (d < vMinNeg) vMinNeg = d;
    }
  }
  assert.ok(vMaxPos < 26, `Video frame expected zero white border (<26), got +${vMaxPos.toFixed(1)}`);
  assert.ok(vMinNeg > -18, `Video frame expected zero black tips (>-18), got ${vMinNeg.toFixed(1)}`);
});

test('Resized 1:1 (512x512) sparkle at DEFAULT_WM over sharp horizontal shelf edge detects cleanly and preserves crisp edge', () => {
  const W = 512, H = 512;
  const cx = DEFAULT_WM.cx * W;
  const cy = DEFAULT_WM.cy * H;
  const boxSize = Math.round(DEFAULT_WM.size * W); // 44px
  const tpl = generateSparkleTemplate(boxSize, 0.54, 0.44);
  const x0 = Math.round(cx - boxSize * 0.5);
  const y0 = Math.round(cy - boxSize * 0.5);

  const data = new Uint8ClampedArray(W * H * 4);
  const truth = new Uint8ClampedArray(W * H * 4);

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p4 = (y * W + x) * 4;
      const grain = ((x * 17 + y * 31) % 5) - 2;
      let r = 132 + grain, g = 102 + grain, b = 74 + grain; // warm wood shelf top
      if (y === Math.round(cy) - 4 || y === Math.round(cy) - 3) {
        r = 148 + grain; g = 118 + grain; b = 88 + grain; // bright shelf bevel highlight
      } else if (y > Math.round(cy) - 3 && y <= Math.round(cy) + 6) {
        r = 104 + grain; g = 78 + grain; b = 56 + grain; // shelf front face
      } else if (y > Math.round(cy) + 6) {
        r = 28 + grain; g = 21 + grain; b = 15 + grain; // deep dark shadow under shelf
      }
      // Vertical divider frame at x >= 462
      if (x >= 462) {
        r = 96 + grain; g = 72 + grain; b = 52 + grain;
      }

      truth[p4] = r; truth[p4 + 1] = g; truth[p4 + 2] = b; truth[p4 + 3] = 255;

      let a = 0;
      const tx = x - x0;
      const ty = y - y0;
      if (tx >= 0 && tx < boxSize && ty >= 0 && ty < boxSize) {
        a = tpl[ty * boxSize + tx] * 0.62;
      }
      data[p4] = Math.round(r * (1 - a) + 255 * a);
      data[p4 + 1] = Math.round(g * (1 - a) + 255 * a);
      data[p4 + 2] = Math.round(b * (1 - a) + 255 * a);
      data[p4 + 3] = 255;
    }
  }

  const res = removeImageWatermark(data, W, H, { quality: 'reverse-alpha', maskGrow: 3 });
  assert.equal(res.region.detected, true, '1:1 512x512 DEFAULT_WM shelf-edge sparkle must be auto-detected');
  assert.ok(
    Math.hypot(res.region.centerX - cx, res.region.centerY - cy) <= 4.5,
    `Expected center near (${cx.toFixed(1)}, ${cy.toFixed(1)}), got (${res.region.centerX.toFixed(1)}, ${res.region.centerY.toFixed(1)})`
  );
  assert.ok(
    Math.abs(res.region.starSize - boxSize) <= 8,
    `Expected boxSize near ${boxSize}, got ${res.region.starSize.toFixed(1)}`
  );

  // Verify BOTH the bright shelf bevel above and deep dark shadow below are restored sharply without blur or halo
  const lumOut = (x: number, y: number) => {
    const p4 = (y * W + x) * 4;
    return 0.299 * res.outputData[p4] + 0.587 * res.outputData[p4 + 1] + 0.114 * res.outputData[p4 + 2];
  };
  const lumTruth = (x: number, y: number) => {
    const p4 = (y * W + x) * 4;
    return 0.299 * truth[p4] + 0.587 * truth[p4 + 1] + 0.114 * truth[p4 + 2];
  };

  const cX = Math.round(cx);
  const cY = Math.round(cy);
  const topErr = Math.abs(lumOut(cX, cY - 10) - lumTruth(cX, cY - 10));
  const bevelErr = Math.abs(lumOut(cX, cY - 3) - lumTruth(cX, cY - 3));
  const darkErr = Math.abs(lumOut(cX, cY + 12) - lumTruth(cX, cY + 12));
  assert.ok(topErr < 8, `Top wood surface error should be <8, got ${topErr.toFixed(1)}`);
  assert.ok(bevelErr < 10, `Shelf bevel highlight error should be <10, got ${bevelErr.toFixed(1)}`);
  assert.ok(darkErr < 8, `Dark shadow underside error should be <8, got ${darkErr.toFixed(1)}`);

  // Clean shelf edge (without watermark) must NOT false-trigger
  const cleanRes = removeImageWatermark(truth, W, H, { autoDetect: true });
  assert.equal(cleanRes.region.detected, false, 'Clean shelf edge without sparkle must stay untouched');

  // Perspective-tilted 512x512 1:1 shelf with soft alpha=0.31 and adjacent vertical wall at x>=456
  const tiltedData = new Uint8ClampedArray(W * H * 4);
  const tiltedTruth = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p4 = (y * W + x) * 4;
      const grain = ((x * 17 + y * 31) % 5) - 2;
      const shelfShiftY = Math.round(-0.07 * (x - cx));
      const yRel = y - shelfShiftY;
      let r = 136 + grain, g = 104 + grain, b = 74 + grain;
      if (yRel === Math.round(cy) - 4 || yRel === Math.round(cy) - 3) {
        r = 158 + grain; g = 124 + grain; b = 90 + grain;
      } else if (yRel > Math.round(cy) - 3 && yRel <= Math.round(cy) + 6) {
        r = 108 + grain; g = 80 + grain; b = 56 + grain;
      } else if (yRel > Math.round(cy) + 6) {
        r = 28 + grain; g = 21 + grain; b = 15 + grain;
      }
      if (x >= 456) {
        r = 96 + grain; g = 72 + grain; b = 52 + grain;
      }
      tiltedTruth[p4] = r; tiltedTruth[p4 + 1] = g; tiltedTruth[p4 + 2] = b; tiltedTruth[p4 + 3] = 255;

      let a = 0;
      const tx = x - x0;
      const ty = y - y0;
      if (tx >= 0 && tx < boxSize && ty >= 0 && ty < boxSize) {
        a = tpl[ty * boxSize + tx] * 0.31;
      }
      tiltedData[p4] = Math.round(r * (1 - a) + 255 * a);
      tiltedData[p4 + 1] = Math.round(g * (1 - a) + 255 * a);
      tiltedData[p4 + 2] = Math.round(b * (1 - a) + 255 * a);
      tiltedData[p4 + 3] = 255;
    }
  }

  const tiltedRes = removeImageWatermark(tiltedData, W, H, { quality: 'reverse-alpha', maskGrow: 3 });
  assert.equal(tiltedRes.region.detected, true, 'Tilted 1:1 shelf sparkle at alpha=0.31 must auto-detect');
  assert.ok(
    Math.hypot(tiltedRes.region.centerX - cx, tiltedRes.region.centerY - cy) <= 5,
    `Tilted center should match (~${cx.toFixed(1)}, ${cy.toFixed(1)}), got (${tiltedRes.region.centerX.toFixed(1)}, ${tiltedRes.region.centerY.toFixed(1)})`
  );
  const tLumOut = (x: number, y: number) => {
    const p4 = (y * W + x) * 4;
    return 0.299 * tiltedRes.outputData[p4] + 0.587 * tiltedRes.outputData[p4 + 1] + 0.114 * tiltedRes.outputData[p4 + 2];
  };
  const tLumTruth = (x: number, y: number) => {
    const p4 = (y * W + x) * 4;
    return 0.299 * tiltedTruth[p4] + 0.587 * tiltedTruth[p4 + 1] + 0.114 * tiltedTruth[p4 + 2];
  };
  const bevelAtCx = Math.abs(tLumOut(cX, cY - 3) - tLumTruth(cX, cY - 3));
  const darkAtCx = Math.abs(tLumOut(cX, cY + 12) - tLumTruth(cX, cY + 12));
  assert.ok(bevelAtCx < 10, `Tilted bevel error should stay <10 (no smudge), got ${bevelAtCx.toFixed(1)}`);
  assert.ok(darkAtCx < 8, `Tilted shadow error should stay <8, got ${darkAtCx.toFixed(1)}`);

  // Manual brush over tilted shelf sparkle must use clean directional fill (zero blocky checkerboards)
  const tiltedBrush = new Uint8Array(W * H);
  for (let y = cY - 18; y <= cY + 18; y++) {
    for (let x = cX - 18; x <= cX + 18; x++) {
      if (Math.hypot(x - cX, y - cY) <= 18) tiltedBrush[y * W + x] = 1;
    }
  }
  const brushRes = removeImageWatermark(tiltedData, W, H, { manualBrushMask: tiltedBrush, maskGrow: 2 });
  const brushLipErr = Math.abs(
    (0.299 * brushRes.outputData[((cY - 3) * W + cX) * 4] +
      0.587 * brushRes.outputData[((cY - 3) * W + cX) * 4 + 1] +
      0.114 * brushRes.outputData[((cY - 3) * W + cX) * 4 + 2]) -
      tLumTruth(cX, cY - 3)
  );
  assert.ok(brushLipErr < 10, `Manual brush over tilted shelf bevel must preserve lip cleanly (<10), got ${brushLipErr.toFixed(1)}`);
});

test('Auto-detects and removes translucent sparkles over busy corners, tight 8px crops, downscaled 24px portrait, and bright backgrounds', () => {
  // 1) Translucent sparkle (alpha=0.34) over high-contrast irregular bokeh/pebble corner (rawBgStd > 18)
  {
    const W = 720, H = 720;
    const boxSize = 60, margin = 58;
    const cx = W - margin - boxSize * 0.5;
    const cy = H - margin - boxSize * 0.5;
    const tpl = generateSparkleTemplate(boxSize, 0.58, 0.44);
    const x0 = Math.round(cx - boxSize * 0.5);
    const y0 = Math.round(cy - boxSize * 0.5);

    const withStar = new Uint8ClampedArray(W * H * 4);
    const cleanCorner = new Uint8ClampedArray(W * H * 4);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const p4 = (y * W + x) * 4;
        // High-contrast non-periodic organic bokeh circles & foliage blobs (std > 18 in bottom-right corner)
        const b1 = Math.exp(-(((x - (cx - 42)) ** 2) / 520 + ((y - (cy - 18)) ** 2) / 480));
        const b2 = Math.exp(-(((x - (cx + 34)) ** 2) / 420 + ((y - (cy - 36)) ** 2) / 420));
        const b3 = Math.exp(-(((x - (cx - 12)) ** 2) / 600 + ((y - (cy + 36)) ** 2) / 380));
        const r = Math.min(220, Math.round(74 + b1 * 95 + b2 * 55));
        const g = Math.min(220, Math.round(82 + b1 * 80 + b3 * 72));
        const b = Math.min(220, Math.round(62 + b2 * 65 + b3 * 40));

        cleanCorner[p4] = r; cleanCorner[p4 + 1] = g; cleanCorner[p4 + 2] = b; cleanCorner[p4 + 3] = 255;

        let a = 0;
        const tx = x - x0, ty = y - y0;
        if (tx >= 0 && tx < boxSize && ty >= 0 && ty < boxSize) {
          a = tpl[ty * boxSize + tx] * 0.34;
        }
        withStar[p4] = Math.round(r * (1 - a) + 255 * a);
        withStar[p4 + 1] = Math.round(g * (1 - a) + 255 * a);
        withStar[p4 + 2] = Math.round(b * (1 - a) + 255 * a);
        withStar[p4 + 3] = 255;
      }
    }

    const resStar = removeImageWatermark(withStar, W, H, { autoDetect: true });
    assert.equal(resStar.region.detected, true, 'Translucent sparkle over busy bokeh corner must auto-detect');
    assert.ok(
      Math.hypot(resStar.region.centerX - cx, resStar.region.centerY - cy) <= 6,
      `Expected center near (${cx}, ${cy}), got (${resStar.region.centerX.toFixed(1)}, ${resStar.region.centerY.toFixed(1)})`
    );

    const resClean = removeImageWatermark(cleanCorner, W, H, { autoDetect: true });
    assert.equal(resClean.region.detected, false, 'Identical busy bokeh corner without sparkle must stay clean');
  }

  // 2) Tightly cropped 8px corner margin + wide-arm (power=0.68) on downscaled 400x640 portrait
  {
    const W = 400, H = 640;
    const boxSize = 24, margin = 8;
    const cx = W - margin - boxSize * 0.5;
    const cy = H - margin - boxSize * 0.5;
    const tpl = generateSparkleTemplate(boxSize, 0.68, 0.44);
    const x0 = Math.round(cx - boxSize * 0.5);
    const y0 = Math.round(cy - boxSize * 0.5);
    const data = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const p4 = (y * W + x) * 4;
        const r = 46 + ((x + y) % 7), g = 62 + ((x * 2) % 7), b = 88;
        const tx = x - x0, ty = y - y0;
        const a = tx >= 0 && tx < boxSize && ty >= 0 && ty < boxSize ? tpl[ty * boxSize + tx] * 0.72 : 0;
        data[p4] = Math.round(r * (1 - a) + 255 * a);
        data[p4 + 1] = Math.round(g * (1 - a) + 255 * a);
        data[p4 + 2] = Math.round(b * (1 - a) + 255 * a);
        data[p4 + 3] = 255;
      }
    }
    const res = removeImageWatermark(data, W, H, { autoDetect: true });
    assert.equal(res.region.detected, true, 'Tight 8px-margin 24px wide-arm sparkle on 400x640 must auto-detect');
    const c4 = (Math.round(cy) * W + Math.round(cx)) * 4;
    assert.ok(res.outputData[c4] < 85, `Expected sparkle core restored cleanly (<85), got ${res.outputData[c4]}`);
  }

  // 3) Bright sky/paper corner (bg = 232) subtle white sparkle
  {
    const W = 800, H = 800;
    const boxSize = 68, margin = 64;
    const cx = W - margin - boxSize * 0.5;
    const cy = H - margin - boxSize * 0.5;
    const tpl = generateSparkleTemplate(boxSize, 0.56, 0.44);
    const x0 = Math.round(cx - boxSize * 0.5);
    const y0 = Math.round(cy - boxSize * 0.5);
    const data = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const p4 = (y * W + x) * 4;
        const bg = 232;
        const tx = x - x0, ty = y - y0;
        const a = tx >= 0 && tx < boxSize && ty >= 0 && ty < boxSize ? tpl[ty * boxSize + tx] * 0.55 : 0;
        const v = Math.round(bg * (1 - a) + 255 * a);
        data[p4] = v; data[p4 + 1] = v; data[p4 + 2] = v; data[p4 + 3] = 255;
      }
    }
    const res = removeImageWatermark(data, W, H, { autoDetect: true });
    assert.equal(res.region.detected, true, 'Subtle white sparkle over bright 232 background must auto-detect');
    const c4 = (Math.round(cy) * W + Math.round(cx)) * 4;
    assert.ok(Math.abs(res.outputData[c4] - 232) <= 4, `Expected bright background restored to ~232, got ${res.outputData[c4]}`);
  }
});




