import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

interface WmConfig {
  cx: number;
  cy: number;
  size: number;
}

interface Region {
  x: number;
  y: number;
  w: number;
  h: number;
  centerX: number;
  centerY: number;
  starRadius: number;
  radius: number;
  winX: number;
  winY: number;
  winW: number;
  winH: number;
}

interface RemovalResult {
  outputData: Uint8ClampedArray;
  mask: Uint8Array;
  usedFallback: boolean;
  maskPixels: number;
}

interface CoreExports {
  DEFAULT_WM: WmConfig;
  REGION_PADDING: number;
  SOURCE_SCALE: number;
  computeRegion: (width: number, height: number, wm?: WmConfig) => Region;
  buildMask: (
    data: Uint8ClampedArray,
    winW: number,
    winH: number,
    region: Region,
    maskGrow?: number
  ) => Uint8Array;
  dilateMask: (mask: Uint8Array, width: number, height: number, radiusPx: number) => Uint8Array;
  criminisiInpaint: (
    srcData: Uint8ClampedArray,
    winW: number,
    winH: number,
    binaryMask: Uint8Array,
    seed?: number
  ) => { filledData: Uint8ClampedArray; maskCount: number; steps: number };
  blendRegion: (
    origData: Uint8ClampedArray,
    filledData: Uint8ClampedArray,
    winW: number,
    winH: number,
    binaryMask: Uint8Array,
    seed?: number
  ) => Uint8ClampedArray;
  removeWatermarkCore: (
    regionData: Uint8ClampedArray,
    winW: number,
    winH: number,
    W: number,
    H: number,
    params: { wm?: WmConfig; region?: Region; maskGrow?: number; quality?: 'patch' | 'fast' }
  ) => RemovalResult;
  buildZipBytes: (entries: Array<{ name: string; data: Uint8Array }>) => Uint8Array;
  getCleanFilename: (name: string) => string;
}

function loadCoreFromIndexHtml(): CoreExports {
  const html = fs.readFileSync(path.resolve(process.cwd(), 'index.html'), 'utf8');
  const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, 'Expected inline <script> block in index.html');
  const script = scriptMatch[1];

  const engineStart = script.indexOf('const DEFAULT_WM');
  const engineEnd = script.indexOf('// Inline Blob Web Worker Runner');
  assert.ok(engineStart !== -1 && engineEnd !== -1, 'Could not locate pure engine block');

  const zipStart = script.indexOf('const CRC32_TABLE');
  const zipEnd = script.indexOf('// Application State & DOM References');
  assert.ok(zipStart !== -1 && zipEnd !== -1, 'Could not locate ZIP builder block');

  const fnMatch = script.match(/function getCleanFilename[\s\S]*?\n\s*\}/);
  assert.ok(fnMatch, 'Could not locate getCleanFilename');

  const wrapped = `
    ${script.slice(engineStart, engineEnd)}
    ${script.slice(zipStart, zipEnd)}
    ${fnMatch[0]}
    ({
      DEFAULT_WM,
      REGION_PADDING,
      SOURCE_SCALE,
      computeRegion,
      buildMask,
      dilateMask,
      criminisiInpaint,
      blendRegion,
      removeWatermarkCore,
      buildZipBytes,
      getCleanFilename
    });
  `;

  return vm.runInNewContext(wrapped, {
    Math,
    Object,
    Int8Array,
    Int16Array,
    Int32Array,
    Uint8Array,
    Uint8ClampedArray,
    Uint32Array,
    Float32Array,
    DataView,
    TextEncoder
  }) as CoreExports;
}

const core = loadCoreFromIndexHtml();

function makeTexturedRegion(W: number, H: number, wm = core.DEFAULT_WM) {
  const region = core.computeRegion(W, H, wm);
  const { winW, winH } = region;
  const data = new Uint8ClampedArray(winW * winH * 4);
  const truth = new Uint8ClampedArray(winW * winH * 4);
  const localCx = region.centerX - region.winX;
  const localCy = region.centerY - region.winY;
  const rStar = region.starRadius;

  for (let py = 0; py < winH; py++) {
    for (let px = 0; px < winW; px++) {
      const idx = (py * winW + px) * 4;
      // Repeating crisp woven texture with gentle gradient
      const gx = region.winX + px;
      const gy = region.winY + py;
      const pattern = Math.round(Math.sin(gx * 0.55) * 14 + Math.cos(gy * 0.55) * 14);
      const r = Math.max(0, Math.min(255, 76 + pattern + Math.round((px / winW) * 18)));
      const g = Math.max(0, Math.min(255, 92 + pattern + Math.round((py / winH) * 16)));
      const b = Math.max(0, Math.min(255, 114 + pattern));
      truth[idx] = r;
      truth[idx + 1] = g;
      truth[idx + 2] = b;
      truth[idx + 3] = 245;

      // Stamp bright semi-transparent 4-point Gemini sparkle at center
      const u = Math.abs(px - localCx) / rStar;
      const v = Math.abs(py - localCy) / rStar;
      const inStar = u <= 1 && v <= 1 && Math.pow(u, 0.58) + Math.pow(v, 0.58) <= 0.96;
      if (inStar) {
        data[idx] = Math.min(255, Math.round(r * 0.25 + 255 * 0.75));
        data[idx + 1] = Math.min(255, Math.round(g * 0.25 + 255 * 0.75));
        data[idx + 2] = Math.min(255, Math.round(b * 0.25 + 255 * 0.75));
        data[idx + 3] = 245;
      } else {
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 245;
      }
    }
  }

  return { region, data, truth };
}

test('DEFAULT_WM and computeRegion produce padded search region and ~3x source window', () => {
  assert.deepEqual({ ...core.DEFAULT_WM }, { cx: 0.834, cy: 0.831, size: 0.085 });
  assert.equal(core.REGION_PADDING, 0.25);

  const r1024 = core.computeRegion(1024, 1024);
  assert.ok(r1024.w >= 107 && r1024.w <= 111, `Expected ~25% padded square, got ${r1024.w}`);
  assert.ok(r1024.winW >= r1024.w * 2.5, `Source window should be ~3x search box, got ${r1024.winW} vs ${r1024.w}`);
  assert.ok(r1024.winX >= 0 && r1024.winY >= 0);
  assert.ok(r1024.winX + r1024.winW <= 1024 && r1024.winY + r1024.winH <= 1024);
});

test('buildMask creates a tight star mask (not full square) and dilateMask grows it', () => {
  const { region, data } = makeTexturedRegion(1024, 1024);
  const mask0 = core.buildMask(data, region.winW, region.winH, region, 0);
  const mask3 = core.buildMask(data, region.winW, region.winH, region, 3);

  let count0 = 0;
  let count3 = 0;
  for (let i = 0; i < mask0.length; i++) {
    count0 += mask0[i];
    count3 += mask3[i];
  }

  const fullSearchArea = region.w * region.h;
  assert.ok(count0 > 400, `Expected detected star mask, got ${count0} px`);
  assert.ok(count0 < fullSearchArea * 0.55, `Mask should not fill whole square (${count0} vs ${fullSearchArea})`);
  assert.ok(count3 > count0, `Dilated mask (${count3}) must exceed un-dilated mask (${count0})`);
});

test('exemplar pipeline removes sparkle, preserves texture grain, keeps alpha, and is deterministic', () => {
  const { region, data, truth } = makeTexturedRegion(1024, 1024);

  const run1 = core.removeWatermarkCore(data, region.winW, region.winH, 1024, 1024, {
    region,
    maskGrow: 3,
    quality: 'patch'
  });
  const run2 = core.removeWatermarkCore(data, region.winW, region.winH, 1024, 1024, {
    region,
    maskGrow: 3,
    quality: 'patch'
  });

  assert.equal(run1.usedFallback, false, 'High-quality exemplar mode should succeed without fallback');
  assert.ok(run1.maskPixels > 0);
  assert.deepEqual(Array.from(run1.outputData), Array.from(run2.outputData), 'Output must be deterministic');

  // Verify bright white sparkle at center is removed and alpha preserved
  const cx = Math.round(region.centerX - region.winX);
  const cy = Math.round(region.centerY - region.winY);
  const c4 = (cy * region.winW + cx) * 4;
  assert.ok(run1.outputData[c4] < 160, `Center should no longer be bright white sparkle, got R=${run1.outputData[c4]}`);
  assert.equal(run1.outputData[c4 + 3], 245, 'Original alpha must be preserved');

  // Verify texture energy (high-frequency variance) inside filled mask is preserved (not blurred flat)
  let filledMean = 0;
  let truthMean = 0;
  let count = 0;
  for (let i = 0; i < run1.mask.length; i++) {
    if (!run1.mask[i]) continue;
    filledMean += run1.outputData[i * 4];
    truthMean += truth[i * 4];
    count++;
  }
  filledMean /= count;
  truthMean /= count;

  let filledVar = 0;
  let truthVar = 0;
  for (let i = 0; i < run1.mask.length; i++) {
    if (!run1.mask[i]) continue;
    filledVar += (run1.outputData[i * 4] - filledMean) ** 2;
    truthVar += (truth[i * 4] - truthMean) ** 2;
  }
  const filledStd = Math.sqrt(filledVar / count);
  const truthStd = Math.sqrt(truthVar / count);

  assert.ok(
    filledStd >= truthStd * 0.65,
    `Exemplar fill must preserve surface texture (filledStd=${filledStd.toFixed(2)} vs truthStd=${truthStd.toFixed(2)})`
  );
  assert.ok(
    Math.abs(filledMean - truthMean) < 12,
    `Filled mean color should closely match background (${filledMean.toFixed(1)} vs ${truthMean.toFixed(1)})`
  );
});

test('2048x2048 exemplar removal finishes under 1.5 seconds', () => {
  const { region, data } = makeTexturedRegion(2048, 2048);
  const t0 = performance.now();
  const res = core.removeWatermarkCore(data, region.winW, region.winH, 2048, 2048, {
    region,
    maskGrow: 3,
    quality: 'patch'
  });
  const elapsed = performance.now() - t0;

  assert.equal(res.usedFallback, false);
  assert.ok(elapsed < 1500, `2048x2048 exemplar removal took ${elapsed.toFixed(1)}ms (budget < 1500ms)`);
});

test('buildZipBytes generates valid ZIP archive headers and filenames', () => {
  const bytes = core.buildZipBytes([
    { name: 'one_clean.png', data: new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]) },
    { name: 'two_clean.png', data: new Uint8Array([1, 2, 3, 4]) }
  ]);
  // Local file header magic PK\x03\x04
  assert.equal(bytes[0], 0x50);
  assert.equal(bytes[1], 0x4b);
  assert.equal(bytes[2], 0x03);
  assert.equal(bytes[3], 0x04);
  // End of Central Directory magic PK\x05\x06 at bytes.length - 22
  const eocdOff = bytes.length - 22;
  assert.equal(bytes[eocdOff], 0x50);
  assert.equal(bytes[eocdOff + 1], 0x4b);
  assert.equal(bytes[eocdOff + 2], 0x05);
  assert.equal(bytes[eocdOff + 3], 0x06);
  assert.equal(core.getCleanFilename('photo.webp'), 'photo_clean.png');
});
