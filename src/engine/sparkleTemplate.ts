/**
 * Universal Multi-Aspect-Ratio & Multi-Resolution Gemini / Nano Banana / OmniFlash
 * Watermark Detection & Zero-Blur Mathematical Restoration Engine.
 */

export interface WmConfig {
  cx: number;
  cy: number;
  size: number;
}

export interface DetectedRegion {
  x: number;
  y: number;
  w: number;
  h: number;
  centerX: number;
  centerY: number;
  starSize: number;
  starRadius: number;
  radius: number;
  winX: number;
  winY: number;
  winW: number;
  winH: number;
  confidence: number;
  ncc: number;
  deltaL: number;
  detected: boolean;
  sourceLabel: string;
}

export type RemovalQuality = 'reverse-alpha' | 'patch' | 'fast';

export interface RemovalParams {
  wm?: WmConfig;
  manualRegion?: { x: number; y: number; w: number; h: number } | null;
  manualBrushMask?: Uint8Array | null; // full-image binary mask or patch mask
  maskGrow?: number;
  quality?: RemovalQuality;
  autoDetect?: boolean;
}

export interface RemovalResult {
  outputData: Uint8ClampedArray;
  alphaMap: Float32Array;
  mask: Uint8Array;
  region: DetectedRegion;
  usedFallback: boolean;
  maskPixels: number;
  methodUsed: string;
}

// Preserved legacy 1:1 constants + multi-aspect catalog
export const DEFAULT_WM: Readonly<WmConfig> = Object.freeze({ cx: 0.834, cy: 0.831, size: 0.085 });
export const REGION_PADDING = 0.25;
export const SOURCE_SCALE = 3.0;
export const DEFAULT_MASK_GROW = 3;

export const CATALOG_SIZES = [48, 96, 44, 42] as const;
export const CATALOG_MARGINS = [32, 64, 82, 96, 192] as const;
export const PROPORTIONAL_SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5] as const;
export const DETECTION_CONFIDENCE_THRESHOLD = 0.56;

export function clampByte(v: number): number {
  return v <= 0 ? 0 : v >= 255 ? 255 : v;
}

export function createSeededRng(seed: number): () => number {
  let a = seed >>> 0;
  return function nextRand(): number {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function formatAspectRatio(width: number, height: number): string {
  if (width <= 0 || height <= 0) return '1:1';
  const ratio = width / height;
  const known: Array<[number, string, number?]> = [
    [1, '1:1'],
    [16 / 9, '16:9'],
    [9 / 16, '9:16'],
    [4 / 5, '4:5'],
    [5 / 4, '5:4'],
    [3 / 4, '3:4'],
    [4 / 3, '4:3'],
    [21 / 9, '21:9', 0.06],
    [9 / 21, '9:21', 0.02],
    [3 / 2, '3:2'],
    [2 / 3, '2:3']
  ];
  for (const [target, label, tol] of known) {
    if (Math.abs(ratio - target) <= (tol ?? 0.025)) return label;
  }
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
  const g = gcd(Math.round(width), Math.round(height));
  const rw = Math.round(width / g);
  const rh = Math.round(height / g);
  if (rw <= 25 && rh <= 25) return `${rw}:${rh}`;
  return `${ratio.toFixed(2)}:1`;
}

/**
 * Generates an anti-aliased 4-point Gemini / Nano Banana / OmniFlash sparkle alpha template
 * (values in [0, 1]) inside a `boxSize x boxSize` square.
 */
export function generateSparkleTemplate(boxSize: number, power = 0.56, starRadiusRatio = 0.44): Float32Array {
  const s = Math.max(8, Math.round(boxSize));
  const tpl = new Float32Array(s * s);
  const half = s * 0.5;
  const starR = Math.max(3, s * starRadiusRatio);
  const aaWidth = Math.max(1.0, s * 0.032);

  for (let y = 0; y < s; y++) {
    const dy = Math.abs(y + 0.5 - half);
    const v = dy / starR;
    const row = y * s;
    for (let x = 0; x < s; x++) {
      const dx = Math.abs(x + 0.5 - half);
      const u = dx / starR;
      if (u <= 1.15 && v <= 1.15) {
        const dStar = Math.pow(Math.min(1.5, u), power) + Math.pow(Math.min(1.5, v), power);
        // Smooth edge across dStar ~ 1.0 plus faint soft glow halo
        const edgeDist = (dStar - 1.0) * (starR * 0.45);
        let a = 0;
        if (edgeDist <= -aaWidth) {
          a = 1;
        } else if (edgeDist < aaWidth) {
          const t = (aaWidth - edgeDist) / (2 * aaWidth);
          a = t * t * (3 - 2 * t);
        } else if (edgeDist < aaWidth * 2.6) {
          const g = 1 - (edgeDist - aaWidth) / (aaWidth * 1.6);
          a = 0.14 * g * g;
        }
        tpl[row + x] = a;
      }
    }
  }
  return tpl;
}

/**
 * Computes source-window bounds enclosing the search box while keeping ~3x context inside image.
 */
export function buildRegionFromBox(
  width: number,
  height: number,
  centerX: number,
  centerY: number,
  starSize: number,
  padding = REGION_PADDING,
  meta: { confidence?: number; ncc?: number; deltaL?: number; detected?: boolean; sourceLabel?: string } = {}
): DetectedRegion {
  const baseSide = Math.max(12, starSize);
  const searchSide = baseSide * (1 + padding);

  const sx1 = Math.max(0, Math.min(width - 1, Math.round(centerX - searchSide / 2)));
  const sy1 = Math.max(0, Math.min(height - 1, Math.round(centerY - searchSide / 2)));
  const sx2 = Math.max(sx1 + 1, Math.min(width, Math.round(centerX + searchSide / 2)));
  const sy2 = Math.max(sy1 + 1, Math.min(height, Math.round(centerY + searchSide / 2)));

  const winSide = Math.min(Math.max(width, height), Math.round(searchSide * SOURCE_SCALE));
  const halfWin = Math.round(winSide / 2);
  let winX = Math.round(centerX - halfWin);
  let winY = Math.round(centerY - halfWin);
  let winX2 = winX + winSide;
  let winY2 = winY + winSide;

  if (winX2 > width) {
    winX -= winX2 - width;
    winX2 = width;
  }
  if (winY2 > height) {
    winY -= winY2 - height;
    winY2 = height;
  }
  if (winX < 0) {
    winX2 = Math.min(width, winX2 - winX);
    winX = 0;
  }
  if (winY < 0) {
    winY2 = Math.min(height, winY2 - winY);
    winY = 0;
  }

  winX = Math.max(0, Math.min(winX, sx1));
  winY = Math.max(0, Math.min(winY, sy1));
  winX2 = Math.min(width, Math.max(winX2, sx2));
  winY2 = Math.min(height, Math.max(winY2, sy2));

  return {
    x: sx1,
    y: sy1,
    w: sx2 - sx1,
    h: sy2 - sy1,
    centerX,
    centerY,
    starSize: baseSide,
    starRadius: baseSide / 2,
    radius: searchSide / 2,
    winX,
    winY,
    winW: winX2 - winX,
    winH: winY2 - winY,
    confidence: meta.confidence ?? 1,
    ncc: meta.ncc ?? 0,
    deltaL: meta.deltaL ?? 0,
    detected: meta.detected ?? true,
    sourceLabel: meta.sourceLabel ?? 'Auto'
  };
}

export function computeRegion(width: number, height: number, wm: WmConfig = DEFAULT_WM): DetectedRegion {
  const starSize = Math.max(12, wm.size * Math.min(width, height));
  return buildRegionFromBox(width, height, wm.cx * width, wm.cy * height, starSize, REGION_PADDING, {
    sourceLabel: 'Manual ratios'
  });
}

function generateCircleTemplate(boxSize: number): Float32Array {
  const s = Math.max(8, Math.round(boxSize));
  const tpl = new Float32Array(s * s);
  const half = s * 0.5;
  const r = Math.max(3, s * 0.34);
  for (let y = 0; y < s; y++) {
    const dy = y + 0.5 - half;
    const row = y * s;
    for (let x = 0; x < s; x++) {
      const dx = x + 0.5 - half;
      const d = Math.hypot(dx, dy) / r;
      tpl[row + x] = d <= 1 ? Math.max(0, 1 - d * d) : 0;
    }
  }
  return tpl;
}

interface CachedScoreTpl {
  tpl: Float32Array;
  circleTpl: Float32Array;
  s: number;
  rowLx: Int16Array;
  rowRx: Int16Array;
  colTy: Int16Array;
  colBy: Int16Array;
}

function getCachedScoreTemplate(
  s: number,
  tplCache: Map<number, CachedScoreTpl>
): CachedScoreTpl {
  let entry = tplCache.get(s);
  if (entry) return entry;

  const tpl = generateSparkleTemplate(s);
  const circleTpl = generateCircleTemplate(s);
  const rowLx = new Int16Array(s);
  const rowRx = new Int16Array(s);
  const colTy = new Int16Array(s);
  const colBy = new Int16Array(s);

  for (let ty = 0; ty < s; ty++) {
    const tRow = ty * s;
    let minX = s, maxX = -1;
    for (let tx = 0; tx < s; tx++) {
      if (tpl[tRow + tx] > 0.02) {
        if (tx < minX) minX = tx;
        if (tx > maxX) maxX = tx;
      }
    }
    if (maxX >= minX) {
      rowLx[ty] = Math.max(0, minX - 2);
      rowRx[ty] = Math.min(s - 1, maxX + 2);
    } else {
      rowLx[ty] = 2;
      rowRx[ty] = Math.max(2, s - 3);
    }
  }

  for (let tx = 0; tx < s; tx++) {
    let minY = s, maxY = -1;
    for (let ty = 0; ty < s; ty++) {
      if (tpl[ty * s + tx] > 0.02) {
        if (ty < minY) minY = ty;
        if (ty > maxY) maxY = ty;
      }
    }
    if (maxY >= minY) {
      colTy[tx] = Math.max(0, minY - 2);
      colBy[tx] = Math.min(s - 1, maxY + 2);
    } else {
      colTy[tx] = 2;
      colBy[tx] = Math.max(2, s - 3);
    }
  }

  entry = { tpl, circleTpl, s, rowLx, rowRx, colTy, colBy };
  tplCache.set(s, entry);
  return entry;
}

/**
 * Evaluates Normalized Cross-Correlation (NCC) + local brightness residual against the 4-point sparkle
 * template at candidate (cx, cy, size) in full-image RGB data, using both raw luma AND
 * tight contour-exterior directional continuation (with small slope tolerance for perspective shelves).
 */
function scoreSparkleCandidate(
  fullData: Uint8ClampedArray,
  W: number,
  H: number,
  cx: number,
  cy: number,
  starSize: number,
  tplCache: Map<number, CachedScoreTpl>
): {
  ncc: number;
  deltaL: number;
  confidence: number;
  rawNcc: number;
  dirNcc: number;
  dirBgStd: number;
  usedDir: boolean;
  hasStarArmStructure: boolean;
} {
  const s = Math.max(14, Math.min(260, Math.round(starSize)));
  const entry = getCachedScoreTemplate(s, tplCache);

  const x0 = Math.round(cx - s * 0.5);
  const y0 = Math.round(cy - s * 0.5);
  if (x0 < 0 || y0 < 0 || x0 + s > W || y0 + s > H) {
    return {
      ncc: -1,
      deltaL: 0,
      confidence: 0,
      rawNcc: -1,
      dirNcc: -1,
      dirBgStd: 99,
      usedDir: false,
      hasStarArmStructure: false
    };
  }

  const lumaAt = (gx: number, gy: number): number => {
    const cx0 = gx < 0 ? 0 : gx >= W ? W - 1 : gx;
    const cy0 = gy < 0 ? 0 : gy >= H ? H - 1 : gy;
    const p4 = (cy0 * W + cx0) * 4;
    return 0.299 * fullData[p4] + 0.587 * fullData[p4 + 1] + 0.114 * fullData[p4 + 2];
  };

  // Sample tight boundary pairs immediately outside the star contour (inside/at edge of box)
  // so nearby adjacent vertical walls (e.g. cabinet dividers) do not corrupt horizontal continuation.
  const { tpl, circleTpl, rowLx, rowRx, colTy, colBy } = entry;
  const leftVal = new Float32Array(s);
  const rightVal = new Float32Array(s);
  const topVal = new Float32Array(s);
  const botVal = new Float32Array(s);
  let bgSum = 0;
  let bgCnt = 0;

  for (let ty = 0; ty < s; ty++) {
    const gy = y0 + ty;
    const lx = x0 + rowLx[ty];
    const rx = x0 + rowRx[ty];
    leftVal[ty] = 0.5 * (lumaAt(lx, gy) + lumaAt(Math.max(0, lx - 1), gy));
    rightVal[ty] = 0.5 * (lumaAt(rx, gy) + lumaAt(Math.min(W - 1, rx + 1), gy));
  }
  for (let tx = 0; tx < s; tx++) {
    const gx = x0 + tx;
    const ty = y0 + colTy[tx];
    const by = y0 + colBy[tx];
    const tv = 0.5 * (lumaAt(gx, ty) + lumaAt(gx, Math.max(0, ty - 1)));
    const bv = 0.5 * (lumaAt(gx, by) + lumaAt(gx, Math.min(H - 1, by + 1)));
    topVal[tx] = tv;
    botVal[tx] = bv;
    bgSum += tv + bv;
    bgCnt += 2;
  }

  // Optimal small slope shift in [-3..+3]px between opposite sides (handles perspective-tilted shelves)
  let bestShiftH = 0;
  let diffH = Infinity;
  for (let sh = -3; sh <= 3; sh++) {
    let dSum = 0, dCnt = 0;
    for (let ty = 0; ty < s; ty++) {
      const ry = ty + sh;
      if (ry >= 0 && ry < s) {
        dSum += Math.abs(leftVal[ty] - rightVal[ry]);
        dCnt++;
      }
    }
    if (dCnt > 4) {
      const meanD = dSum / dCnt + Math.abs(sh) * 0.2;
      if (meanD < diffH) {
        diffH = meanD;
        bestShiftH = sh;
      }
    }
  }
  if (!Number.isFinite(diffH)) diffH = 20;

  let bestShiftV = 0;
  let diffV = Infinity;
  for (let sh = -3; sh <= 3; sh++) {
    let dSum = 0, dCnt = 0;
    for (let tx = 0; tx < s; tx++) {
      const bx = tx + sh;
      if (bx >= 0 && bx < s) {
        dSum += Math.abs(topVal[tx] - botVal[bx]);
        dCnt++;
      }
    }
    if (dCnt > 4) {
      const meanD = dSum / dCnt + Math.abs(sh) * 0.2;
      if (meanD < diffV) {
        diffV = meanD;
        bestShiftV = sh;
      }
    }
  }
  if (!Number.isFinite(diffV)) diffV = 20;

  const invH = 1 / (diffH * diffH + 9);
  const invV = 1 / (diffV * diffV + 9);
  const wH = invH / (invH + invV);
  const wV = 1 - wH;
  const bgL = bgCnt > 0 ? bgSum / bgCnt : 128;

  // Subsample stride for very large boxes (e.g., 192px) so scoring stays < 0.35ms per candidate
  const stride = s > 96 ? 2 : 1;
  const halfS = s * 0.5;
  const starR = Math.max(3, s * 0.44);
  let sumI = 0, sumI2 = 0, sumIT = 0, sumIC = 0;
  let sumD = 0, sumD2 = 0, sumDT = 0, sumDC = 0;
  let fgSum = 0, fgDirSum = 0, fgCnt = 0;
  let bgInSum = 0, bgInSum2 = 0, bgDirSum = 0, bgDirSum2 = 0, bgInCnt = 0;
  let armRawSum = 0, armDirSum = 0, armCnt = 0;
  let diagRawSum = 0, diagRawSum2 = 0, diagDirSum = 0, diagDirSum2 = 0, diagCnt = 0;
  let sampleN = 0;
  let tSum = 0, tSum2 = 0;
  let cSum = 0, cSum2 = 0;

  for (let ty = 0; ty < s; ty += stride) {
    const imgRow = (y0 + ty) * W + x0;
    const tRow = ty * s;
    const lx = rowLx[ty];
    const rx = rowRx[ty];
    const spanX = Math.max(1, rx - lx);
    const vNorm = Math.abs(ty + 0.5 - halfS) / starR;

    for (let tx = 0; tx < s; tx += stride) {
      const p4 = (imgRow + tx) * 4;
      const lum = 0.299 * fullData[p4] + 0.587 * fullData[p4 + 1] + 0.114 * fullData[p4 + 2];

      const uFrac = Math.max(0, Math.min(1, (tx - lx) / spanX));
      const lyIdx = Math.max(0, Math.min(s - 1, Math.round(ty - bestShiftH * uFrac)));
      const ryIdx = Math.max(0, Math.min(s - 1, Math.round(ty + bestShiftH * (1 - uFrac))));
      const predH = leftVal[lyIdx] * (1 - uFrac) + rightVal[ryIdx] * uFrac;

      const cty = colTy[tx];
      const cby = colBy[tx];
      const spanY = Math.max(1, cby - cty);
      const vFrac = Math.max(0, Math.min(1, (ty - cty) / spanY));
      const txIdx = Math.max(0, Math.min(s - 1, Math.round(tx - bestShiftV * vFrac)));
      const bxIdx = Math.max(0, Math.min(s - 1, Math.round(tx + bestShiftV * (1 - vFrac))));
      const predV = topVal[txIdx] * (1 - vFrac) + botVal[bxIdx] * vFrac;

      const dirRes = lum - (wH * predH + wV * predV);

      const tVal = tpl[tRow + tx];
      const cVal = circleTpl[tRow + tx];

      sumI += lum;
      sumI2 += lum * lum;
      sumIT += lum * tVal;
      sumIC += lum * cVal;

      sumD += dirRes;
      sumD2 += dirRes * dirRes;
      sumDT += dirRes * tVal;
      sumDC += dirRes * cVal;

      tSum += tVal;
      tSum2 += tVal * tVal;
      cSum += cVal;
      cSum2 += cVal * cVal;
      sampleN++;

      if (tVal > 0.55) {
        fgSum += lum;
        fgDirSum += dirRes;
        fgCnt++;
      } else if (tVal < 0.02) {
        bgInSum += lum;
        bgInSum2 += lum * lum;
        bgDirSum += dirRes;
        bgDirSum2 += dirRes * dirRes;
        bgInCnt++;
      }

      const uNorm = Math.abs(tx + 0.5 - halfS) / starR;
      if (tVal > 0.25 && Math.max(uNorm, vNorm) >= 0.26) {
        armRawSum += lum;
        armDirSum += dirRes;
        armCnt++;
      } else if (tVal < 0.02 && uNorm >= 0.22 && vNorm >= 0.22 && uNorm * uNorm + vNorm * vNorm <= 1.1) {
        diagRawSum += lum;
        diagRawSum2 += lum * lum;
        diagDirSum += dirRes;
        diagDirSum2 += dirRes * dirRes;
        diagCnt++;
      }
    }
  }

  if (sampleN < 16 || fgCnt === 0) {
    return {
      ncc: 0,
      deltaL: 0,
      confidence: 0,
      rawNcc: 0,
      dirNcc: 0,
      dirBgStd: 99,
      usedDir: false,
      hasStarArmStructure: false
    };
  }

  const meanI = sumI / sampleN;
  const meanD = sumD / sampleN;
  const meanT = tSum / sampleN;
  const meanC = cSum / sampleN;
  const varI = Math.max(0, sumI2 - sampleN * meanI * meanI);
  const varD = Math.max(0, sumD2 - sampleN * meanD * meanD);
  const varT = Math.max(0, tSum2 - sampleN * meanT * meanT);
  const varC = Math.max(0, cSum2 - sampleN * meanC * meanC);

  const denomT = Math.sqrt(varI * varT);
  const denomC = Math.sqrt(varI * varC);
  const rawNcc = denomT > 1e-3 ? (sumIT - sampleN * meanI * meanT) / denomT : 0;
  const rawNccCircle = denomC > 1e-3 ? (sumIC - sampleN * meanI * meanC) / denomC : 0;

  const denomDT = Math.sqrt(varD * varT);
  const denomDC = Math.sqrt(varD * varC);
  const dirNcc = denomDT > 1e-3 ? (sumDT - sampleN * meanD * meanT) / denomDT : 0;
  const dirNccCircle = denomDC > 1e-3 ? (sumDC - sampleN * meanD * meanC) / denomDC : 0;

  const localBg = bgInCnt > 4 ? bgInSum / bgInCnt : bgL;
  const rawBoxStd = bgInCnt > 4 ? Math.sqrt(Math.max(0, bgInSum2 / bgInCnt - localBg * localBg)) : 12;
  const rawDeltaL = fgSum / fgCnt - localBg;

  const dirBgMean = bgInCnt > 4 ? bgDirSum / bgInCnt : 0;
  const dirBgStd = bgInCnt > 4 ? Math.sqrt(Math.max(0, bgDirSum2 / bgInCnt - dirBgMean * dirBgMean)) : 12;
  const dirDeltaL = fgDirSum / fgCnt - dirBgMean;

  // 4-arm vs diagonal-pocket contrast (both raw & directional residual) ensures soft/wide stars aren't rejected as blobs
  const armRawMean = armCnt > 3 ? armRawSum / armCnt : localBg;
  const diagRawMean = diagCnt > 3 ? diagRawSum / diagCnt : localBg;
  const diagRawVar = diagCnt > 3 ? Math.max(0, diagRawSum2 / diagCnt - diagRawMean * diagRawMean) : rawBoxStd * rawBoxStd;
  const diagRawStd = Math.sqrt(diagRawVar);
  const rawArmDiagDiff = armRawMean - diagRawMean;
  const rawArmDiagSnr = rawArmDiagDiff / Math.max(2.5, diagRawStd);
  const rawHasStarArmStructure = rawDeltaL > 0
    ? rawArmDiagSnr >= 1.25 && rawArmDiagDiff >= 4.2
    : rawArmDiagSnr <= -1.25 && rawArmDiagDiff <= -4.2;

  const armMean = armCnt > 3 ? armDirSum / armCnt : dirBgMean;
  const diagMean = diagCnt > 3 ? diagDirSum / diagCnt : dirBgMean;
  const diagVar = diagCnt > 3 ? Math.max(0, diagDirSum2 / diagCnt - diagMean * diagMean) : dirBgStd * dirBgStd;
  const diagStd = Math.sqrt(diagVar);
  const armDiagDiff = armMean - diagMean;
  const armDiagSnr = armDiagDiff / Math.max(2.5, diagStd);
  const dirHasStarArmStructure = dirDeltaL > 0
    ? armDiagSnr >= 1.45 && armDiagDiff >= 5.5
    : armDiagSnr <= -1.45 && armDiagDiff <= -5.5;

  const evalConfidence = (
    cNcc: number,
    cCircle: number,
    cDelta: number,
    allowArmOverride = false,
    armOk = false,
    minSpec = 0.015
  ): number => {
    const absD = Math.abs(cDelta);
    const minDelta = allowArmOverride && armOk && cNcc >= 0.66 ? 3.5 : 4.4;
    if (absD < minDelta || cNcc < 0.25) return Math.max(0, cNcc * 0.45);
    const spec = cNcc - cCircle;
    const passesSpec =
      spec >= minSpec ||
      (spec >= -0.015 && ((allowArmOverride && armOk && cNcc >= 0.68) || cNcc >= 0.94));
    if (!passesSpec) {
      return Math.max(0, cNcc * 0.45);
    }
    const signBonus = cDelta > 0 ? 1.0 : allowArmOverride && armOk ? 0.88 : 0.76;
    const contrastDiv = allowArmOverride && armOk && cNcc >= 0.68 ? 11 : 19;
    const contrastFactor = Math.min(1, absD / contrastDiv);
    const specBonus = Math.min(1.08, 0.96 + Math.max(0, spec) * 0.6);
    return Math.max(0, Math.min(1, cNcc * (0.76 + 0.24 * contrastFactor) * signBonus * specBonus));
  };

  const rawConf = evalConfidence(rawNcc, rawNccCircle, rawDeltaL, rawHasStarArmStructure, rawHasStarArmStructure, 0.02);

  // Only allow directional continuation residual to boost confidence when background genuinely contains
  // a strong directional edge OR smooth gradient that directional prediction strips out cleanly
  // (prevents 2D oscillating textures like sin+cos from getting false directional boost).
  const eAniso = Math.max(invH, invV) / Math.min(invH, invV);
  const genuineDirStructure =
    (eAniso >= 2.2 && Math.max(diffH, diffV) >= 12 && dirBgStd < rawBoxStd * 0.72) ||
    (dirBgStd <= 4.5 && rawBoxStd >= 8.5 && dirBgStd < rawBoxStd * 0.52);

  const dirSnr = Math.abs(dirDeltaL) / Math.max(2.5, dirBgStd);
  let dirConf = 0;
  if (
    rawConf < 0.78 &&
    genuineDirStructure &&
    dirSnr >= 2.2 &&
    Math.abs(dirDeltaL) >= 6.5 &&
    dirNcc >= 0.42 &&
    (dirNcc - dirNccCircle >= 0.02 ||
      (dirNcc >= 0.92 && (dirNcc - dirNccCircle) >= -0.01) ||
      (eAniso >= 2.2 && dirNcc >= 0.72 && (dirNcc - dirNccCircle) >= -0.015 && dirHasStarArmStructure))
  ) {
    dirConf = evalConfidence(dirNcc, dirNccCircle, dirDeltaL, eAniso >= 2.2, dirHasStarArmStructure, 0.0);
  }

  const useDir = dirConf > rawConf;
  return {
    ncc: useDir ? dirNcc : rawNcc,
    deltaL: useDir ? dirDeltaL : rawDeltaL,
    confidence: Math.max(rawConf, dirConf),
    rawNcc,
    dirNcc,
    dirBgStd,
    usedDir: useDir,
    hasStarArmStructure: useDir ? dirHasStarArmStructure : rawHasStarArmStructure
  };
}

/**
 * FEATURE 1.1: Multi-Scale & Multi-Margin Coordinate Catalog + Adaptive Bottom-Right Quadrant NCC Search.
 * Automatically locates Gemini / Nano Banana / OmniFlash 1.2 sparkle watermarks across
 * all aspect ratios (9:16, 16:9, 1:1, 4:5, 3:4, 4:3, 21:9, arbitrary) and resolutions (0.5K..4K).
 */
export function detectWatermarkRegion(
  fullData: Uint8ClampedArray,
  W: number,
  H: number
): DetectedRegion {
  const minDim = Math.min(W, H);
  const maxDim = Math.max(W, H);
  const isSquare = Math.abs(W - H) / Math.max(1, maxDim) <= 0.025;
  const tplCache = new Map<number, CachedScoreTpl>();

  // Build candidate set:
  // 1) Known catalog sizes (48, 96, 44, 42) + proportional scales (0.5x..2.5x)
  //    x known corner margins (12, 16, 20, 24, 32, 64, 82, 96, 192)
  const sizeSet = new Set<number>();
  const refScale = minDim / 1024;
  for (const base of CATALOG_SIZES) {
    sizeSet.add(Math.max(16, Math.min(Math.round(minDim * 0.24), base)));
  }
  for (const base of CATALOG_SIZES) {
    for (const sc of PROPORTIONAL_SCALES) {
      const scaled = Math.round(base * sc * Math.max(0.45, Math.min(2.2, refScale)));
      if (scaled >= 16 && scaled <= minDim * 0.24 && !Array.from(sizeSet).some((v) => Math.abs(v - scaled) < 6)) {
        sizeSet.add(scaled);
      }
    }
  }
  // Also include 1:1 proportional size (0.085 * minDim) & compact social resize size (0.055 * minDim)
  for (const ratioSz of [0.085, 0.055]) {
    const leg = Math.max(16, Math.min(Math.round(minDim * 0.24), Math.round(ratioSz * minDim)));
    if (!Array.from(sizeSet).some((v) => Math.abs(v - leg) < 4)) sizeSet.add(leg);
  }

  const marginSet = new Set<number>();
  for (const m of [12, 16, 20, 24, ...CATALOG_MARGINS]) {
    if (m < minDim * 0.35) marginSet.add(m);
  }
  for (const m of CATALOG_MARGINS) {
    const propM = Math.round(m * refScale);
    if (propM >= 8 && propM < minDim * 0.35 && !Array.from(marginSet).some((v) => Math.abs(v - propM) < 6)) {
      marginSet.add(propM);
    }
  }

  interface Candidate {
    cx: number;
    cy: number;
    size: number;
    label: string;
    isDefaultSquare?: boolean;
  }
  const candidates: Candidate[] = [];

  // For 1:1 square images, add locked DEFAULT_WM (0.834, 0.831, 0.085) + tight local refinement seeds first
  const defCx = DEFAULT_WM.cx * W;
  const defCy = DEFAULT_WM.cy * H;
  const defSz = DEFAULT_WM.size * minDim;
  if (isSquare) {
    for (const szMult of [1.0, 0.92, 1.08]) {
      for (const dy of [0, -4, 4]) {
        for (const dx of [0, -4, 4]) {
          if (szMult !== 1.0 && (dx !== 0 || dy !== 0)) continue;
          candidates.push({
            cx: defCx + dx,
            cy: defCy + dy,
            size: Math.max(14, defSz * szMult),
            label: '1:1 Default proportional corner',
            isDefaultSquare: true
          });
        }
      }
    }
  } else {
    candidates.push({
      cx: defCx,
      cy: defCy,
      size: defSz,
      label: 'Proportional corner'
    });
  }

  // Catalog corner candidates (equal distance from right & bottom edges, plus center offset)
  for (const sz of sizeSet) {
    for (const m of marginSet) {
      candidates.push({
        cx: W - m - sz * 0.5,
        cy: H - m - sz * 0.5,
        size: sz,
        label: `Catalog ${sz}px @ margin ${m}px`
      });
      candidates.push({
        cx: W - m,
        cy: H - m,
        size: sz,
        label: `Catalog ${sz}px @ center-${m}px`
      });
    }
  }

  // 2) Fast coarse scan across the wider bottom-right zone (x in [0.58W, W], y in [0.58H, H])
  //    using a downsampled proxy so arbitrary crops & aspect ratios are covered in < 15ms.
  const qx0 = Math.floor(W * 0.58);
  const qy0 = Math.floor(H * 0.58);
  const qw = W - qx0;
  const qh = H - qy0;
  const proxyScale = Math.max(1, Math.ceil(Math.max(qw, qh) / 168));
  const pw = Math.max(24, Math.floor(qw / proxyScale));
  const ph = Math.max(24, Math.floor(qh / proxyScale));
  const proxyLuma = new Float32Array(pw * ph);

  for (let py = 0; py < ph; py++) {
    const sy = Math.min(H - 1, qy0 + py * proxyScale);
    const sRow = sy * W;
    const pRow = py * pw;
    for (let px = 0; px < pw; px++) {
      const sx = Math.min(W - 1, qx0 + px * proxyScale);
      const p4 = (sRow + sx) * 4;
      proxyLuma[pRow + px] = 0.299 * fullData[p4] + 0.587 * fullData[p4 + 1] + 0.114 * fullData[p4 + 2];
    }
  }

  // Scan coarse sparkle sizes in proxy space
  const coarseSizes = new Set<number>();
  for (const s of [
    24,
    36,
    48,
    64,
    88,
    120,
    160,
    Math.round(minDim * 0.055),
    Math.round(minDim * 0.085),
    Math.round(maxDim * 0.045)
  ]) {
    const ps = Math.max(8, Math.min(Math.floor(Math.min(pw, ph) * 0.55), Math.round(s / proxyScale)));
    coarseSizes.add(ps);
  }

  const coarsePeaks: Array<{ cx: number; cy: number; size: number; score: number }> = [];
  for (const ps of coarseSizes) {
    const tpl = generateSparkleTemplate(ps);
    let tSum = 0;
    for (let i = 0; i < tpl.length; i++) tSum += tpl[i];
    const tMean = tSum / tpl.length;
    let tVar = 0;
    for (let i = 0; i < tpl.length; i++) tVar += (tpl[i] - tMean) ** 2;
    const tDen = Math.sqrt(tVar) || 1;
    const step = Math.max(2, Math.floor(ps * 0.16));

    for (let y0 = 0; y0 <= ph - ps; y0 += step) {
      for (let x0 = 0; x0 <= pw - ps; x0 += step) {
        let sI = 0;
        let sI2 = 0;
        let sIT = 0;
        const n = ps * ps;
        for (let ty = 0; ty < ps; ty++) {
          const pRow = (y0 + ty) * pw + x0;
          const tRow = ty * ps;
          for (let tx = 0; tx < ps; tx++) {
            const v = proxyLuma[pRow + tx];
            sI += v;
            sI2 += v * v;
            sIT += v * tpl[tRow + tx];
          }
        }
        const mI = sI / n;
        const vI = Math.max(0, sI2 - n * mI * mI);
        const denom = Math.sqrt(vI) * tDen;
        const ncc = denom > 1e-2 ? (sIT - n * mI * tMean) / denom : 0;
        if (ncc > 0.30) {
          coarsePeaks.push({
            cx: qx0 + (x0 + ps * 0.5) * proxyScale,
            cy: qy0 + (y0 + ps * 0.5) * proxyScale,
            size: ps * proxyScale,
            score: ncc
          });
        }
      }
    }
  }

  coarsePeaks.sort((a, b) => b.score - a.score);
  for (let i = 0; i < Math.min(16, coarsePeaks.length); i++) {
    const pk = coarsePeaks[i];
    candidates.push({
      cx: pk.cx,
      cy: pk.cy,
      size: pk.size,
      label: `Quadrant search (${Math.round(pk.size)}px)`
    });
    if (i < 3) {
      for (const m of [0.85, 1.18]) {
        candidates.push({
          cx: pk.cx,
          cy: pk.cy,
          size: Math.max(16, pk.size * m),
          label: `Quadrant search (${Math.round(pk.size * m)}px)`
        });
      }
    }
  }

  // Evaluate all candidates at full resolution and keep best
  let bestCand = candidates[0];
  let bestScore: ReturnType<typeof scoreSparkleCandidate> = {
    ncc: -1,
    deltaL: 0,
    confidence: 0,
    rawNcc: -1,
    dirNcc: -1,
    dirBgStd: 99,
    usedDir: false,
    hasStarArmStructure: false
  };
  let bestRankScore = -1;

  for (const c of candidates) {
    if (c.cx < W * 0.55 || c.cy < H * 0.55) continue;
    const sc = scoreSparkleCandidate(fullData, W, H, c.cx, c.cy, c.size, tplCache);
    // Slight preference (+0.025) for locked 1:1 DEFAULT_WM when genuinely detected so stray corners don't steal it
    const rankScore = sc.confidence + (c.isDefaultSquare && sc.confidence >= 0.54 ? 0.025 : 0);
    if (rankScore > bestRankScore) {
      bestRankScore = rankScore;
      bestScore = sc;
      bestCand = c;
    }
  }

  // 3) Fine coordinate + scale refinement around best candidate (±8px X/Y, ±18% size)
  if (bestScore.confidence > 0.2) {
    let refCx = bestCand.cx;
    let refCy = bestCand.cy;
    let refSize = bestCand.size;

    for (const stepPx of [4, 2, 1]) {
      let improved = true;
      let guard = 0;
      while (improved && guard++ < 6) {
        improved = false;
        const deltas = [
          [-stepPx, 0, 0],
          [stepPx, 0, 0],
          [0, -stepPx, 0],
          [0, stepPx, 0],
          [0, 0, -stepPx * 1.5],
          [0, 0, stepPx * 1.5]
        ];
        for (const [dx, dy, ds] of deltas) {
          const nCx = refCx + dx;
          const nCy = refCy + dy;
          const nSz = Math.max(14, refSize + ds);
          const sc = scoreSparkleCandidate(fullData, W, H, nCx, nCy, nSz, tplCache);
          if (sc.confidence > bestScore.confidence + 0.002) {
            bestScore = sc;
            refCx = nCx;
            refCy = nCy;
            refSize = nSz;
            improved = true;
          }
        }
      }
    }

    bestCand = { ...bestCand, cx: refCx, cy: refCy, size: refSize };
  }

  const minDeltaReq = bestScore.hasStarArmStructure && bestScore.ncc >= 0.66 ? 3.8 : 4.8;
  let detected = bestScore.confidence >= DETECTION_CONFIDENCE_THRESHOLD && Math.abs(bestScore.deltaL) >= minDeltaReq;
  if (detected && (bestScore.usedDir ? bestScore.dirNcc : bestScore.rawNcc) < 0.82) {
    // Verify candidate is an isolated corner watermark rather than a repeating background texture/grid
    const s = Math.max(16, Math.round(bestCand.size));
    const rx0 = Math.max(0, Math.round(bestCand.cx - s * 1.3));
    const ry0 = Math.max(0, Math.round(bestCand.cy - s * 1.3));
    const rx1 = Math.min(W, Math.round(bestCand.cx + s * 1.3));
    const ry1 = Math.min(H, Math.round(bestCand.cy + s * 1.3));
    let bSum = 0;
    let bSum2 = 0;
    let bCnt = 0;
    const innerR = s * 0.55;
    for (let y = ry0; y < ry1; y += 2) {
      const row = y * W;
      for (let x = rx0; x < rx1; x += 2) {
        if (Math.hypot(x - bestCand.cx, y - bestCand.cy) <= innerR) continue;
        const p4 = (row + x) * 4;
        const lum = 0.299 * fullData[p4] + 0.587 * fullData[p4 + 1] + 0.114 * fullData[p4 + 2];
        bSum += lum;
        bSum2 += lum * lum;
        bCnt++;
      }
    }
    const bgMean = bCnt > 0 ? bSum / bCnt : 128;
    const rawBgStd = bCnt > 1 ? Math.sqrt(Math.max(0, bSum2 / bCnt - bgMean * bgMean)) : 0;
    const effBgStd = bestScore.usedDir ? Math.min(rawBgStd, bestScore.dirBgStd * 1.15) : rawBgStd;

    let maxNeighborNcc = 0;
    const offsets: Array<[number, number]> = [
      [-s * 0.75, 0],
      [-s * 0.95, 0],
      [-s * 1.25, 0],
      [0, -s * 0.75],
      [0, -s * 0.95],
      [0, -s * 1.25],
      [-s * 0.75, -s * 0.75],
      [-s * 0.95, -s * 0.95]
    ];
    for (const [ox, oy] of offsets) {
      const scN = scoreSparkleCandidate(fullData, W, H, bestCand.cx + ox, bestCand.cy + oy, bestCand.size, tplCache);
      if (scN.ncc > maxNeighborNcc) maxNeighborNcc = scN.ncc;
    }

    const repeatsNearby = maxNeighborNcc >= bestScore.ncc * 0.85;
    const lowSnr = Math.abs(bestScore.deltaL) < Math.max(14, effBgStd * 2.65);
    const weakIsolatedClutter =
      !repeatsNearby &&
      effBgStd > 10 &&
      Math.abs(bestScore.deltaL) < effBgStd * 1.15 &&
      bestScore.ncc < 0.70 &&
      !bestScore.hasStarArmStructure;
    if ((repeatsNearby && lowSnr) || weakIsolatedClutter) {
      detected = false;
      bestScore = { ...bestScore, confidence: Math.min(bestScore.confidence, 0.35) };
    }
  }

  return buildRegionFromBox(W, H, bestCand.cx, bestCand.cy, bestCand.size, REGION_PADDING, {
    confidence: bestScore.confidence,
    ncc: bestScore.ncc,
    deltaL: bestScore.deltaL,
    detected,
    sourceLabel: detected ? bestCand.label : 'No watermark detected'
  });
}

/**
 * Fast sliding-histogram local median luminance filter on a sub-rectangle.
 */
export function computeLocalMedianLuma(
  luma: Uint8Array,
  winW: number,
  sx: number,
  sy: number,
  sw: number,
  sh: number,
  radius: number
): Uint8Array {
  const out = new Uint8Array(sw * sh);
  const hist = new Int32Array(256);

  for (let ry = 0; ry < sh; ry++) {
    const gy = sy + ry;
    const yMin = Math.max(sy, gy - radius);
    const yMax = Math.min(sy + sh - 1, gy + radius);
    hist.fill(0);
    let count = 0;

    const xInitMax = Math.min(sx + sw - 1, sx + radius);
    for (let yy = yMin; yy <= yMax; yy++) {
      const rowOff = yy * winW;
      for (let xx = sx; xx <= xInitMax; xx++) {
        hist[luma[rowOff + xx]]++;
        count++;
      }
    }

    for (let rx = 0; rx < sw; rx++) {
      if (rx > 0) {
        const oldX = sx + rx - 1 - radius;
        const newX = sx + rx + radius;
        if (oldX >= sx) {
          for (let yy = yMin; yy <= yMax; yy++) {
            hist[luma[yy * winW + oldX]]--;
            count--;
          }
        }
        if (newX < sx + sw) {
          for (let yy = yMin; yy <= yMax; yy++) {
            hist[luma[yy * winW + newX]]++;
            count++;
          }
        }
      }

      const target = count >> 1;
      let acc = 0;
      let med = 0;
      for (let b = 0; b < 256; b++) {
        acc += hist[b];
        if (acc > target) {
          med = b;
          break;
        }
      }
      out[ry * sw + rx] = med;
    }
  }
  return out;
}

export function dilateMask(mask: Uint8Array, width: number, height: number, radiusPx: number): Uint8Array {
  const r = Math.max(0, Math.round(radiusPx));
  if (r === 0) return new Uint8Array(mask);

  const offsets: number[] = [];
  const r2 = r * r;
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      if (dx * dx + dy * dy <= r2) {
        offsets.push(dx, dy);
      }
    }
  }

  const out = new Uint8Array(width * height);
  const offLen = offsets.length;
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      if (mask[rowOff + x] === 0) continue;
      for (let k = 0; k < offLen; k += 2) {
        const nx = x + offsets[k];
        const ny = y + offsets[k + 1];
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
          out[ny * width + nx] = 1;
        }
      }
    }
  }
  return out;
}

/**
 * Computes structure-aware harmonic RGB + Luma inward interpolation inside `mask`
 * over a local sub-rectangle `[bx0..bx0+bw, by0..by0+bh]`, fixing clean exterior (`mask === 0`) pixels.
 * Automatically switches to anisotropic edge-preserving weights when exterior boundary pairs show
 * strong horizontal or vertical structure (e.g. crisp shelf edges), while remaining isotropic on smooth/bokeh scenes.
 */
export function computeHarmonicBackground(
  data: Uint8ClampedArray,
  winW: number,
  winH: number,
  mask: Uint8Array,
  bx0: number,
  by0: number,
  bw: number,
  bh: number,
  iterations = 52
): {
  r: Float32Array;
  g: Float32Array;
  b: Float32Array;
  l: Float32Array;
  dirMode: 'iso' | 'horz' | 'vert';
  aniso: number;
  bestEdgeDiff: number;
} {
  const x0 = Math.max(0, bx0);
  const y0 = Math.max(0, by0);
  const x1 = Math.min(winW, bx0 + bw);
  const y1 = Math.min(winH, by0 + bh);
  const sw = Math.max(1, x1 - x0);
  const sh = Math.max(1, y1 - y0);
  const n = sw * sh;

  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  const l = new Float32Array(n);
  const isMasked = new Uint8Array(n);

  let ringR = 0, ringG = 0, ringB = 0, ringCnt = 0;
  for (let py = 0; py < sh; py++) {
    const gy = y0 + py;
    const gRow = gy * winW;
    const sRow = py * sw;
    for (let px = 0; px < sw; px++) {
      const gx = x0 + px;
      const gi = gRow + gx;
      const si = sRow + px;
      const p4 = gi * 4;
      if (mask[gi]) {
        isMasked[si] = 1;
      } else {
        r[si] = data[p4];
        g[si] = data[p4 + 1];
        b[si] = data[p4 + 2];
        l[si] = 0.299 * r[si] + 0.587 * g[si] + 0.114 * b[si];
        const adj =
          (gx > 0 && mask[gi - 1]) ||
          (gx < winW - 1 && mask[gi + 1]) ||
          (gy > 0 && mask[gi - winW]) ||
          (gy < winH - 1 && mask[gi + winW]);
        if (adj) {
          ringR += r[si];
          ringG += g[si];
          ringB += b[si];
          ringCnt++;
        }
      }
    }
  }

  const initR = ringCnt > 0 ? ringR / ringCnt : 128;
  const initG = ringCnt > 0 ? ringG / ringCnt : 128;
  const initB = ringCnt > 0 ? ringB / ringCnt : 128;
  const initL = 0.299 * initR + 0.587 * initG + 0.114 * initB;

  // Measure opposite clean boundary consistency across rows (with small slope tolerance for slanted shelves)
  // vs columns (vert). Subpixel bilinear sampling handles perspective tilt cleanly without blur.
  const rowLx = new Int16Array(sh).fill(-1);
  const rowRx = new Int16Array(sh).fill(-1);
  for (let py = 0; py < sh; py++) {
    const sRow = py * sw;
    let minM = sw, maxM = -1;
    for (let px = 0; px < sw; px++) {
      if (isMasked[sRow + px]) {
        if (px < minM) minM = px;
        if (px > maxM) maxM = px;
      }
    }
    if (maxM >= minM && minM > 0 && maxM < sw - 1) {
      let lx = minM - 1;
      while (lx > 0 && isMasked[sRow + lx]) lx--;
      let rx = maxM + 1;
      while (rx < sw - 1 && isMasked[sRow + rx]) rx++;
      if (!isMasked[sRow + lx] && !isMasked[sRow + rx]) {
        rowLx[py] = lx;
        rowRx[py] = rx;
      }
    }
  }

  const colTy = new Int16Array(sw).fill(-1);
  const colBy = new Int16Array(sw).fill(-1);
  for (let px = 0; px < sw; px++) {
    let minM = sh, maxM = -1;
    for (let py = 0; py < sh; py++) {
      if (isMasked[py * sw + px]) {
        if (py < minM) minM = py;
        if (py > maxM) maxM = py;
      }
    }
    if (maxM >= minM && minM > 0 && maxM < sh - 1) {
      let ty = minM - 1;
      while (ty > 0 && isMasked[ty * sw + px]) ty--;
      let by = maxM + 1;
      while (by < sh - 1 && isMasked[by * sw + px]) by++;
      if (!isMasked[ty * sw + px] && !isMasked[by * sw + px]) {
        colTy[px] = ty;
        colBy[px] = by;
      }
    }
  }

  const sampleSubY = (arr: Float32Array, px: number, yf: number, sharpPreserve = false): number => {
    const yc = yf < 0 ? 0 : yf > sh - 1 ? sh - 1 : yf;
    const yLo = Math.floor(yc);
    const yHi = Math.min(sh - 1, yLo + 1);
    const mLo = isMasked[yLo * sw + px];
    const mHi = isMasked[yHi * sw + px];
    if (mLo && !mHi) return arr[yHi * sw + px];
    if (mHi && !mLo) return arr[yLo * sw + px];
    const vLo = arr[yLo * sw + px];
    const vHi = arr[yHi * sw + px];
    const f = yc - yLo;
    if (sharpPreserve && Math.abs(vHi - vLo) > 14) {
      return f < 0.5 ? vLo : vHi;
    }
    return vLo * (1 - f) + vHi * f;
  };
  const sampleSubX = (arr: Float32Array, xf: number, py: number, sharpPreserve = false): number => {
    const xc = xf < 0 ? 0 : xf > sw - 1 ? sw - 1 : xf;
    const xLo = Math.floor(xc);
    const xHi = Math.min(sw - 1, xLo + 1);
    const mLo = isMasked[py * sw + xLo];
    const mHi = isMasked[py * sw + xHi];
    if (mLo && !mHi) return arr[py * sw + xHi];
    if (mHi && !mLo) return arr[py * sw + xLo];
    const vLo = arr[py * sw + xLo];
    const vHi = arr[py * sw + xHi];
    const f = xc - xLo;
    if (sharpPreserve && Math.abs(vHi - vLo) > 14) {
      return f < 0.5 ? vLo : vHi;
    }
    return vLo * (1 - f) + vHi * f;
  };

  const evalSlopeMetricsH = (m: number): { mean: number; rmse: number; count: number } => {
    let sumAbs = 0;
    let sumSq = 0;
    let count = 0;
    for (let py = 0; py < sh; py++) {
      const lx = rowLx[py];
      const rx0 = rowRx[py];
      if (lx < 0 || rx0 <= lx) continue;
      let rx = rx0;
      const ryTest = Math.round(py + m * (rx - lx));
      if (ryTest < 0 || ryTest >= sh) continue;
      while (rx < sw - 1 && isMasked[ryTest * sw + rx]) rx++;
      const ryf = py + m * (rx - lx);
      const ry = Math.round(ryf);
      if (ry < 0 || ry >= sh || isMasked[ry * sw + rx]) continue;
      const d = Math.abs(l[py * sw + lx] - sampleSubY(l, rx, ryf));
      sumAbs += d;
      sumSq += d * d;
      count++;
    }
    if (count <= 3) return { mean: 99, rmse: 99, count: 0 };
    return { mean: sumAbs / count, rmse: Math.sqrt(sumSq / count), count };
  };

  let bestSlopeH = 0;
  const flatMetricsH = evalSlopeMetricsH(0);
  const flatDiffH = flatMetricsH.count > 3 ? flatMetricsH.mean : 20;
  const flatRmseH = flatMetricsH.count > 3 ? flatMetricsH.rmse : 20;
  let avgDiffH = flatDiffH;
  let bestRmseH = flatRmseH;
  let bestScoreH = flatRmseH;

  if (flatDiffH >= 4.5) {
    for (let step = -7; step <= 7; step++) {
      if (step === 0) continue;
      const m = step * 0.02;
      const met = evalSlopeMetricsH(m);
      const score = met.rmse + Math.abs(m) * 8;
      if (score < bestScoreH && met.rmse + 1.2 < flatRmseH && met.rmse < flatRmseH * 0.65 && met.rmse <= 5.5) {
        bestScoreH = score;
        avgDiffH = met.mean;
        bestRmseH = met.rmse;
        bestSlopeH = m;
      }
    }
    if (bestSlopeH !== 0) {
      const centerM = bestSlopeH;
      for (let fine = -3; fine <= 3; fine++) {
        if (fine === 0) continue;
        const m = centerM + fine * 0.005;
        const met = evalSlopeMetricsH(m);
        const score = met.rmse + Math.abs(m) * 8;
        if (score < bestScoreH && met.rmse + 1.2 < flatRmseH && met.rmse < flatRmseH * 0.65 && met.rmse <= 5.5) {
          bestScoreH = score;
          avgDiffH = met.mean;
          bestRmseH = met.rmse;
          bestSlopeH = m;
        }
      }
    }
  }

  const evalSlopeMetricsV = (m: number): { mean: number; rmse: number; count: number } => {
    let sumAbs = 0;
    let sumSq = 0;
    let count = 0;
    for (let px = 0; px < sw; px++) {
      const ty = colTy[px];
      const by0 = colBy[px];
      if (ty < 0 || by0 <= ty) continue;
      let by = by0;
      const bxTest = Math.round(px + m * (by - ty));
      if (bxTest < 0 || bxTest >= sw) continue;
      while (by < sh - 1 && isMasked[by * sw + bxTest]) by++;
      const bxf = px + m * (by - ty);
      const bx = Math.round(bxf);
      if (bx < 0 || bx >= sw || isMasked[by * sw + bx]) continue;
      const d = Math.abs(l[ty * sw + px] - sampleSubX(l, bxf, by));
      sumAbs += d;
      sumSq += d * d;
      count++;
    }
    if (count <= 3) return { mean: 99, rmse: 99, count: 0 };
    return { mean: sumAbs / count, rmse: Math.sqrt(sumSq / count), count };
  };

  let bestSlopeV = 0;
  const flatMetricsV = evalSlopeMetricsV(0);
  const flatDiffV = flatMetricsV.count > 3 ? flatMetricsV.mean : 20;
  const flatRmseV = flatMetricsV.count > 3 ? flatMetricsV.rmse : 20;
  let avgDiffV = flatDiffV;
  let bestRmseV = flatRmseV;
  let bestScoreV = flatRmseV;

  if (flatDiffV >= 4.5) {
    for (let step = -7; step <= 7; step++) {
      if (step === 0) continue;
      const m = step * 0.02;
      const met = evalSlopeMetricsV(m);
      const score = met.rmse + Math.abs(m) * 8;
      if (score < bestScoreV && met.rmse + 1.2 < flatRmseV && met.rmse < flatRmseV * 0.65 && met.rmse <= 5.5) {
        bestScoreV = score;
        avgDiffV = met.mean;
        bestRmseV = met.rmse;
        bestSlopeV = m;
      }
    }
    if (bestSlopeV !== 0) {
      const centerM = bestSlopeV;
      for (let fine = -3; fine <= 3; fine++) {
        if (fine === 0) continue;
        const m = centerM + fine * 0.005;
        const met = evalSlopeMetricsV(m);
        const score = met.rmse + Math.abs(m) * 8;
        if (score < bestScoreV && met.rmse + 1.2 < flatRmseV && met.rmse < flatRmseV * 0.65 && met.rmse <= 5.5) {
          bestScoreV = score;
          avgDiffV = met.mean;
          bestRmseV = met.rmse;
          bestSlopeV = m;
        }
      }
    }
  }

  const eH = avgDiffH * avgDiffH + 16;
  const eV = avgDiffV * avgDiffV + 16;
  const aniso = Math.max(eV / eH, eH / eV);

  let wH = 0.25;
  let wV = 0.25;
  let dirMode: 'iso' | 'horz' | 'vert' = 'iso';
  if (aniso >= 4.5 && Math.max(avgDiffH, avgDiffV) >= 16) {
    if (eV > eH && avgDiffH <= 7.0 && bestRmseH <= 8.5) {
      dirMode = 'horz';
      wH = 0.494;
      wV = 0.006;
    } else if (eH > eV && avgDiffV <= 7.0 && bestRmseV <= 8.5) {
      dirMode = 'vert';
      wH = 0.006;
      wV = 0.494;
    }
  }

  // Snapshot clean exterior boundary before overwriting interior pixels so tilted rays only sample real clean pixels
  const cleanR = dirMode === 'iso' ? r : new Float32Array(r);
  const cleanG = dirMode === 'iso' ? g : new Float32Array(g);
  const cleanB = dirMode === 'iso' ? b : new Float32Array(b);

  const interiorIndices: number[] = [];
  for (let py = 0; py < sh; py++) {
    const sRow = py * sw;
    for (let px = 0; px < sw; px++) {
      const si = sRow + px;
      if (isMasked[si]) {
        if (dirMode === 'horz') {
          let lx = px - 1;
          while (lx > 0 && isMasked[Math.max(0, Math.min(sh - 1, Math.round(py + bestSlopeH * (lx - px)))) * sw + lx]) {
            lx--;
          }
          let rx = px + 1;
          while (rx < sw - 1 && isMasked[Math.max(0, Math.min(sh - 1, Math.round(py + bestSlopeH * (rx - px)))) * sw + rx]) {
            rx++;
          }
          const lyf = py + bestSlopeH * (lx - px);
          const ryf = py + bestSlopeH * (rx - px);
          const ly = Math.max(0, Math.min(sh - 1, Math.round(lyf)));
          const ry = Math.max(0, Math.min(sh - 1, Math.round(ryf)));
          if (!isMasked[ly * sw + lx] && !isMasked[ry * sw + rx]) {
            const t = (px - lx) / Math.max(1, rx - lx);
            if (Math.abs(bestSlopeH) > 0.001) {
              const l0 = l[ly * sw + lx];
              const r0 = l[ry * sw + rx];
              let useLy = ly;
              let useRy = ry;
              let bestPairD = Math.abs(l0 - r0);
              if (bestPairD > 10) {
                for (let oy = -1; oy <= 1; oy++) {
                  const nry = ry + oy;
                  if (nry >= 0 && nry < sh && !isMasked[nry * sw + rx]) {
                    const d = Math.abs(l0 - l[nry * sw + rx]);
                    if (d + 12 < bestPairD) {
                      bestPairD = d;
                      useRy = nry;
                    }
                  }
                }
                for (let oy = -1; oy <= 1; oy++) {
                  const nly = ly + oy;
                  if (nly >= 0 && nly < sh && !isMasked[nly * sw + lx]) {
                    const d = Math.abs(l[nly * sw + lx] - l[useRy * sw + rx]);
                    if (d + 12 < bestPairD) {
                      bestPairD = d;
                      useLy = nly;
                    }
                  }
                }
              }
              const lIdx = useLy * sw + lx;
              const rIdx = useRy * sw + rx;
              r[si] = cleanR[lIdx] * (1 - t) + cleanR[rIdx] * t;
              g[si] = cleanG[lIdx] * (1 - t) + cleanG[rIdx] * t;
              b[si] = cleanB[lIdx] * (1 - t) + cleanB[rIdx] * t;
            } else {
              r[si] = sampleSubY(cleanR, lx, lyf, true) * (1 - t) + sampleSubY(cleanR, rx, ryf, true) * t;
              g[si] = sampleSubY(cleanG, lx, lyf, true) * (1 - t) + sampleSubY(cleanG, rx, ryf, true) * t;
              b[si] = sampleSubY(cleanB, lx, lyf, true) * (1 - t) + sampleSubY(cleanB, rx, ryf, true) * t;
            }
            l[si] = 0.299 * r[si] + 0.587 * g[si] + 0.114 * b[si];
          } else {
            r[si] = initR; g[si] = initG; b[si] = initB; l[si] = initL;
          }
        } else if (dirMode === 'vert') {
          let ty = py - 1;
          while (ty > 0 && isMasked[ty * sw + Math.max(0, Math.min(sw - 1, Math.round(px + bestSlopeV * (ty - py))))]) {
            ty--;
          }
          let by = py + 1;
          while (by < sh - 1 && isMasked[by * sw + Math.max(0, Math.min(sw - 1, Math.round(px + bestSlopeV * (by - py))))]) {
            by++;
          }
          const txf = px + bestSlopeV * (ty - py);
          const bxf = px + bestSlopeV * (by - py);
          const tx = Math.max(0, Math.min(sw - 1, Math.round(txf)));
          const bx = Math.max(0, Math.min(sw - 1, Math.round(bxf)));
          if (!isMasked[ty * sw + tx] && !isMasked[by * sw + bx]) {
            const t = (py - ty) / Math.max(1, by - ty);
            if (Math.abs(bestSlopeV) > 0.001) {
              const t0 = l[ty * sw + tx];
              const b0 = l[by * sw + bx];
              let useTx = tx;
              let useBx = bx;
              let bestPairD = Math.abs(t0 - b0);
              if (bestPairD > 10) {
                for (let ox = -1; ox <= 1; ox++) {
                  const nbx = bx + ox;
                  if (nbx >= 0 && nbx < sw && !isMasked[by * sw + nbx]) {
                    const d = Math.abs(t0 - l[by * sw + nbx]);
                    if (d + 12 < bestPairD) {
                      bestPairD = d;
                      useBx = nbx;
                    }
                  }
                }
              }
              const tIdx = ty * sw + useTx;
              const bIdx = by * sw + useBx;
              r[si] = cleanR[tIdx] * (1 - t) + cleanR[bIdx] * t;
              g[si] = cleanG[tIdx] * (1 - t) + cleanG[bIdx] * t;
              b[si] = cleanB[tIdx] * (1 - t) + cleanB[bIdx] * t;
            } else {
              r[si] = sampleSubX(cleanR, txf, ty, true) * (1 - t) + sampleSubX(cleanR, bxf, by, true) * t;
              g[si] = sampleSubX(cleanG, txf, ty, true) * (1 - t) + sampleSubX(cleanG, bxf, by, true) * t;
              b[si] = sampleSubX(cleanB, txf, ty, true) * (1 - t) + sampleSubX(cleanB, bxf, by, true) * t;
            }
            l[si] = 0.299 * r[si] + 0.587 * g[si] + 0.114 * b[si];
          } else {
            r[si] = initR; g[si] = initG; b[si] = initB; l[si] = initL;
          }
        } else {
          r[si] = initR;
          g[si] = initG;
          b[si] = initB;
          l[si] = initL;
        }
        if (px > 0 && px < sw - 1 && py > 0 && py < sh - 1) {
          interiorIndices.push(si);
        }
      }
    }
  }

  const bestEdgeDiff = dirMode === 'horz' ? avgDiffH : dirMode === 'vert' ? avgDiffV : Math.min(avgDiffH, avgDiffV);
  if (interiorIndices.length === 0) return { r, g, b, l, dirMode, aniso, bestEdgeDiff };
  const order = new Int32Array(interiorIndices);

  if (dirMode === 'iso') {
    for (let it = 0; it < iterations; it++) {
      const w = it < iterations - 8 ? 1.72 : 1.0;
      const wq = w * 0.25;
      const omw = 1 - w;
      for (let k = 0; k < order.length; k++) {
        const i = order[k];
        r[i] = r[i] * omw + (r[i - 1] + r[i + 1] + r[i - sw] + r[i + sw]) * wq;
        g[i] = g[i] * omw + (g[i - 1] + g[i + 1] + g[i - sw] + g[i + sw]) * wq;
        b[i] = b[i] * omw + (b[i - 1] + b[i + 1] + b[i - sw] + b[i + sw]) * wq;
      }
    }
  } else {
    // When surface is slanted (|slope| > 0.015), subpixel ray interpolation already preserves the exact angle;
    // run only 4 gentle isotropic-free tangent smoothing steps so crisp tilted bevels never blur vertically.
    const activeSlope = dirMode === 'horz' ? Math.abs(bestSlopeH) : Math.abs(bestSlopeV);
    const iters = activeSlope > 0.015 ? 4 : Math.min(iterations, 24);
    const stepStop = new Uint8Array(order.length);
    for (let k = 0; k < order.length; k++) {
      const i = order[k];
      if (dirMode === 'horz') {
        if (Math.abs(l[i] - l[i - sw]) > 6 || Math.abs(l[i] - l[i + sw]) > 6) stepStop[k] = 1;
      } else {
        if (Math.abs(l[i] - l[i - 1]) > 6 || Math.abs(l[i] - l[i + 1]) > 6) stepStop[k] = 1;
      }
    }
    for (let it = 0; it < iters; it++) {
      const w = activeSlope > 0.015 ? 0.45 : it < iters - 6 ? 1.2 : 1.0;
      const omw = 1 - w;
      for (let k = 0; k < order.length; k++) {
        const i = order[k];
        if (stepStop[k] || activeSlope > 0.015) {
          if (dirMode === 'horz') {
            if (activeSlope > 0.015 && Math.abs(l[i] - l[i - 1]) + Math.abs(l[i] - l[i + 1]) > 14) continue;
            r[i] = r[i] * omw + 0.5 * w * (r[i - 1] + r[i + 1]);
            g[i] = g[i] * omw + 0.5 * w * (g[i - 1] + g[i + 1]);
            b[i] = b[i] * omw + 0.5 * w * (b[i - 1] + b[i + 1]);
          } else {
            if (activeSlope > 0.015 && Math.abs(l[i] - l[i - sw]) + Math.abs(l[i] - l[i + sw]) > 14) continue;
            r[i] = r[i] * omw + 0.5 * w * (r[i - sw] + r[i + sw]);
            g[i] = g[i] * omw + 0.5 * w * (g[i - sw] + g[i + sw]);
            b[i] = b[i] * omw + 0.5 * w * (b[i - sw] + b[i + sw]);
          }
        } else {
          const wHw = w * wH;
          const wVw = w * wV;
          r[i] = r[i] * omw + (r[i - 1] + r[i + 1]) * wHw + (r[i - sw] + r[i + sw]) * wVw;
          g[i] = g[i] * omw + (g[i - 1] + g[i + 1]) * wHw + (g[i - sw] + g[i + sw]) * wVw;
          b[i] = b[i] * omw + (b[i - 1] + b[i + 1]) * wHw + (b[i - sw] + b[i + sw]) * wVw;
        }
      }
    }
  }

  for (let k = 0; k < order.length; k++) {
    const i = order[k];
    l[i] = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
  }

  return { r, g, b, l, dirMode, aniso, bestEdgeDiff };
}

function isBlurryMultiEdgeHarmonic(
  data: Uint8ClampedArray,
  winW: number,
  winH: number,
  mask: Uint8Array,
  bx0: number,
  by0: number,
  bw: number,
  bh: number,
  dirMode: 'iso' | 'horz' | 'vert'
): boolean {
  if (dirMode !== 'iso') return false;
  const xStart = Math.max(2, bx0 + 2);
  const xEnd = Math.min(winW - 2, bx0 + bw - 2);
  const yStart = Math.max(2, by0 + 2);
  const yEnd = Math.min(winH - 2, by0 + bh - 2);
  const lum = (idx: number) => {
    const p4 = idx * 4;
    return 0.299 * data[p4] + 0.587 * data[p4 + 1] + 0.114 * data[p4 + 2];
  };
  const extLums: number[] = [];
  const extSteps: number[] = [];
  for (let gy = yStart; gy < yEnd; gy++) {
    const row = gy * winW;
    for (let gx = xStart; gx < xEnd; gx++) {
      const gi = row + gx;
      if (mask[gi]) continue;
      const near =
        mask[gi - 1] || mask[gi + 1] || mask[gi - winW] || mask[gi + winW] ||
        mask[gi - 2] || mask[gi + 2] || mask[gi - 2 * winW] || mask[gi + 2 * winW];
      if (!near) continue;
      const v = lum(gi);
      extLums.push(v);
      let maxS = 0;
      if (!mask[gi - 2]) maxS = Math.max(maxS, Math.abs(v - lum(gi - 2)));
      if (!mask[gi + 2]) maxS = Math.max(maxS, Math.abs(v - lum(gi + 2)));
      if (!mask[gi - 2 * winW]) maxS = Math.max(maxS, Math.abs(v - lum(gi - 2 * winW)));
      if (!mask[gi + 2 * winW]) maxS = Math.max(maxS, Math.abs(v - lum(gi + 2 * winW)));
      extSteps.push(maxS);
    }
  }
  const n = extLums.length;
  if (n < 16) return false;
  extLums.sort((a, b) => a - b);
  extSteps.sort((a, b) => a - b);
  const range90 = extLums[Math.floor(n * 0.95)] - extLums[Math.floor(n * 0.05)];
  const step90 = extSteps[Math.floor(n * 0.9)];
  const maxStep = extSteps[n - 1];
  return range90 >= 55 && step90 >= 14 && maxStep >= 24;
}

function estimateMatchedScanlineOpacity(
  luma: Uint8Array,
  winW: number,
  winH: number,
  cx: number,
  cy: number,
  boxS: number,
  power: number,
  ratio: number,
  isLightLogo: boolean
): number | null {
  const s = Math.max(12, Math.round(boxS));
  const tpl = generateSparkleTemplate(s, power, ratio);
  const x0 = Math.round(cx - s * 0.5);
  const y0 = Math.round(cy - s * 0.5);
  const opacEsts: number[] = [];

  for (let ty = 0; ty < s; ty++) {
    const gy = y0 + ty;
    if (gy < 0 || gy >= winH) continue;
    let minTx = s, maxTx = -1;
    const tRow = ty * s;
    for (let tx = 0; tx < s; tx++) {
      if (tpl[tRow + tx] > 0.03) {
        if (tx < minTx) minTx = tx;
        if (tx > maxTx) maxTx = tx;
      }
    }
    if (maxTx < minTx) continue;
    const lx = x0 + minTx - 3;
    const rx = x0 + maxTx + 3;
    if (lx < 0 || rx >= winW) continue;
    const gRow = gy * winW;
    const lL = luma[gRow + lx];
    const rL = luma[gRow + rx];
    if (Math.abs(lL - rL) <= 20) {
      const bg = 0.5 * (lL + rL);
      const denom = isLightLogo ? Math.max(24, 255 - bg) : Math.max(24, bg - 16);
      for (let tx = minTx; tx <= maxTx; tx++) {
        const tv = tpl[tRow + tx];
        if (tv >= 0.7) {
          const gx = x0 + tx;
          if (gx < 0 || gx >= winW) continue;
          const cL = luma[gRow + gx];
          const rawA = isLightLogo ? (cL - bg) / denom : (bg - cL) / denom;
          const est = rawA / tv;
          if (est > 0.05 && est < 1.1) opacEsts.push(est);
        }
      }
    }
  }

  for (let tx = 0; tx < s; tx++) {
    const gx = x0 + tx;
    if (gx < 0 || gx >= winW) continue;
    let minTy = s, maxTy = -1;
    for (let ty = 0; ty < s; ty++) {
      if (tpl[ty * s + tx] > 0.03) {
        if (ty < minTy) minTy = ty;
        if (ty > maxTy) maxTy = ty;
      }
    }
    if (maxTy < minTy) continue;
    const tyB = y0 + minTy - 3;
    const byB = y0 + maxTy + 3;
    if (tyB < 0 || byB >= winH) continue;
    const tL = luma[tyB * winW + gx];
    const bL = luma[byB * winW + gx];
    if (Math.abs(tL - bL) <= 20) {
      const bg = 0.5 * (tL + bL);
      const denom = isLightLogo ? Math.max(24, 255 - bg) : Math.max(24, bg - 16);
      for (let ty = minTy; ty <= maxTy; ty++) {
        const tv = tpl[ty * s + tx];
        if (tv >= 0.7) {
          const gy = y0 + ty;
          if (gy < 0 || gy >= winH) continue;
          const cL = luma[gy * winW + gx];
          const rawA = isLightLogo ? (cL - bg) / denom : (bg - cL) / denom;
          const est = rawA / tv;
          if (est > 0.05 && est < 1.1) opacEsts.push(est);
        }
      }
    }
  }

  if (opacEsts.length < 16) return null;
  opacEsts.sort((a, b) => a - b);
  return Math.max(0.18, Math.min(0.92, opacEsts[Math.floor(opacEsts.length * 0.5)]));
}

/**
 * Builds both the continuous 4-point sparkle alpha map (for Reverse Alpha Blending)
 * and the binary dilated mask (for micro-inpainting, harmonic residual neutralization, and preview).
 */
export function buildSparkleAlphaAndMask(
  data: Uint8ClampedArray,
  winW: number,
  winH: number,
  region: DetectedRegion,
  maskGrow = DEFAULT_MASK_GROW
): { alphaMap: Float32Array; binaryMask: Uint8Array; logoColor: [number, number, number]; peakOpacity: number } {
  const total = winW * winH;
  const luma = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    const p4 = i * 4;
    luma[i] = Math.round(0.299 * data[p4] + 0.587 * data[p4 + 1] + 0.114 * data[p4 + 2]);
  }

  const starR = Math.max(4, region.starRadius);
  const localCx = region.centerX - region.winX;
  const localCy = region.centerY - region.winY;

  // Ensure scan sub-box reaches at least 1.55 * starR from center so thin star tips are never clipped
  const halfSpan = Math.max(Math.ceil(region.w * 0.5), Math.ceil(starR * 1.55));
  const sx = Math.max(0, Math.floor(localCx - halfSpan));
  const sy = Math.max(0, Math.floor(localCy - halfSpan));
  const sx2 = Math.min(winW, Math.ceil(localCx + halfSpan));
  const sy2 = Math.min(winH, Math.ceil(localCy + halfSpan));
  const sw = Math.max(1, sx2 - sx);
  const sh = Math.max(1, sy2 - sy);

  const medianRadius = Math.max(4, Math.min(7, Math.round(starR * 0.14)));
  const medianSub = computeLocalMedianLuma(luma, winW, sx, sy, sw, sh, medianRadius);

  // 1) Collect clean outer-annulus statistics across the 3x window (1.22*starR .. 1.85*starR)
  //    using Median + MAD outlier rejection so an adjacent object (e.g. a bright nut or edge in one corner)
  //    cannot inflate background luminance or crash texTrust.
  const annInner = starR * 1.22;
  const annOuter = starR * 1.88;
  const annLumHist = new Int32Array(256);
  let annCount = 0;

  for (let gy = 0; gy < winH; gy++) {
    const offY = gy + 0.5 - localCy;
    if (Math.abs(offY) > annOuter) continue;
    const row = gy * winW;
    for (let gx = 0; gx < winW; gx++) {
      const offX = gx + 0.5 - localCx;
      const dist = Math.hypot(offX, offY);
      if (dist > annInner && dist <= annOuter) {
        annLumHist[luma[row + gx]]++;
        annCount++;
      }
    }
  }

  let ringMedL = 128;
  let ringMad = 6;
  if (annCount > 8) {
    let acc = 0;
    const target = annCount >> 1;
    for (let v = 0; v < 256; v++) {
      acc += annLumHist[v];
      if (acc > target) {
        ringMedL = v;
        break;
      }
    }
    const devHist = new Int32Array(256);
    for (let v = 0; v < 256; v++) {
      if (annLumHist[v] > 0) {
        devHist[Math.abs(v - ringMedL)] += annLumHist[v];
      }
    }
    acc = 0;
    for (let d = 0; d < 256; d++) {
      acc += devHist[d];
      if (acc > target) {
        ringMad = d;
        break;
      }
    }
  }

  // Compute inlier-only outer-ring background & noise statistics
  const outlierGate = Math.max(18, ringMad * 3.2);
  let inlierSum = 0, inlierCnt = 0;
  let sXX = 0, sYY = 0, sXY = 0, sXL = 0, sYL = 0;
  const inlierPts: Array<{ offX: number; offY: number; lum: number }> = [];

  for (let gy = 0; gy < winH; gy += 2) {
    const offY = gy + 0.5 - localCy;
    if (Math.abs(offY) > annOuter) continue;
    const row = gy * winW;
    for (let gx = 0; gx < winW; gx += 2) {
      const offX = gx + 0.5 - localCx;
      const dist = Math.hypot(offX, offY);
      if (dist > annInner && dist <= annOuter) {
        const lum = luma[row + gx];
        if (Math.abs(lum - ringMedL) <= outlierGate) {
          inlierSum += lum;
          inlierCnt++;
          sXX += offX * offX;
          sYY += offY * offY;
          sXY += offX * offY;
          sXL += offX * lum;
          sYL += offY * lum;
          inlierPts.push({ offX, offY, lum });
        }
      }
    }
  }

  const meanBgL = inlierCnt > 4 ? inlierSum / inlierCnt : ringMedL;
  const det = sXX * sYY - sXY * sXY;
  const gxL = Math.abs(det) > 1e-3 ? (sXL * sYY - sYL * sXY) / det : 0;
  const gyL = Math.abs(det) > 1e-3 ? (sXX * sYL - sXY * sXL) / det : 0;

  let planeResSq = 0;
  for (let k = 0; k < inlierPts.length; k++) {
    const pt = inlierPts[k];
    const pred = meanBgL + gxL * pt.offX + gyL * pt.offY;
    const d = pt.lum - pred;
    planeResSq += d * d;
  }
  const planeResStd = inlierPts.length > 4 ? Math.sqrt(planeResSq / inlierPts.length) : 4;

  // Local 3x3 smoothed curvature on clean annulus (dist in 1.18*starR .. 1.88*starR):
  // Blurry foreground bokeh (chickpeas/table) has low local 2nd-derivative curvature (~1.2-2.4 -> high texTrust),
  // while high-frequency periodic textures (Test #4 sine waves) curve sharply locally (~8-12 -> texTrust 0.25).
  const lm3 = new Float32Array(total);
  for (let gy = 1; gy < winH - 1; gy++) {
    const row = gy * winW;
    for (let gx = 1; gx < winW - 1; gx++) {
      const i = row + gx;
      lm3[i] = (
        luma[i - winW - 1] + luma[i - winW] + luma[i - winW + 1] +
        luma[i - 1] + luma[i] + luma[i + 1] +
        luma[i + winW - 1] + luma[i + winW] + luma[i + winW + 1]
      ) / 9;
    }
  }
  const annCurvs: number[] = [];
  for (let gy = 4; gy < winH - 4; gy += 2) {
    const offY = gy + 0.5 - localCy;
    if (Math.abs(offY) > annOuter) continue;
    const row = gy * winW;
    for (let gx = 4; gx < winW - 4; gx += 2) {
      const offX = gx + 0.5 - localCx;
      const dist = Math.hypot(offX, offY);
      if (dist > annInner && dist <= annOuter) {
        const i = row + gx;
        const cX = Math.abs(lm3[i] - 0.5 * (lm3[i - 3] + lm3[i + 3]));
        const cY = Math.abs(lm3[i] - 0.5 * (lm3[i - 3 * winW] + lm3[i + 3 * winW]));
        // Geometric mean ignores 1D structural edges (e.g. horizontal shelf lip where cX ~ 1)
        // while staying high on 2D oscillating textures (sin+cos where both cX and cY are large)
        annCurvs.push(Math.sqrt(cX * cY) * 1.414);
      }
    }
  }
  let localAnnCurv = 1.5;
  if (annCurvs.length > 6) {
    const sortedAnnC = Float32Array.from(annCurvs).sort();
    localAnnCurv = sortedAnnC[Math.floor(sortedAnnC.length * 0.65)];
  }
  void planeResStd;

  // High-frequency noise standard deviation from clean outer corners of the box
  let sumDiff = 0, sumDiffSq = 0, borderCount = 0;
  const innerCheckR = starR * 1.18;
  for (let ry = 0; ry < sh; ry++) {
    const gy = sy + ry;
    const offY = gy + 0.5 - localCy;
    for (let rx = 0; rx < sw; rx++) {
      const gx = sx + rx;
      const offX = gx + 0.5 - localCx;
      if (Math.hypot(offX, offY) > innerCheckR) {
        const lum = luma[gy * winW + gx];
        if (Math.abs(lum - ringMedL) <= outlierGate * 1.4) {
          const diff = lum - medianSub[ry * sw + rx];
          sumDiff += diff;
          sumDiffSq += diff * diff;
          borderCount++;
        }
      }
    }
  }
  const meanDiff = borderCount > 0 ? sumDiff / borderCount : 0;
  const variance = borderCount > 1 ? Math.max(0, sumDiffSq / borderCount - meanDiff * meanDiff) : 0;
  const noiseStd = Math.sqrt(variance);
  const threshold = Math.min(18, Math.max(4.0, 3.4 + noiseStd * 1.05));

  // 2) Pass-1 tight 4-point star harmonic background: keeps the 4 diagonal concavities KNOWN so nearby blurry
  //    objects (chickpeas/highlights) anchor the local surface without bleeding false +40 residuals under the star.
  const exclMask = new Uint8Array(total);
  const pad = Math.max(6, Math.round(starR * 0.25));
  const hx0 = Math.max(0, sx - pad);
  const hy0 = Math.max(0, sy - pad);
  const hx1 = Math.min(winW, sx + sw + pad);
  const hy1 = Math.min(winH, sy + sh + pad);
  const hw = hx1 - hx0;
  const hh = hy1 - hy0;

  const exclR = Math.max(8, starR * 1.06);
  for (let gy = hy0; gy < hy1; gy++) {
    const offY = gy + 0.5 - localCy;
    const v = Math.abs(offY) / exclR;
    const row = gy * winW;
    for (let gx = hx0; gx < hx1; gx++) {
      const offX = gx + 0.5 - localCx;
      const u = Math.abs(offX) / exclR;
      const starNorm = Math.pow(Math.min(1.5, u), 0.58) + Math.pow(Math.min(1.5, v), 0.58);
      if (starNorm <= 1.06 && u <= 1.08 && v <= 1.08) {
        exclMask[row + gx] = 1;
      }
    }
  }

  let harm = computeHarmonicBackground(data, winW, winH, exclMask, hx0, hy0, hw, hh, 44);
  const harmIsMultiEdgeEarly = isBlurryMultiEdgeHarmonic(data, winW, winH, exclMask, hx0, hy0, hw, hh, harm.dirMode);

  // Estimate effective sparkle opacity & color at the star core relative to harmonic background
  let coreR = 0, coreG = 0, coreB = 0, coreBgL = 0, coreCnt = 0;
  for (let ry = 0; ry < sh; ry++) {
    const gy = sy + ry;
    const dy = Math.abs(gy + 0.5 - localCy) / starR;
    for (let rx = 0; rx < sw; rx++) {
      const gx = sx + rx;
      const dx = Math.abs(gx + 0.5 - localCx) / starR;
      if (dx <= 0.42 && dy <= 0.42 && Math.pow(dx, 0.56) + Math.pow(dy, 0.56) <= 0.38) {
        const p4 = (gy * winW + gx) * 4;
        coreR += data[p4];
        coreG += data[p4 + 1];
        coreB += data[p4 + 2];
        coreBgL += harm.l[(gy - hy0) * hw + (gx - hx0)];
        coreCnt++;
      }
    }
  }

  let peakOpacity = 0.75;
  let logoColor: [number, number, number] = [255, 255, 255];
  if (coreCnt > 0) {
    const avgCoreR = coreR / coreCnt;
    const avgCoreG = coreG / coreCnt;
    const avgCoreB = coreB / coreCnt;
    const avgCoreL = 0.299 * avgCoreR + 0.587 * avgCoreG + 0.114 * avgCoreB;
    const avgBgCoreL = coreBgL / coreCnt;

    if (avgCoreL >= avgBgCoreL - 4) {
      logoColor = [255, 255, 255];
      const denom = Math.max(24, 255 - avgBgCoreL);
      peakOpacity = Math.max(0.18, Math.min(0.92, (avgCoreL - avgBgCoreL) / denom));
    } else {
      logoColor = [16, 16, 20];
      const denom = Math.max(24, avgBgCoreL - 16);
      peakOpacity = Math.max(0.18, Math.min(0.92, (avgBgCoreL - avgCoreL) / denom));
    }
  }

  const isLightLogo = logoColor[0] > 128;
  const baseBoxS = Math.max(12, Math.round(region.starSize));

  // Joint local coordinate + scale + shape fit directly against harmonic background residual.
  // On blurry multi-edge scenes where isotropic harm averages sharp step edges across the mask,
  // anchor row/column surface predictions using matched opposite clean boundary pixels so fitCy/fitBoxS stay exact.
  const rawResFull = new Float32Array(sw * sh);
  if (harmIsMultiEdgeEarly) {
    for (let ry = 0; ry < sh; ry++) {
      const gy = sy + ry;
      const gRow = gy * winW;
      const hRow = (gy - hy0) * hw - hx0;
      const sRow = ry * sw;
      // Find clean left & right edge outside exclMask on row gy
      let rowLx = Math.max(0, sx - 2);
      let rowRx = Math.min(winW - 1, sx + sw + 1);
      for (let gx = sx; gx < sx + sw; gx++) {
        if (exclMask[gRow + gx]) { rowLx = Math.max(0, gx - 2); break; }
      }
      for (let gx = sx + sw - 1; gx >= sx; gx--) {
        if (exclMask[gRow + gx]) { rowRx = Math.min(winW - 1, gx + 2); break; }
      }
      const lBase = luma[gRow + rowLx];
      let bestRL = luma[gRow + rowRx];
      let bestHDiff = Math.abs(lBase - bestRL);
      for (let oy = -2; oy <= 2; oy++) {
        const ny = gy + oy;
        if (ny < 0 || ny >= winH || exclMask[ny * winW + rowRx]) continue;
        const candL = luma[ny * winW + rowRx];
        const dH = Math.abs(lBase - candL) + Math.abs(oy) * 1.5;
        if (dH < bestHDiff) { bestHDiff = dH; bestRL = candL; }
      }
      const spanX = Math.max(1, rowRx - rowLx);

      for (let rx = 0; rx < sw; rx++) {
        const gx = sx + rx;
        let bgH = harm.l[hRow + gx];
        if (!exclMask[gRow + gx]) {
          bgH = luma[gRow + gx];
        } else {
          // Check column top/bottom pair too
          let colTy = Math.max(0, sy - 2);
          let colBy = Math.min(winH - 1, sy + sh + 1);
          for (let yy = sy; yy < sy + sh; yy++) {
            if (exclMask[yy * winW + gx]) { colTy = Math.max(0, yy - 2); break; }
          }
          for (let yy = sy + sh - 1; yy >= sy; yy--) {
            if (exclMask[yy * winW + gx]) { colBy = Math.min(winH - 1, yy + 2); break; }
          }
          const tL = luma[colTy * winW + gx];
          const bL = luma[colBy * winW + gx];
          const dV = Math.abs(tL - bL);
          const predH = lBase + (bestRL - lBase) * Math.max(0, Math.min(1, (gx - rowLx) / spanX));
          const predV = tL + (bL - tL) * Math.max(0, Math.min(1, (gy - colTy) / Math.max(1, colBy - colTy)));
          if (bestHDiff <= 24 || dV <= 24) {
            const wH = 1 / (bestHDiff * bestHDiff + 16);
            const wV = 1 / (dV * dV + 16);
            bgH = (predH * wH + predV * wV) / (wH + wV);
          }
        }
        const d = isLightLogo ? luma[gRow + gx] - bgH : bgH - luma[gRow + gx];
        rawResFull[sRow + rx] = d > -4 ? d : -4;
      }
    }
  } else {
    for (let ry = 0; ry < sh; ry++) {
      const gy = sy + ry;
      const gRow = gy * winW;
      const hRow = (gy - hy0) * hw - hx0;
      const sRow = ry * sw;
      for (let rx = 0; rx < sw; rx++) {
        const gx = sx + rx;
        const bgH = harm.l[hRow + gx];
        const d = isLightLogo ? luma[gRow + gx] - bgH : bgH - luma[gRow + gx];
        // Clamp negative ringing slightly so dark compression undershoot doesn't distort star NCC
        rawResFull[sRow + rx] = d > -4 ? d : -4;
      }
    }
  }

  const evalShapeNcc = (candCx: number, candCy: number, candBoxS: number, pw: number, ratio: number): number => {
    const candTpl = generateSparkleTemplate(candBoxS, pw, ratio);
    const tx0 = candCx - candBoxS * 0.5;
    const ty0 = candCy - candBoxS * 0.5;
    const stride = sw > 76 ? 2 : 1;
    let sRes = 0, sTpl = 0, sRT = 0, sTT = 0, sRR = 0, n = 0;
    for (let ry = 0; ry < sh; ry += stride) {
      const gy = sy + ry;
      const ty = Math.floor(gy + 0.5 - ty0);
      const tRow = ty >= 0 && ty < candBoxS ? ty * candBoxS : -1;
      const rRow = ry * sw;
      for (let rx = 0; rx < sw; rx += stride) {
        const gx = sx + rx;
        const tx = Math.floor(gx + 0.5 - tx0);
        const tVal = tRow >= 0 && tx >= 0 && tx < candBoxS ? candTpl[tRow + tx] : 0;
        const res = rawResFull[rRow + rx];
        sRes += res;
        sTpl += tVal;
        sRT += res * tVal;
        sTT += tVal * tVal;
        sRR += res * res;
        n++;
      }
    }
    if (n < 16) return -1;
    const vR = Math.max(0, sRR - (sRes * sRes) / n);
    const vT = Math.max(0, sTT - (sTpl * sTpl) / n);
    const den = Math.sqrt(vR * vT);
    return den > 1e-3 ? (sRT - (sRes * sTpl) / n) / den : -1;
  };

  let fitCx = localCx;
  let fitCy = localCy;
  let fitBoxS = baseBoxS;
  let fitPower = 0.54;
  let fitRatio = 0.44;
  let bestShapeScore = -1e9;

  // Step 1: Coarse joint scale & concavity sweep (including smaller scales 0.68..0.88 if bokeh inflated initial size)
  for (const scaleMult of [0.68, 0.78, 0.88, 0.96, 1.0, 1.08, 1.16]) {
    const candBox = Math.max(12, Math.round(baseBoxS * scaleMult));
    for (const pw of [0.36, 0.46, 0.56, 0.66, 0.74]) {
      const sc = evalShapeNcc(fitCx, fitCy, candBox, pw, fitRatio);
      if (sc > bestShapeScore) {
        bestShapeScore = sc;
        fitBoxS = candBox;
        fitPower = pw;
      }
    }
  }

  // Step 2: Refine center (dx, dy) and scale around best fit
  for (const stepPx of [2, 1]) {
    let improved = true;
    let guard = 0;
    while (improved && guard++ < 5) {
      improved = false;
      for (const [dx, dy, ds] of [
        [-stepPx, 0, 0],
        [stepPx, 0, 0],
        [0, -stepPx, 0],
        [0, stepPx, 0],
        [0, 0, -stepPx * 2],
        [0, 0, stepPx * 2]
      ]) {
        const nCx = fitCx + dx;
        const nCy = fitCy + dy;
        const nBox = Math.max(12, fitBoxS + ds);
        const sc = evalShapeNcc(nCx, nCy, nBox, fitPower, fitRatio);
        if (sc > bestShapeScore + 0.0015) {
          bestShapeScore = sc;
          fitCx = nCx;
          fitCy = nCy;
          fitBoxS = nBox;
          improved = true;
        }
      }
    }
  }

  // Step 3: Fine power + starRadiusRatio polish
  for (const rCand of [0.36, 0.40, 0.44, 0.48, 0.52]) {
    for (let pw = Math.max(0.28, fitPower - 0.12); pw <= Math.min(0.86, fitPower + 0.141); pw += 0.04) {
      const pRounded = Math.round(pw * 100) / 100;
      const sc = evalShapeNcc(fitCx, fitCy, fitBoxS, pRounded, rCand);
      if (sc > bestShapeScore + 0.001) {
        bestShapeScore = sc;
        fitPower = pRounded;
        fitRatio = rCand;
      }
    }
  }

  // Pass-2 tight harmonic background anchored strictly outside the fitted star silhouette (+2px),
  // then one rapid local polish so chickpeas/highlights near corners never bias residual luminance.
  {
    const pass2Tpl = generateSparkleTemplate(fitBoxS, fitPower, fitRatio);
    const p2x0 = fitCx - fitBoxS * 0.5;
    const p2y0 = fitCy - fitBoxS * 0.5;
    exclMask.fill(0);
    for (let gy = hy0; gy < hy1; gy++) {
      const ty = Math.floor(gy + 0.5 - p2y0);
      if (ty < -2 || ty >= fitBoxS + 2) continue;
      for (let gx = hx0; gx < hx1; gx++) {
        const tx = Math.floor(gx + 0.5 - p2x0);
        if (tx < -2 || tx >= fitBoxS + 2) continue;
        let hit = false;
        for (let oy = -2; oy <= 2 && !hit; oy++) {
          const ny = ty + oy;
          if (ny < 0 || ny >= fitBoxS) continue;
          for (let ox = -2; ox <= 2; ox++) {
            const nx = tx + ox;
            if (nx >= 0 && nx < fitBoxS && pass2Tpl[ny * fitBoxS + nx] > 0.025) {
              hit = true;
              break;
            }
          }
        }
        if (hit) exclMask[gy * winW + gx] = 1;
      }
    }
    harm = computeHarmonicBackground(data, winW, winH, exclMask, hx0, hy0, hw, hh, 56);

    for (let ry = 0; ry < sh; ry++) {
      const gy = sy + ry;
      const gRow = gy * winW;
      const hRow = (gy - hy0) * hw - hx0;
      const sRow = ry * sw;
      for (let rx = 0; rx < sw; rx++) {
        const gx = sx + rx;
        const bgH = harm.l[hRow + gx];
        const d = isLightLogo ? luma[gRow + gx] - bgH : bgH - luma[gRow + gx];
        rawResFull[sRow + rx] = d > -4 ? d : -4;
      }
    }
    bestShapeScore = evalShapeNcc(fitCx, fitCy, fitBoxS, fitPower, fitRatio);
    for (const [dx, dy, ds] of [[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-2],[0,0,2]]) {
      const sc = evalShapeNcc(fitCx + dx, fitCy + dy, Math.max(12, fitBoxS + ds), fitPower, fitRatio);
      if (sc > bestShapeScore + 0.002) {
        bestShapeScore = sc;
        fitCx += dx;
        fitCy += dy;
        fitBoxS = Math.max(12, fitBoxS + ds);
      }
    }
  }

  // Re-estimate core peakOpacity centered on the refined (fitCx, fitCy, fitBoxS)
  const fitStarR = Math.max(4, fitBoxS * fitRatio);
  let refCoreR = 0, refCoreG = 0, refCoreB = 0, refCoreBgL = 0, refCoreCnt = 0;
  for (let ry = 0; ry < sh; ry++) {
    const gy = sy + ry;
    const dy = Math.abs(gy + 0.5 - fitCy) / fitStarR;
    for (let rx = 0; rx < sw; rx++) {
      const gx = sx + rx;
      const dx = Math.abs(gx + 0.5 - fitCx) / fitStarR;
      if (dx <= 0.42 && dy <= 0.42 && Math.pow(dx, fitPower) + Math.pow(dy, fitPower) <= 0.36) {
        const p4 = (gy * winW + gx) * 4;
        refCoreR += data[p4];
        refCoreG += data[p4 + 1];
        refCoreB += data[p4 + 2];
        refCoreBgL += harm.l[(gy - hy0) * hw + (gx - hx0)];
        refCoreCnt++;
      }
    }
  }
  const harmIsMultiEdge = isBlurryMultiEdgeHarmonic(data, winW, winH, exclMask, hx0, hy0, hw, hh, harm.dirMode);
  const matchedLineOpac = estimateMatchedScanlineOpacity(luma, winW, winH, fitCx, fitCy, fitBoxS, fitPower, fitRatio, isLightLogo);
  if (harmIsMultiEdge && matchedLineOpac !== null) {
    peakOpacity = matchedLineOpac;
  } else if (refCoreCnt > 4) {
    const avgCoreL = 0.299 * (refCoreR / refCoreCnt) + 0.587 * (refCoreG / refCoreCnt) + 0.114 * (refCoreB / refCoreCnt);
    const avgBgCoreL = refCoreBgL / refCoreCnt;
    if (isLightLogo) {
      peakOpacity = Math.max(0.18, Math.min(0.92, (avgCoreL - avgBgCoreL) / Math.max(24, 255 - avgBgCoreL)));
    } else {
      peakOpacity = Math.max(0.18, Math.min(0.92, (avgBgCoreL - avgCoreL) / Math.max(24, avgBgCoreL - 16)));
    }
    if (harm.dirMode === 'iso' && matchedLineOpac !== null && Math.abs(peakOpacity - matchedLineOpac) > 0.12) {
      peakOpacity = matchedLineOpac;
    }
  }

  const tpl = generateSparkleTemplate(fitBoxS, fitPower, fitRatio);
  const tplX0 = fitCx - fitBoxS * 0.5;
  const tplY0 = fitCy - fitBoxS * 0.5;
  const maxHaloR = Math.max(fitStarR * 1.55, starR * 1.55, halfSpan * 0.98);
  const alphaMap = new Float32Array(total);
  const subMask = new Uint8Array(sw * sh);

  // Precompute local empirical alpha grid against harmonic background
  const empRawGrid = new Float32Array(sw * sh);
  const resGrid = new Float32Array(sw * sh);
  for (let ry = 0; ry < sh; ry++) {
    const gy = sy + ry;
    for (let rx = 0; rx < sw; rx++) {
      const gx = sx + rx;
      const idxSub = ry * sw + rx;
      const idxFull = gy * winW + gx;
      const bgH = Math.max(0, Math.min(255, harm.l[(gy - hy0) * hw + (gx - hx0)]));
      const signedResidual = isLightLogo ? luma[idxFull] - bgH : bgH - luma[idxFull];
      const empDenom = isLightLogo ? Math.max(24, 255 - bgH) : Math.max(24, bgH - 16);
      resGrid[idxSub] = signedResidual;
      empRawGrid[idxSub] = Math.min(0.92, Math.max(0, signedResidual / empDenom));
    }
  }

  // Edge-preserving 3x3 bilateral smooth on empRawGrid for sharp star contour transitions
  const empSmoothGrid = new Float32Array(sw * sh);
  for (let ry = 0; ry < sh; ry++) {
    for (let rx = 0; rx < sw; rx++) {
      const centerVal = empRawGrid[ry * sw + rx];
      let sum = 0, wSum = 0;
      for (let oy = -1; oy <= 1; oy++) {
        const ny = ry + oy;
        if (ny < 0 || ny >= sh) continue;
        for (let ox = -1; ox <= 1; ox++) {
          const nx = rx + ox;
          if (nx < 0 || nx >= sw) continue;
          const nbVal = empRawGrid[ny * sw + nx];
          const diff = nbVal - centerVal;
          const spatial = ox === 0 && oy === 0 ? 4 : (ox === 0 || oy === 0 ? 2 : 1);
          const rangeW = Math.exp(-(diff * diff) / 0.0012);
          const w = spatial * rangeW;
          sum += nbVal * w;
          wSum += w;
        }
      }
      empSmoothGrid[ry * sw + rx] = wSum > 0 ? sum / wSum : centerVal;
    }
  }

  // Smooth empirical alpha inside the star core over 5x5 so 1px background grid lines stay mathematically intact
  // while low-frequency shadowBlur glow and concavity differences are tracked cleanly
  const empCoreGrid = new Float32Array(sw * sh);
  for (let ry = 0; ry < sh; ry++) {
    for (let rx = 0; rx < sw; rx++) {
      let sA = 0, wA = 0;
      for (let oy = -2; oy <= 2; oy++) {
        const ny = ry + oy;
        if (ny < 0 || ny >= sh) continue;
        for (let ox = -2; ox <= 2; ox++) {
          const nx = rx + ox;
          if (nx < 0 || nx >= sw) continue;
          const dist2 = ox * ox + oy * oy;
          const w = dist2 === 0 ? 4 : dist2 <= 2 ? 2 : 1;
          sA += empRawGrid[ny * sw + nx] * w;
          wA += w;
        }
      }
      empCoreGrid[ry * sw + rx] = wA > 0 ? sA / wA : empRawGrid[ry * sw + rx];
    }
  }

  // Build distance-to-template band so contour extension captures wide borders & H.264 ringing
  // without leaking into separate nearby bokeh objects
  const subTplGrid = new Float32Array(sw * sh);
  for (let ry = 0; ry < sh; ry++) {
    const gy = sy + ry;
    const ty = Math.floor(gy + 0.5 - tplY0);
    if (ty < 0 || ty >= fitBoxS) continue;
    for (let rx = 0; rx < sw; rx++) {
      const gx = sx + rx;
      const tx = Math.floor(gx + 0.5 - tplX0);
      if (tx >= 0 && tx < fitBoxS) {
        subTplGrid[ry * sw + rx] = tpl[ty * fitBoxS + tx];
      }
    }
  }
  const nearTemplateBand = new Uint8Array(sw * sh);
  const bandR = 4;
  for (let ry = 0; ry < sh; ry++) {
    for (let rx = 0; rx < sw; rx++) {
      if (subTplGrid[ry * sw + rx] > 0.025) {
        const yMin = Math.max(0, ry - bandR);
        const yMax = Math.min(sh - 1, ry + bandR);
        const xMin = Math.max(0, rx - bandR);
        const xMax = Math.min(sw - 1, rx + bandR);
        for (let ny = yMin; ny <= yMax; ny++) {
          const nRow = ny * sw;
          for (let nx = xMin; nx <= xMax; nx++) {
            if ((nx - rx) * (nx - rx) + (ny - ry) * (ny - ry) <= bandR * bandR) {
              nearTemplateBand[nRow + nx] = 1;
            }
          }
        }
      }
    }
  }

  // Empirical trust driven by local 3x3 smoothed curvature (localAnnCurv):
  // Smooth / bokeh / chickpeas (localAnnCurv <= 2.6) -> texTrust ~ 0.96;
  // Periodic high-frequency sine waves (localAnnCurv ~ 8.5, Test #4) -> texTrust = 0.25 so wave patterns stay 100% crisp;
  // Multi-edge high-contrast scenes where isotropic harm blurs edges -> trust matched-opacity tplBase cleanly (effTexTrust = 0).
  const texTrust = harmIsMultiEdge ? 0 : Math.max(0.25, Math.min(0.98, 1 - Math.max(0, localAnnCurv - 2.6) / 5.5));

  for (let ry = 0; ry < sh; ry++) {
    const gy = sy + ry;
    const offY = gy + 0.5 - fitCy;
    for (let rx = 0; rx < sw; rx++) {
      const gx = sx + rx;
      const offX = gx + 0.5 - fitCx;
      const idxSub = ry * sw + rx;
      const idxFull = gy * winW + gx;

      const tplA = subTplGrid[idxSub];
      const radial = Math.hypot(offX, offY);
      const signedResidual = resGrid[idxSub];
      const empSmooth = empSmoothGrid[idxSub];
      const empCore = empCoreGrid[idxSub];
      const tplBase = tplA * peakOpacity;
      let a = 0;

      const coreMix = Math.max(0, Math.min(1, (tplA - 0.35) / 0.45));
      const empBlend = empSmooth * (1 - coreMix) + empCore * coreMix;
      // Inside core keep 1px background grid lines crisp; along contour on low-curvature backgrounds track empirical rim cleanly
      let empWeight = coreMix > 0.25 ? Math.min(0.72, texTrust * 0.72) : texTrust;
      if (texTrust > 0.65 && tplA <= 0.55 && empSmooth > tplBase + 0.06) {
        empWeight = Math.max(empWeight, 0.90);
      }

      if (harmIsMultiEdge) {
        // Strip outer 0.14 soft-glow halo on multi-edge scenes so dark rim overhang cannot form on clean exterior wood/shadow
        a = tplA >= 0.15 ? tplBase : 0;
      } else if (signedResidual <= 1.0 && noiseStd < 6.0 && texTrust > 0.6) {
        // Guard against dark H.264 ringing / undershoot right along star tips
        a = 0;
      } else if (signedResidual <= -2.0 && texTrust > 0.6) {
        a = 0;
      } else if (tplA > 0.015) {
        a = tplBase * (1 - empWeight) + empBlend * empWeight;
      } else if ((nearTemplateBand[idxSub] || radial <= maxHaloR) && texTrust > 0.5 && signedResidual > Math.max(1.0, noiseStd * 0.45)) {
        a = Math.min(0.88, empSmooth * Math.max(texTrust, 0.86));
      }

      alphaMap[idxFull] = a > 0.005 ? Math.min(0.92, a) : 0;

      if (harmIsMultiEdge) {
        if (tplA >= 0.12) subMask[idxSub] = 1;
      } else {
        // Submask includes core template, positive contour/white-rim residuals, AND adjacent dark H.264 ringing around tips
        const isRingingDark = nearTemplateBand[idxSub] && signedResidual < -Math.max(4.5, noiseStd * 1.4);
        if (
          tplA > 0.06 ||
          (tplA > 0.015 && signedResidual > Math.max(1.5, threshold * 0.45)) ||
          (nearTemplateBand[idxSub] && signedResidual > Math.max(2.0, threshold * 0.5)) ||
          isRingingDark
        ) {
          subMask[idxSub] = 1;
        }
      }
    }
  }

  // Keep largest connected component
  const visited = new Uint8Array(sw * sh);
  const queue = new Int32Array(sw * sh);
  let bestComp: Int32Array | null = null;
  let bestSize = 0;

  for (let i = 0; i < sw * sh; i++) {
    if (subMask[i] === 0 || visited[i]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    while (head < tail) {
      const cur = queue[head++];
      const cy = (cur / sw) | 0;
      const cx = cur - cy * sw;
      for (let oy = -1; oy <= 1; oy++) {
        const ny = cy + oy;
        if (ny < 0 || ny >= sh) continue;
        const nRow = ny * sw;
        for (let ox = -1; ox <= 1; ox++) {
          if (ox === 0 && oy === 0) continue;
          const nx = cx + ox;
          if (nx < 0 || nx >= sw) continue;
          const ni = nRow + nx;
          if (subMask[ni] === 1 && !visited[ni]) {
            visited[ni] = 1;
            queue[tail++] = ni;
          }
        }
      }
    }
    if (tail > bestSize) {
      bestSize = tail;
      bestComp = queue.slice(0, tail);
    }
  }

  subMask.fill(0);
  if (bestComp && bestSize > 0) {
    for (let k = 0; k < bestSize; k++) subMask[bestComp[k]] = 1;
  }

  // Close small interior holes
  const exterior = new Uint8Array(sw * sh);
  let head = 0;
  let tail = 0;
  for (let rx = 0; rx < sw; rx++) {
    const top = rx;
    const bot = (sh - 1) * sw + rx;
    if (!subMask[top] && !exterior[top]) { exterior[top] = 1; queue[tail++] = top; }
    if (!subMask[bot] && !exterior[bot]) { exterior[bot] = 1; queue[tail++] = bot; }
  }
  for (let ry = 1; ry < sh - 1; ry++) {
    const left = ry * sw;
    const right = ry * sw + (sw - 1);
    if (!subMask[left] && !exterior[left]) { exterior[left] = 1; queue[tail++] = left; }
    if (!subMask[right] && !exterior[right]) { exterior[right] = 1; queue[tail++] = right; }
  }
  while (head < tail) {
    const cur = queue[head++];
    const cy = (cur / sw) | 0;
    const cx = cur - cy * sw;
    if (cx > 0)      { const ni = cur - 1;  if (!subMask[ni] && !exterior[ni]) { exterior[ni] = 1; queue[tail++] = ni; } }
    if (cx < sw - 1) { const ni = cur + 1;  if (!subMask[ni] && !exterior[ni]) { exterior[ni] = 1; queue[tail++] = ni; } }
    if (cy > 0)      { const ni = cur - sw; if (!subMask[ni] && !exterior[ni]) { exterior[ni] = 1; queue[tail++] = ni; } }
    if (cy < sh - 1) { const ni = cur + sw; if (!subMask[ni] && !exterior[ni]) { exterior[ni] = 1; queue[tail++] = ni; } }
  }
  for (let i = 0; i < sw * sh; i++) {
    if (!exterior[i]) subMask[i] = 1;
  }

  const fullMask = new Uint8Array(total);
  for (let ry = 0; ry < sh; ry++) {
    const dstRow = (sy + ry) * winW + sx;
    const srcRow = ry * sw;
    for (let rx = 0; rx < sw; rx++) {
      fullMask[dstRow + rx] = subMask[srcRow + rx];
    }
  }

  const dilated = dilateMask(fullMask, winW, winH, maskGrow);

  // Zero out alphaMap outside dilated mask so distant unaffected pixels remain 100% untouched
  for (let i = 0; i < total; i++) {
    if (!dilated[i]) {
      alphaMap[i] = 0;
    }
  }

  return { alphaMap, binaryMask: dilated, logoColor, peakOpacity };
}

/**
 * FEATURE 1.2: Exact Mathematical Restoration + Closed-Loop Ghost & Contour Elimination:
 * 1) Reverse Alpha Blending: C_original = clamp((C_watermarked - alpha * C_logo) / (1 - alpha), 0, 255)
 * 2) Closed-Loop Harmonic Residual Neutralization: detects and strips any remaining low-frequency
 *    ghost silhouette relative to the surrounding clean boundary without damping high-frequency texture.
 * 3) Clean Exterior-Anchored Contour Micro-Inpainting along the star edge & dilated halo rim.
 */
export function reverseAlphaAndMicroInpaint(
  origData: Uint8ClampedArray,
  winW: number,
  winH: number,
  alphaMap: Float32Array,
  logoColor: [number, number, number],
  binaryMask?: Uint8Array
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(origData);
  const total = winW * winH;
  const [lr, lg, lb] = logoColor;

  // Determine effective mask bounding the watermark + anti-aliased edge / halo
  let effMask: Uint8Array;
  if (binaryMask && binaryMask.length === total) {
    effMask = binaryMask;
  } else {
    const rawM = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      if (alphaMap[i] > 0.015) rawM[i] = 1;
    }
    effMask = dilateMask(rawM, winW, winH, 2);
  }

  // Find bounding box of effMask
  let minX = winW, minY = winH, maxX = -1, maxY = -1;
  for (let y = 0; y < winH; y++) {
    const row = y * winW;
    for (let x = 0; x < winW; x++) {
      if (effMask[row + x]) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return out;

  // Compute seamless harmonic continuation B_harm(x,y) inside effMask from clean exterior boundary
  const bx0 = Math.max(0, minX - 4);
  const by0 = Math.max(0, minY - 4);
  const bx1 = Math.min(winW, maxX + 5);
  const by1 = Math.min(winH, maxY + 5);
  const bw = bx1 - bx0;
  const bh = by1 - by0;
  const harm = computeHarmonicBackground(origData, winW, winH, effMask, bx0, by0, bw, bh, 52);
  const harmIsMultiEdge = isBlurryMultiEdgeHarmonic(origData, winW, winH, effMask, bx0, by0, bw, bh, harm.dirMode);

  // Unclamped float buffers across Step A -> Step A2 -> Step A3 prevent zero-clamping dark bias on compressed frames
  const workR = new Float32Array(total);
  const workG = new Float32Array(total);
  const workB = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const p4 = i * 4;
    workR[i] = origData[p4];
    workG[i] = origData[p4 + 1];
    workB[i] = origData[p4 + 2];
  }

  const isLightLogo = lr > 128;

  // Step A: Exact Reverse Alpha Blending with local harmonic chroma stabilization & dark-overshoot protection
  for (let py = 0; py < bh; py++) {
    const gy = by0 + py;
    const gRow = gy * winW;
    const hRow = py * bw;
    for (let px = 0; px < bw; px++) {
      const gx = bx0 + px;
      const gi = gRow + gx;
      const a = alphaMap[gi];
      if (a <= 0.005) continue;

      const p4 = gi * 4;
      const hi = hRow + px;
      const hL = harm.l[hi];
      const origL = 0.299 * origData[p4] + 0.587 * origData[p4 + 1] + 0.114 * origData[p4 + 2];

      // If pixel is darker than background (e.g., H.264 ringing), skip reverse-alpha subtraction when harm is reliable
      if (!harmIsMultiEdge && ((isLightLogo && origL < hL - 2.0) || (!isLightLogo && origL > hL + 2.0))) {
        continue;
      }

      const safeA = Math.min(0.92, a);
      const inv = 1 / (1 - safeA);

      let r = (origData[p4] - safeA * lr) * inv;
      let g = (origData[p4 + 1] - safeA * lg) * inv;
      let b = (origData[p4 + 2] - safeA * lb) * inv;

      if (!harmIsMultiEdge && safeA > 0.25) {
        const locDr = harm.r[hi] - hL;
        const locDg = harm.g[hi] - hL;
        const locDb = harm.b[hi] - hL;
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        const chromaBlend = Math.min(0.72, (safeA - 0.25) * 1.15);
        r = r * (1 - chromaBlend) + (lum + locDr) * chromaBlend;
        g = g * (1 - chromaBlend) + (lum + locDg) * chromaBlend;
        b = b * (1 - chromaBlend) + (lum + locDb) * chromaBlend;
      }

      workR[gi] = r;
      workG[gi] = g;
      workB[gi] = b;
    }
  }

  // Measure outer-ring directional local curvature at step 3px on 3x3 smoothed luma.
  // Blurry bokeh/chickpeas & dark slate have low local curvature (~1.2-2.5 -> texGate ~1.0),
  // whereas oscillating periodic waves (sin(0.35*x)) have strong orthogonal curvature (~7-10 -> texGate = 0).
  const ringLfGrid = new Float32Array(bw * bh);
  const ringR = 1;
  for (let py = 0; py < bh; py++) {
    const gy = by0 + py;
    const hRow = py * bw;
    for (let px = 0; px < bw; px++) {
      const gx = bx0 + px;
      let sL = 0, c = 0;
      const yMin = Math.max(0, gy - ringR);
      const yMax = Math.min(winH - 1, gy + ringR);
      const xMin = Math.max(0, gx - ringR);
      const xMax = Math.min(winW - 1, gx + ringR);
      for (let ny = yMin; ny <= yMax; ny++) {
        const nRow = ny * winW;
        for (let nx = xMin; nx <= xMax; nx++) {
          const ni = nRow + nx;
          sL += 0.299 * workR[ni] + 0.587 * workG[ni] + 0.114 * workB[ni];
          c++;
        }
      }
      ringLfGrid[hRow + px] = c > 0 ? sL / c : 128;
    }
  }

  const ringCurvVals: number[] = [];
  for (let py = 3; py < bh - 3; py++) {
    const gy = by0 + py;
    const gRow = gy * winW;
    const hRow = py * bw;
    for (let px = 3; px < bw - 3; px++) {
      const gx = bx0 + px;
      const gi = gRow + gx;
      if (effMask[gi]) continue;
      const nearMask =
        (gx > 3 && effMask[gi - 4]) ||
        (gx < winW - 4 && effMask[gi + 4]) ||
        (gy > 3 && effMask[gi - 4 * winW]) ||
        (gy < winH - 4 && effMask[gi + 4 * winW]);
      if (!nearMask) continue;
      const hi = hRow + px;
      const cX = Math.abs(ringLfGrid[hi] - 0.5 * (ringLfGrid[hi - 3] + ringLfGrid[hi + 3]));
      const cY = Math.abs(ringLfGrid[hi] - 0.5 * (ringLfGrid[hi - 3 * bw] + ringLfGrid[hi + 3 * bw]));
      ringCurvVals.push(Math.sqrt(cX * cY) * 1.414);
    }
  }

  let ringCurv = 1.4;
  if (ringCurvVals.length > 6) {
    const sortedCurv = Float32Array.from(ringCurvVals).sort();
    ringCurv = Math.max(0.8, sortedCurv[Math.floor(sortedCurv.length * 0.65)]);
  }

  // Smooth/slate/bokeh scenes (ringCurv <= 3.6) get full closed-loop residual correction;
  // periodic waves (ringCurv >= 6.4) & blurry multi-edge scenes skip isotropic harmonic override so Step A stays crisp
  const texGate = harmIsMultiEdge ? 0 : Math.max(0, Math.min(1, 1 - (ringCurv - 3.6) / 2.8));
  const deadZone = ringCurv > 3.2 ? ringCurv * 1.15 : 0;

  // Step A2: Closed-Loop Harmonic Residual Ghost Neutralization (on unclamped float buffers)
  let sumA2 = 0, sumAR = 0, sumAG = 0, sumAB = 0;
  for (let py = 0; py < bh; py++) {
    const gy = by0 + py;
    const gRow = gy * winW;
    const hRow = py * bw;
    for (let px = 0; px < bw; px++) {
      const gx = bx0 + px;
      const gi = gRow + gx;
      if (!effMask[gi]) continue;
      const a = alphaMap[gi];
      if (a <= 0.025) continue;
      const hi = hRow + px;
      sumA2 += a * a;
      sumAR += a * (workR[gi] - harm.r[hi]);
      sumAG += a * (workG[gi] - harm.g[hi]);
      sumAB += a * (workB[gi] - harm.b[hi]);
    }
  }
  const maxA = 0.85;
  const globBiasR = sumA2 > 1 ? sumAR / sumA2 : 0;
  const globBiasG = sumA2 > 1 ? sumAG / sumA2 : 0;
  const globBiasB = sumA2 > 1 ? sumAB / sumA2 : 0;

  const snapR = new Float32Array(bw * bh);
  const snapG = new Float32Array(bw * bh);
  const snapB = new Float32Array(bw * bh);
  for (let py = 0; py < bh; py++) {
    const gOff = (by0 + py) * winW + bx0;
    const hOff = py * bw;
    for (let px = 0; px < bw; px++) {
      const gi = gOff + px;
      const hi = hOff + px;
      snapR[hi] = workR[gi];
      snapG[hi] = workG[gi];
      snapB[hi] = workB[gi];
    }
  }

  const lfCacheR = new Float32Array(bw * bh);
  const lfCacheG = new Float32Array(bw * bh);
  const lfCacheB = new Float32Array(bw * bh);

  for (let py = 0; py < bh; py++) {
    const gy = by0 + py;
    const gRow = gy * winW;
    const hRow = py * bw;
    for (let px = 0; px < bw; px++) {
      const gx = bx0 + px;
      const gi = gRow + gx;
      const hi = hRow + px;
      if (!effMask[gi]) {
        lfCacheR[hi] = harm.r[hi];
        lfCacheG[hi] = harm.g[hi];
        lfCacheB[hi] = harm.b[hi];
        continue;
      }

      // Measure low-frequency residual directly on (snap - harm) so sharp directional background edges
      // present in harm suffer zero blur or ringing halo.
      let sResR = 0, sResG = 0, sResB = 0, sW = 0;
      for (let oy = -2; oy <= 2; oy++) {
        const npy = py + oy;
        if (npy < 0 || npy >= bh) continue;
        const ngy = by0 + npy;
        const ngRow = ngy * winW;
        const nhRow = npy * bw;
        for (let ox = -2; ox <= 2; ox++) {
          const npx = px + ox;
          if (npx < 0 || npx >= bw) continue;
          const ngi = ngRow + (bx0 + npx);
          const nhi = nhRow + npx;
          const w = effMask[ngi] ? 1 : 1.8;
          sResR += (snapR[nhi] - harm.r[nhi]) * w;
          sResG += (snapG[nhi] - harm.g[nhi]) * w;
          sResB += (snapB[nhi] - harm.b[nhi]) * w;
          sW += w;
        }
      }
      const dR = sW > 0 ? sResR / sW : 0;
      const dG = sW > 0 ? sResG / sW : 0;
      const dB = sW > 0 ? sResB / sW : 0;
      const dMag = Math.max(Math.abs(0.299 * dR + 0.587 * dG + 0.114 * dB), Math.max(Math.abs(dR), Math.abs(dG), Math.abs(dB)) * 0.72);

      const a = alphaMap[gi];
      const edgeScale = Math.min(1, a / 0.22);
      let corr = 0;
      if (texGate > 0 && a > 0.005) {
        if (deadZone <= 0) {
          corr = texGate * edgeScale;
        } else if (dMag > deadZone * 0.5) {
          corr = texGate * edgeScale * Math.min(1.0, (dMag - deadZone * 0.15) / Math.max(1.2, dMag));
        }
      }

      const aNorm = Math.min(1, a / maxA);
      const globFactor = texGate > 0 ? texGate * aNorm : 0;

      const subR = dR * corr + (1 - corr) * globBiasR * globFactor;
      const subG = dG * corr + (1 - corr) * globBiasG * globFactor;
      const subB = dB * corr + (1 - corr) * globBiasB * globFactor;

      lfCacheR[hi] = harm.r[hi] + dR - subR;
      lfCacheG[hi] = harm.g[hi] + dG - subG;
      lfCacheB[hi] = harm.b[hi] + dB - subB;

      if (a > 0.005) {
        workR[gi] = snapR[hi] - subR;
        workG[gi] = snapG[hi] - subG;
        workB[gi] = snapB[hi] - subB;
      }
    }
  }

  // Step A3: Amplified Compression-Noise Suppression & Clean Exterior Grain Synthesis
  // Measure clean exterior HF noise + collect real clean exterior texture residuals relative to 3x3 local mean
  const extHfVals: number[] = [];
  const extGrainR: number[] = [];
  const extGrainG: number[] = [];
  const extGrainB: number[] = [];

  for (let py = 1; py < bh - 1; py++) {
    const gy = by0 + py;
    const gRow = gy * winW;
    for (let px = 1; px < bw - 1; px++) {
      const gx = bx0 + px;
      const gi = gRow + gx;
      if (effMask[gi]) continue;
      const nearMask =
        (gx > 3 && effMask[gi - 4]) ||
        (gx < winW - 4 && effMask[gi + 4]) ||
        (gy > 3 && effMask[gi - 4 * winW]) ||
        (gy < winH - 4 && effMask[gi + 4 * winW]);
      if (!nearMask) continue;
      const lC = 0.299 * workR[gi] + 0.587 * workG[gi] + 0.114 * workB[gi];
      const lL = 0.299 * workR[gi - 1] + 0.587 * workG[gi - 1] + 0.114 * workB[gi - 1];
      const lR = 0.299 * workR[gi + 1] + 0.587 * workG[gi + 1] + 0.114 * workB[gi + 1];
      const lU = 0.299 * workR[gi - winW] + 0.587 * workG[gi - winW] + 0.114 * workB[gi - winW];
      const lD = 0.299 * workR[gi + winW] + 0.587 * workG[gi + winW] + 0.114 * workB[gi + winW];
      const hp = lC - 0.25 * (lL + lR + lU + lD);
      extHfVals.push(Math.abs(hp));

      // Keep clean inlier micro-grain samples (excluding sharp object/shelf step edges)
      const mR = 0.25 * (workR[gi - 1] + workR[gi + 1] + workR[gi - winW] + workR[gi + winW]);
      const mG = 0.25 * (workG[gi - 1] + workG[gi + 1] + workG[gi - winW] + workG[gi + winW]);
      const mB = 0.25 * (workB[gi - 1] + workB[gi + 1] + workB[gi - winW] + workB[gi + winW]);
      const maxNbrJump = Math.max(Math.abs(lC - lL), Math.abs(lC - lR), Math.abs(lC - lU), Math.abs(lC - lD));
      if (Math.abs(hp) <= 6 && maxNbrJump <= 10) {
        extGrainR.push(workR[gi] - mR);
        extGrainG.push(workG[gi] - mG);
        extGrainB.push(workB[gi] - mB);
      }
    }
  }

  let ringHfStd = 1.6;
  if (extHfVals.length > 8) {
    const sExt = Float32Array.from(extHfVals).sort();
    ringHfStd = Math.max(0.8, sExt[Math.floor(sExt.length * 0.68)] * 1.48);
  }

  let maskHfSq = 0, maskHfCnt = 0;
  for (let py = 1; py < bh - 1; py++) {
    const gy = by0 + py;
    const gRow = gy * winW;
    const hRow = py * bw;
    for (let px = 1; px < bw - 1; px++) {
      const gx = bx0 + px;
      const gi = gRow + gx;
      if (!effMask[gi] || alphaMap[gi] <= 0.16) continue;
      const hi = hRow + px;
      // Ignore sharp structural step edges already present in harm.l
      const hStep = Math.max(
        Math.abs(harm.l[hi] - harm.l[hi - 1]),
        Math.abs(harm.l[hi] - harm.l[hi + 1]),
        Math.abs(harm.l[hi] - harm.l[hi - bw]),
        Math.abs(harm.l[hi] - harm.l[hi + bw])
      );
      if (hStep > 10) continue;
      const dL =
        0.299 * (workR[gi] - lfCacheR[hi]) +
        0.587 * (workG[gi] - lfCacheG[hi]) +
        0.114 * (workB[gi] - lfCacheB[hi]);
      maskHfSq += dL * dL;
      maskHfCnt++;
    }
  }
  const maskHfStd = maskHfCnt > 8 ? Math.sqrt(maskHfSq / maskHfCnt) : ringHfStd;
  const excessNoiseFactor = maskHfStd / Math.max(0.9, ringHfStd);

  // Measure alpha gradient so steep star contour pixels are seamlessly unified with natural surrounding grain
  const grainLen = extGrainR.length;
  const rng = createSeededRng(((winW * 73856093) ^ (winH * 19349663) ^ Math.round(lr * 83492791)) >>> 0);

  if (texGate > 0 && excessNoiseFactor > 1.28) {
    const targetRatio = Math.min(1, Math.max(0.06, (ringHfStd * 1.08) / maskHfStd));
    const compSeverity = Math.min(1, (excessNoiseFactor - 1.25) / 1.15);

    for (let py = 0; py < bh; py++) {
      const gy = by0 + py;
      const gRow = gy * winW;
      const hRow = py * bw;
      for (let px = 0; px < bw; px++) {
        const gx = bx0 + px;
        const gi = gRow + gx;
        const a = alphaMap[gi];
        if (!effMask[gi] || a <= 0.012) continue;

        const hi = hRow + px;
        const strength = Math.min(1, 0.25 + a * 0.95) * texGate;
        const keep = 1 - strength * (1 - targetRatio);

        const dampedR = lfCacheR[hi] + (workR[gi] - lfCacheR[hi]) * keep;
        const dampedG = lfCacheG[hi] + (workG[gi] - lfCacheG[hi]) * keep;
        const dampedB = lfCacheB[hi] + (workB[gi] - lfCacheB[hi]) * keep;

        // Blend degraded high-alpha / noisy cores smoothly toward harm + sampled exterior micro-grain
        // so both ±25 compression speckles AND faint residual silhouettes vanish completely
        const synthW = texGate * compSeverity * Math.min(0.94, Math.max(0, (a - 0.16) / 0.44));
        let gOffR = 0, gOffG = 0, gOffB = 0;
        if (grainLen > 0) {
          const gIdx = Math.floor(rng() * grainLen);
          gOffR = extGrainR[gIdx];
          gOffG = extGrainG[gIdx];
          gOffB = extGrainB[gIdx];
        }
        const synthR = harm.r[hi] + gOffR;
        const synthG = harm.g[hi] + gOffG;
        const synthB = harm.b[hi] + gOffB;

        workR[gi] = dampedR * (1 - synthW) + synthR * synthW;
        workG[gi] = dampedG * (1 - synthW) + synthG * synthW;
        workB[gi] = dampedB * (1 - synthW) + synthB * synthW;
      }
    }
  }

  // Step B: Contour Gradient & Rim Hairline Elimination
  // Detects the actual steep star edge (|grad(alpha)|) as well as the outer alpha roll-off without touching crisp a=0 exterior/grid pixels
  const edgeStrength = new Float32Array(total);
  for (let y = 2; y < winH - 2; y++) {
    const row = y * winW;
    for (let x = 2; x < winW - 2; x++) {
      const idx = row + x;
      const a = alphaMap[idx];
      if (!effMask[idx] || a <= 0.012) continue;

      const gradA = Math.hypot(
        alphaMap[idx + 1] - alphaMap[idx - 1],
        alphaMap[idx + winW] - alphaMap[idx - winW]
      ) * 0.5;

      let minDist = 99;
      for (let oy = -2; oy <= 2; oy++) {
        for (let ox = -2; ox <= 2; ox++) {
          if (ox === 0 && oy === 0) continue;
          if (alphaMap[idx + oy * winW + ox] <= 0.02) {
            const d = Math.hypot(ox, oy);
            if (d < minDist) minDist = d;
          }
        }
      }

      if (gradA > 0.08 || minDist <= 1.45) {
        edgeStrength[idx] = 0.85;
      } else if (gradA > 0.035 || minDist <= 2.25) {
        edgeStrength[idx] = 0.55;
      }
    }
  }

  // Suppress hairline contour seams directly against harmonic continuation + exterior grain on smooth/moderate scenes
  if (texGate > 0.25) {
    for (let py = 0; py < bh; py++) {
      const gy = by0 + py;
      const gRow = gy * winW;
      const hRow = py * bw;
      for (let px = 0; px < bw; px++) {
        const gx = bx0 + px;
        const gi = gRow + gx;
        const ew = edgeStrength[gi];
        if (ew <= 0) continue;
        const hi = hRow + px;
        const diffL = Math.abs(
          0.299 * (workR[gi] - harm.r[hi]) +
          0.587 * (workG[gi] - harm.g[hi]) +
          0.114 * (workB[gi] - harm.b[hi])
        );
        // Only suppress faint hairline edge offsets (<= 14 levels) or noisy compression edges; preserve strong grid/object edges (> 14 on clean images)
        if (diffL <= 14 || excessNoiseFactor > 1.28) {
          let gOffR = 0, gOffG = 0, gOffB = 0;
          if (grainLen > 0) {
            const gIdx = Math.floor(rng() * grainLen);
            gOffR = extGrainR[gIdx] * 0.75;
            gOffG = extGrainG[gIdx] * 0.75;
            gOffB = extGrainB[gIdx] * 0.75;
          }
          const blend = ew * texGate * (excessNoiseFactor > 1.28 ? 0.92 : 0.85);
          workR[gi] = workR[gi] * (1 - blend) + (harm.r[hi] + gOffR) * blend;
          workG[gi] = workG[gi] * (1 - blend) + (harm.g[hi] + gOffG) * blend;
          workB[gi] = workB[gi] * (1 - blend) + (harm.b[hi] + gOffB) * blend;
        }
      }
    }
  }

  // Closed-Loop White-Rim & Dark-Tip Guard inside effMask near active sparkle pixels:
  // Eliminates ANY remaining bright white border OR H.264 dark ringing / undershoot tips
  const nearActiveAlpha = new Uint8Array(total);
  for (let y = 0; y < winH; y++) {
    const row = y * winW;
    for (let x = 0; x < winW; x++) {
      const idx = row + x;
      if (alphaMap[idx] <= 0.035) continue;
      const yMin = Math.max(0, y - 4), yMax = Math.min(winH - 1, y + 4);
      const xMin = Math.max(0, x - 4), xMax = Math.min(winW - 1, x + 4);
      for (let ny = yMin; ny <= yMax; ny++) {
        const nRow = ny * winW;
        for (let nx = xMin; nx <= xMax; nx++) {
          if ((nx - x) * (nx - x) + (ny - y) * (ny - y) <= 18) {
            nearActiveAlpha[nRow + nx] = 1;
          }
        }
      }
    }
  }

  const modifiedMask = new Uint8Array(total);
  const posGuard = Math.max(11, ringHfStd * 3.4, ringCurv * 2.5);
  const negGuard = Math.max(6.5, ringHfStd * 2.4, ringCurv * 2.0);
  const darkRingGuard = Math.max(5.5, ringHfStd * 2.2, ringCurv * 2.0);

  for (let py = 0; py < bh; py++) {
    const gy = by0 + py;
    const gRow = gy * winW;
    const hRow = py * bw;
    for (let px = 0; px < bw; px++) {
      const gx = bx0 + px;
      const gi = gRow + gx;
      if (!effMask[gi]) continue;
      const a = alphaMap[gi];
      if (a <= 0.005 && !nearActiveAlpha[gi]) continue;

      const hi = hRow + px;
      const hL = harm.l[hi];
      const p4 = gi * 4;
      const origL = 0.299 * origData[p4] + 0.587 * origData[p4 + 1] + 0.114 * origData[p4 + 2];
      const workL = 0.299 * workR[gi] + 0.587 * workG[gi] + 0.114 * workB[gi];

      const resSigned = isLightLogo ? workL - hL : hL - workL;
      const origResSigned = isLightLogo ? origL - hL : hL - origL;

      let pull = 0;
      const activeNegGuard = edgeStrength[gi] > 0 && texGate > 0.5 ? Math.min(negGuard, 4.0) : negGuard;
      if (texGate > 0.25 && resSigned > posGuard && origResSigned > 7) {
        // Residual unremoved bright border/rim on non-oscillating backgrounds
        const excessFrac = (resSigned - posGuard * 0.4) / Math.max(8, resSigned);
        pull = texGate * Math.min(0.97, Math.max(0.55, excessFrac));
      } else if (texGate > 0.25 && a > 0.005 && resSigned < -activeNegGuard) {
        // Reverse-alpha dark overshoot
        pull = texGate * Math.min(0.96, (-resSigned - activeNegGuard * 0.45) / Math.max(6, -resSigned));
      } else if (a <= 0.005 && nearActiveAlpha[gi] && texGate > 0.3 && resSigned < -darkRingGuard) {
        // H.264 dark ringing trench outside bright contour
        pull = Math.min(0.94, texGate * (-resSigned - darkRingGuard * 0.4) / Math.max(6, -resSigned));
      }

      if (pull > 0.01) {
        let gOffR = 0, gOffG = 0, gOffB = 0;
        if (grainLen > 0) {
          const gIdx = Math.floor(rng() * grainLen);
          gOffR = extGrainR[gIdx];
          gOffG = extGrainG[gIdx];
          gOffB = extGrainB[gIdx];
        }
        workR[gi] = workR[gi] * (1 - pull) + (harm.r[hi] + gOffR) * pull;
        workG[gi] = workG[gi] * (1 - pull) + (harm.g[hi] + gOffG) * pull;
        workB[gi] = workB[gi] * (1 - pull) + (harm.b[hi] + gOffB) * pull;
        modifiedMask[gi] = 1;
      }
    }
  }

  // Write final unclamped floats to Uint8ClampedArray once
  for (let py = 0; py < bh; py++) {
    const gRow = (by0 + py) * winW;
    for (let px = 0; px < bw; px++) {
      const gi = gRow + (bx0 + px);
      if (alphaMap[gi] <= 0.005 && !modifiedMask[gi]) continue;
      const p4 = gi * 4;
      out[p4] = clampByte(Math.round(workR[gi]));
      out[p4 + 1] = clampByte(Math.round(workG[gi]));
      out[p4 + 2] = clampByte(Math.round(workB[gi]));
      out[p4 + 3] = origData[p4 + 3];
    }
  }

  // Same-Surface Perimeter Dark-Valley & Bright-Rim Repair for multi-edge scenes:
  // Eliminates any 1-2px dark brown outline (or residual white edge) along star contour arcs & tips
  // by snapping valley/spike outliers to matching opposite non-contour references on the same surface layer.
  if (harmIsMultiEdge) {
    const outPass = new Uint8ClampedArray(out);
    const axes: Array<[number, number]> = [[1, 0], [0, 1], [1, 1], [1, -1]];
    // Strictly mark ONLY the contour band (edgeStrength > 0) — NEVER interior pixels
    const isContourPx = (idx: number) => edgeStrength[idx] > 0;

    for (let pass = 0; pass < 2; pass++) {
      const src = pass % 2 === 0 ? out : outPass;
      const dst = pass % 2 === 0 ? outPass : out;
      if (pass === 0) dst.set(src);

      for (let py = 0; py < bh; py++) {
        const gy = by0 + py;
        const gRow = gy * winW;
        for (let px = 0; px < bw; px++) {
          const gx = bx0 + px;
          const gi = gRow + gx;
          if (!effMask[gi]) continue;
          const p4 = gi * 4;
          const curL = 0.299 * src[p4] + 0.587 * src[p4 + 1] + 0.114 * src[p4 + 2];
          const inContour = isContourPx(gi);
          // Also check immediate 1px outer border next to active alpha for WebP dark ringing
          let nearBorder = false;
          if (!inContour && alphaMap[gi] <= 0.005) {
            nearBorder =
              (gx > 0 && alphaMap[gi - 1] > 0.02) ||
              (gx < winW - 1 && alphaMap[gi + 1] > 0.02) ||
              (gy > 0 && alphaMap[gi - winW] > 0.02) ||
              (gy < winH - 1 && alphaMap[gi + winW] > 0.02);
          }
          if (!inContour && !nearBorder) {
            dst[p4] = src[p4]; dst[p4 + 1] = src[p4 + 1]; dst[p4 + 2] = src[p4 + 2];
            continue;
          }

          let bestDiff = 999;
          let bestMinL = curL;
          let bestMaxL = curL;
          let anyAxisMaxL = -1;
          let bestRefR = src[p4];
          let bestRefG = src[p4 + 1];
          let bestRefB = src[p4 + 2];

          for (const [ux, uy] of axes) {
            const perpShifts = ux === 0 || uy === 0 ? [0, -1, 1] : [0];
            let mIdx = -1, mDist = 99;
            let pIdx = -1, pDist = 99;
            for (let d = 1; d <= 9; d++) {
              const mx = gx - ux * d;
              const my = gy - uy * d;
              if (mx >= 0 && mx < winW && my >= 0 && my < winH) {
                const mi = my * winW + mx;
                if (!isContourPx(mi) && (alphaMap[mi] <= 0.005 || d >= 2)) {
                  mIdx = mi; mDist = d; break;
                }
              }
            }
            for (let d = 1; d <= 9; d++) {
              const nx = gx + ux * d;
              const ny = gy + uy * d;
              if (nx >= 0 && nx < winW && ny >= 0 && ny < winH) {
                const ni = ny * winW + nx;
                if (!isContourPx(ni) && (alphaMap[ni] <= 0.005 || d >= 2)) {
                  pIdx = ni; pDist = d; break;
                }
              }
            }
            if (mIdx < 0 || pIdx < 0) continue;

            // Allow ±1px perpendicular alignment on slanted shelves
            const mMy = (mIdx / winW) | 0;
            const mMx = mIdx - mMy * winW;
            const pPy = (pIdx / winW) | 0;
            const pPx = pIdx - pPy * winW;

            for (const sM of perpShifts) {
              const smx = mMx + (ux === 0 ? sM : 0);
              const smy = mMy + (uy === 0 ? sM : 0);
              if (smx < 0 || smx >= winW || smy < 0 || smy >= winH) continue;
              const smi = smy * winW + smx;
              if (isContourPx(smi)) continue;
              const m4 = smi * 4;
              const lM = 0.299 * src[m4] + 0.587 * src[m4 + 1] + 0.114 * src[m4 + 2];

              for (const sP of perpShifts) {
                if (sM !== 0 && sP !== 0 && Math.abs(sM - sP) > 1) continue;
                const spx = pPx + (ux === 0 ? sP : 0);
                const spy = pPy + (uy === 0 ? sP : 0);
                if (spx < 0 || spx >= winW || spy < 0 || spy >= winH) continue;
                const spi = spy * winW + spx;
                if (isContourPx(spi)) continue;
                const n4 = spi * 4;
                const lP = 0.299 * src[n4] + 0.587 * src[n4 + 1] + 0.114 * src[n4 + 2];
                const rawDiff = Math.abs(lM - lP);
                const pairDiff = rawDiff + (Math.abs(sM) + Math.abs(sP)) * 1.2;
                if (rawDiff <= 22) {
                  anyAxisMaxL = Math.max(anyAxisMaxL, lM, lP);
                }
                if (pairDiff < bestDiff) {
                  bestDiff = pairDiff;
                  bestMinL = Math.min(lM, lP);
                  bestMaxL = Math.max(lM, lP);
                  const wM = 1 / Math.max(1, mDist);
                  const wP = 1 / Math.max(1, pDist);
                  const wSum = wM + wP;
                  bestRefR = (src[m4] * wM + src[n4] * wP) / wSum;
                  bestRefG = (src[m4 + 1] * wM + src[n4 + 1] * wP) / wSum;
                  bestRefB = (src[m4 + 2] * wM + src[n4 + 2] * wP) / wSum;
                }
              }
            }
          }

          let healW = 0;
          if (bestDiff <= 22) {
            const origL = 0.299 * origData[p4] + 0.587 * origData[p4 + 1] + 0.114 * origData[p4 + 2];
            const dipThresh = inContour ? 1.5 : 3.5;
            if (curL < bestMinL - dipThresh && origL <= bestMaxL + 12) {
              healW = Math.min(1.0, (inContour ? 0.65 : 0.5) + (bestMinL - curL) / 5.5);
            } else if (inContour && curL > (anyAxisMaxL >= 0 ? anyAxisMaxL : bestMaxL) + 4.5) {
              const capMax = anyAxisMaxL >= 0 ? anyAxisMaxL : bestMaxL;
              healW = Math.min(0.95, 0.45 + (curL - capMax - 4.5) / 8.0);
            }
          }

          dst[p4] = clampByte(Math.round(src[p4] * (1 - healW) + bestRefR * healW));
          dst[p4 + 1] = clampByte(Math.round(src[p4 + 1] * (1 - healW) + bestRefG * healW));
          dst[p4 + 2] = clampByte(Math.round(src[p4 + 2] * (1 - healW) + bestRefB * healW));
        }
      }
    }
  }

  // Light 2-pass edge-aware contour feathering strictly for active alpha contour pixels:
  // Uses harm.l guidance on compressed smooth scenes OR Step-A self-bilateral luma guidance on multi-edge scenes.
  if ((texGate > 0.25 && excessNoiseFactor > 1.28) || harmIsMultiEdge) {
    const passBuf = new Uint8ClampedArray(out);
    const passes = 2;
    for (let pass = 0; pass < passes; pass++) {
      const src = pass % 2 === 0 ? out : passBuf;
      const dst = pass % 2 === 0 ? passBuf : out;
      for (let y = 1; y < winH - 1; y++) {
        const row = y * winW;
        for (let x = 1; x < winW - 1; x++) {
          const idx = row + x;
          const ew = edgeStrength[idx] * (harmIsMultiEdge ? 0.42 : 0.45);
          if (ew <= 0) continue;
          const p4 = idx * 4;
          const hpx = x - bx0;
          const hpy = y - by0;
          const centerGuideL =
            !harmIsMultiEdge && hpx >= 0 && hpx < bw && hpy >= 0 && hpy < bh
              ? harm.l[hpy * bw + hpx]
              : 0.299 * src[p4] + 0.587 * src[p4 + 1] + 0.114 * src[p4 + 2];
          let sumR = 0, sumG = 0, sumB = 0, sumW = 0;
          for (let oy = -1; oy <= 1; oy++) {
            for (let ox = -1; ox <= 1; ox++) {
              if (ox === 0 && oy === 0) continue;
              const ni = idx + oy * winW + ox;
              const n4 = ni * 4;
              const spatialW = (ox === 0 || oy === 0) ? 1.0 : 0.707;
              const cleanPrior = alphaMap[ni] <= 0.02 ? 2.5 : (edgeStrength[ni] === 0 ? 1.6 : 0.8);
              const nhx = x + ox - bx0;
              const nhy = y + oy - by0;
              const nbGuideL =
                !harmIsMultiEdge && nhx >= 0 && nhx < bw && nhy >= 0 && nhy < bh
                  ? harm.l[nhy * bw + nhx]
                  : 0.299 * src[n4] + 0.587 * src[n4 + 1] + 0.114 * src[n4 + 2];
              const edgeDiff = nbGuideL - centerGuideL;
              const harmEdgeW = Math.exp(-(edgeDiff * edgeDiff) / (harmIsMultiEdge ? 128 : 144));
              const w = cleanPrior * spatialW * harmEdgeW;
              sumR += src[n4] * w;
              sumG += src[n4 + 1] * w;
              sumB += src[n4 + 2] * w;
              sumW += w;
            }
          }
          if (sumW > 0) {
            dst[p4] = clampByte(Math.round(src[p4] * (1 - ew) + (sumR / sumW) * ew));
            dst[p4 + 1] = clampByte(Math.round(src[p4 + 1] * (1 - ew) + (sumG / sumW) * ew));
            dst[p4 + 2] = clampByte(Math.round(src[p4 + 2] * (1 - ew) + (sumB / sumW) * ew));
          }
        }
      }
    }
  }

  return out;
}

/**
 * Criminisi-style texture-preserving exemplar inpainting (for opaque marks or manual brush overrides).
 */
export function findBestPatch(
  workData: Uint8ClampedArray,
  luma: Float32Array,
  winW: number,
  tx: number,
  ty: number,
  knownOffsetsX: Int8Array,
  knownOffsetsY: Int8Array,
  knownR: Uint8Array,
  knownG: Uint8Array,
  knownB: Uint8Array,
  knownL: Float32Array,
  knownCount: number,
  candidatesX: Int16Array,
  candidatesY: Int16Array,
  candCount: number
): { sx: number; sy: number; cost: number } {
  let bestIdx = 0;
  let bestCost = 1e30;

  for (let c = 0; c < candCount; c++) {
    const sx = candidatesX[c];
    const sy = candidatesY[c];
    const ddx = sx - tx;
    const ddy = sy - ty;
    let cost = (ddx * ddx + ddy * ddy) * 0.10;
    if (cost >= bestCost) continue;

    for (let k = 0; k < knownCount; k++) {
      const px = sx + knownOffsetsX[k];
      const py = sy + knownOffsetsY[k];
      const pIdx = py * winW + px;
      const dl = luma[pIdx] - knownL[k];
      const p4 = pIdx * 4;
      const dr = workData[p4] - knownR[k];
      const dg = workData[p4 + 1] - knownG[k];
      const db = workData[p4 + 2] - knownB[k];
      cost += dl * dl * 2 + dr * dr + dg * dg + db * db;
      if (cost >= bestCost) break;
    }

    if (cost < bestCost) {
      bestCost = cost;
      bestIdx = c;
    }
  }

  return { sx: candidatesX[bestIdx], sy: candidatesY[bestIdx], cost: bestCost };
}

export function criminisiInpaint(
  srcData: Uint8ClampedArray,
  winW: number,
  winH: number,
  binaryMask: Uint8Array,
  seed = 1337
): { filledData: Uint8ClampedArray; maskCount: number; steps: number } {
  const total = winW * winH;
  const work = new Uint8ClampedArray(srcData);
  const luma = new Float32Array(total);
  const known = new Uint8Array(total);
  const conf = new Float32Array(total);

  let minMx = winW, minMy = winH, maxMx = -1, maxMy = -1, maskCount = 0;

  for (let y = 0; y < winH; y++) {
    const row = y * winW;
    for (let x = 0; x < winW; x++) {
      const idx = row + x;
      const p4 = idx * 4;
      luma[idx] = 0.299 * work[p4] + 0.587 * work[p4 + 1] + 0.114 * work[p4 + 2];
      if (binaryMask[idx]) {
        known[idx] = 0;
        conf[idx] = 0;
        maskCount++;
        if (x < minMx) minMx = x;
        if (x > maxMx) maxMx = x;
        if (y < minMy) minMy = y;
        if (y > maxMy) maxMy = y;
      } else {
        known[idx] = 1;
        conf[idx] = 1;
      }
    }
  }

  if (maskCount === 0) return { filledData: work, maskCount: 0, steps: 0 };

  const maskW = maxMx - minMx + 1;
  const maskH = maxMy - minMy + 1;
  const patchSize = maskCount < 1600 || Math.max(maskW, maskH) < 52 ? 5 : maskCount < 3600 || Math.max(maskW, maskH) < 76 ? 7 : 9;
  const halfP = patchSize >> 1;

  const stride = winW + 1;
  const sat = new Int32Array(stride * (winH + 1));
  for (let y = 0; y < winH; y++) {
    let rowSum = 0;
    const mRow = y * winW;
    const curRow = (y + 1) * stride;
    const prevRow = y * stride;
    for (let x = 0; x < winW; x++) {
      rowSum += binaryMask[mRow + x];
      sat[curRow + x + 1] = sat[prevRow + x + 1] + rowSum;
    }
  }

  // Keep candidate source patches within a tight local neighborhood around the mask
  // so distant unrelated objects (e.g. bright objects across a wall) are never pulled in
  const localRadius = Math.max(24, Math.round(Math.max(maskW, maskH) * 0.9));
  const locX1 = Math.max(halfP, minMx - localRadius);
  const locX2 = Math.min(winW - 1 - halfP, maxMx + localRadius);
  const locY1 = Math.max(halfP, minMy - localRadius);
  const locY2 = Math.min(winH - 1 - halfP, maxMy + localRadius);

  const validX: number[] = [];
  const validY: number[] = [];
  const alignedX: number[] = [];
  const alignedY: number[] = [];
  for (let y = locY1; y <= locY2; y++) {
    for (let x = locX1; x <= locX2; x++) {
      const x1 = x - halfP, y1 = y - halfP, x2 = x + halfP + 1, y2 = y + halfP + 1;
      const sum = sat[y2 * stride + x2] - sat[y1 * stride + x2] - sat[y2 * stride + x1] + sat[y1 * stride + x1];
      if (sum === 0) {
        validX.push(x);
        validY.push(y);
        if ((y >= minMy - halfP - 1 && y <= maxMy + halfP + 1) || (x >= minMx - halfP - 1 && x <= maxMx + halfP + 1)) {
          alignedX.push(x);
          alignedY.push(y);
        }
      }
    }
  }
  if (validX.length < 40) {
    validX.length = 0;
    validY.length = 0;
    alignedX.length = 0;
    alignedY.length = 0;
    for (let y = halfP; y < winH - halfP; y++) {
      for (let x = halfP; x < winW - halfP; x++) {
        const x1 = x - halfP, y1 = y - halfP, x2 = x + halfP + 1, y2 = y + halfP + 1;
        const sum = sat[y2 * stride + x2] - sat[y1 * stride + x2] - sat[y2 * stride + x1] + sat[y1 * stride + x1];
        if (sum === 0) {
          validX.push(x);
          validY.push(y);
          if ((y >= minMy - halfP - 1 && y <= maxMy + halfP + 1) || (x >= minMx - halfP - 1 && x <= maxMx + halfP + 1)) {
            alignedX.push(x);
            alignedY.push(y);
          }
        }
      }
    }
  }

  if (validX.length === 0) {
    throw new Error('No valid source patches available around mask');
  }

  const rng = createSeededRng(seed);
  const maskCenterX = (minMx + maxMx) * 0.5;
  const maskCenterY = (minMy + maxMy) * 0.5;

  const validOrder = new Int32Array(validX.length);
  for (let i = 0; i < validX.length; i++) validOrder[i] = i;
  validOrder.sort((a, b) => {
    const da = (validX[a] - maskCenterX) ** 2 + (validY[a] - maskCenterY) ** 2;
    const db = (validX[b] - maskCenterX) ** 2 + (validY[b] - maskCenterY) ** 2;
    return da - db;
  });

  const sortedValidX = new Int16Array(validX.length);
  const sortedValidY = new Int16Array(validX.length);
  for (let i = 0; i < validX.length; i++) {
    sortedValidX[i] = validX[validOrder[i]];
    sortedValidY[i] = validY[validOrder[i]];
  }

  // Deterministically keep closest row/col aligned patches so horizontal/vertical edges (shelves, frames) align seamlessly
  const alignedOrder = new Int32Array(alignedX.length);
  for (let i = 0; i < alignedX.length; i++) alignedOrder[i] = i;
  alignedOrder.sort((a, b) => {
    const da = (alignedX[a] - maskCenterX) ** 2 + (alignedY[a] - maskCenterY) ** 2;
    const db = (alignedX[b] - maskCenterX) ** 2 + (alignedY[b] - maskCenterY) ** 2;
    return da - db;
  });
  const keepAligned = Math.min(260, alignedOrder.length);

  const maxPatchPixels = patchSize * patchSize;
  const knownOffsetsX = new Int8Array(maxPatchPixels);
  const knownOffsetsY = new Int8Array(maxPatchPixels);
  const knownR = new Uint8Array(maxPatchPixels);
  const knownG = new Uint8Array(maxPatchPixels);
  const knownB = new Uint8Array(maxPatchPixels);
  const knownL = new Float32Array(maxPatchPixels);

  const targetCands = Math.min(sortedValidX.length, 680);
  const candX = new Int16Array(targetCands);
  const candY = new Int16Array(targetCands);

  function sampleCandidates(): number {
    const totalValid = sortedValidX.length;
    if (totalValid <= targetCands) {
      for (let i = 0; i < totalValid; i++) {
        candX[i] = sortedValidX[i];
        candY[i] = sortedValidY[i];
      }
      return totalValid;
    }
    let outCount = 0;
    const alignedStep = keepAligned > 0 ? Math.max(1, Math.floor(alignedOrder.length / keepAligned)) : 1;
    for (let i = 0; i < alignedOrder.length && outCount < keepAligned; i += alignedStep) {
      const idx = alignedOrder[i];
      candX[outCount] = alignedX[idx];
      candY[outCount] = alignedY[idx];
      outCount++;
    }
    const rem = targetCands - outCount;
    const nearCount = Math.floor(rem * 0.65);
    const nearPool = Math.min(totalValid, Math.max(nearCount * 3, Math.floor(totalValid * 0.35)));
    const nearStep = nearCount > 0 ? nearPool / nearCount : 1;
    for (let i = 0; i < nearCount && outCount < targetCands; i++) {
      const pick = Math.min(nearPool - 1, Math.floor((i + rng()) * nearStep));
      candX[outCount] = sortedValidX[pick];
      candY[outCount] = sortedValidY[pick];
      outCount++;
    }
    const farCount = targetCands - outCount;
    const farSpan = totalValid - nearPool;
    if (farSpan > 0 && farCount > 0) {
      const farStep = farSpan / farCount;
      for (let i = 0; i < farCount && outCount < targetCands; i++) {
        const pick = Math.min(totalValid - 1, nearPool + Math.floor((i + rng()) * farStep));
        candX[outCount] = sortedValidX[pick];
        candY[outCount] = sortedValidY[pick];
        outCount++;
      }
    }
    return outCount;
  }

  const frontMinX = Math.max(halfP, minMx);
  const frontMaxX = Math.min(winW - 1 - halfP, maxMx);
  const frontMinY = Math.max(halfP, minMy);
  const frontMaxY = Math.min(winH - 1 - halfP, maxMy);
  const scanMinX = Math.max(0, minMx);
  const scanMaxX = Math.min(winW - 1, maxMx);
  const scanMinY = Math.max(0, minMy);
  const scanMaxY = Math.min(winH - 1, maxMy);

  let remaining = maskCount;
  let steps = 0;
  const maxSteps = Math.max(50, maskCount);

  while (remaining > 0 && steps < maxSteps) {
    steps++;
    let bestTx = -1, bestTy = -1, bestPriority = -1, bestConf = 0;

    for (let y = scanMinY; y <= scanMaxY; y++) {
      const row = y * winW;
      for (let x = scanMinX; x <= scanMaxX; x++) {
        const idx = row + x;
        if (known[idx]) continue;
        const kL = x > 0 ? known[idx - 1] : 0;
        const kR = x < winW - 1 ? known[idx + 1] : 0;
        const kU = y > 0 ? known[idx - winW] : 0;
        const kD = y < winH - 1 ? known[idx + winW] : 0;
        if ((kL | kR | kU | kD) === 0) continue;

        let cSum = 0, cTotal = 0;
        const py0 = Math.max(0, y - halfP), py1 = Math.min(winH - 1, y + halfP);
        const px0 = Math.max(0, x - halfP), px1 = Math.min(winW - 1, x + halfP);
        for (let py = py0; py <= py1; py++) {
          const pRow = py * winW;
          for (let px = px0; px <= px1; px++) {
            cSum += conf[pRow + px];
            cTotal++;
          }
        }
        const cVal = cSum / cTotal;

        let nx = kR - kL, ny = kD - kU;
        const nLen = Math.hypot(nx, ny) || 1;
        nx /= nLen;
        ny /= nLen;

        let maxGradMag = 0, bestGx = 0, bestGy = 0;
        for (let oy = -1; oy <= 1; oy++) {
          const gy = y + oy;
          if (gy <= 0 || gy >= winH - 1) continue;
          const gRow = gy * winW;
          for (let ox = -1; ox <= 1; ox++) {
            const gx = x + ox;
            if (gx <= 0 || gx >= winW - 1) continue;
            const gi = gRow + gx;
            if (known[gi] && known[gi - 1] && known[gi + 1] && known[gi - winW] && known[gi + winW]) {
              const dxL = (luma[gi + 1] - luma[gi - 1]) * 0.5;
              const dyL = (luma[gi + winW] - luma[gi - winW]) * 0.5;
              const mag = dxL * dxL + dyL * dyL;
              if (mag > maxGradMag) {
                maxGradMag = mag;
                bestGx = dxL;
                bestGy = dyL;
              }
            }
          }
        }

        const dataTerm = Math.abs(-bestGy * nx + bestGx * ny) / 255 + 0.08;
        const priority = (cVal + 0.02) * dataTerm;
        if (priority > bestPriority) {
          bestPriority = priority;
          bestTx = x;
          bestTy = y;
          bestConf = cVal;
        }
      }
    }

    if (bestTx === -1) break;

    const ctxX = Math.max(frontMinX, Math.min(frontMaxX, bestTx));
    const ctxY = Math.max(frontMinY, Math.min(frontMaxY, bestTy));

    let knownCount = 0;
    for (let dy = -halfP; dy <= halfP; dy++) {
      const py = ctxY + dy;
      if (py < 0 || py >= winH) continue;
      const pRow = py * winW;
      for (let dx = -halfP; dx <= halfP; dx++) {
        const px = ctxX + dx;
        if (px < 0 || px >= winW) continue;
        const pIdx = pRow + px;
        if (known[pIdx]) {
          knownOffsetsX[knownCount] = dx;
          knownOffsetsY[knownCount] = dy;
          const p4 = pIdx * 4;
          knownR[knownCount] = work[p4];
          knownG[knownCount] = work[p4 + 1];
          knownB[knownCount] = work[p4 + 2];
          knownL[knownCount] = luma[pIdx];
          knownCount++;
        }
      }
    }

    const candCount = sampleCandidates();
    const best = findBestPatch(
      work, luma, winW, ctxX, ctxY,
      knownOffsetsX, knownOffsetsY, knownR, knownG, knownB, knownL,
      knownCount, candX, candY, candCount
    );

    const newConf = Math.max(0.05, bestConf * 0.985);
    let filledNow = 0;
    for (let dy = -halfP; dy <= halfP; dy++) {
      const ty = ctxY + dy, sy = best.sy + dy;
      if (ty < 0 || ty >= winH || sy < 0 || sy >= winH) continue;
      const tRow = ty * winW, sRow = sy * winW;
      for (let dx = -halfP; dx <= halfP; dx++) {
        const tx = ctxX + dx, sx = best.sx + dx;
        if (tx < 0 || tx >= winW || sx < 0 || sx >= winW) continue;
        const tIdx = tRow + tx;
        if (known[tIdx]) continue;
        const sIdx = sRow + sx;
        const t4 = tIdx * 4, s4 = sIdx * 4;
        work[t4] = work[s4];
        work[t4 + 1] = work[s4 + 1];
        work[t4 + 2] = work[s4 + 2];
        luma[tIdx] = luma[sIdx];
        known[tIdx] = 1;
        conf[tIdx] = newConf;
        filledNow++;
      }
    }

    if (filledNow === 0) break;
    remaining -= filledNow;
  }

  return { filledData: work, maskCount, steps };
}

export function blendRegion(
  origData: Uint8ClampedArray,
  filledData: Uint8ClampedArray,
  winW: number,
  winH: number,
  binaryMask: Uint8Array,
  seed = 1337
): Uint8ClampedArray {
  const total = winW * winH;
  const out = new Uint8ClampedArray(origData);
  const INF = 99;
  const distIn = new Uint8Array(total);
  const distOut = new Uint8Array(total);

  for (let i = 0; i < total; i++) {
    if (binaryMask[i]) {
      distIn[i] = INF;
      distOut[i] = 0;
    } else {
      distIn[i] = 0;
      distOut[i] = INF;
    }
  }

  for (let y = 0; y < winH; y++) {
    const row = y * winW;
    for (let x = 0; x < winW; x++) {
      const idx = row + x;
      if (distIn[idx] > 0) {
        let v = distIn[idx];
        if (x > 0 && distIn[idx - 1] + 1 < v) v = distIn[idx - 1] + 1;
        if (y > 0 && distIn[idx - winW] + 1 < v) v = distIn[idx - winW] + 1;
        distIn[idx] = v;
      }
      if (distOut[idx] > 0) {
        let v = distOut[idx];
        if (x > 0 && distOut[idx - 1] + 1 < v) v = distOut[idx - 1] + 1;
        if (y > 0 && distOut[idx - winW] + 1 < v) v = distOut[idx - winW] + 1;
        distOut[idx] = v;
      }
    }
  }

  for (let y = winH - 1; y >= 0; y--) {
    const row = y * winW;
    for (let x = winW - 1; x >= 0; x--) {
      const idx = row + x;
      if (distIn[idx] > 0) {
        let v = distIn[idx];
        if (x < winW - 1 && distIn[idx + 1] + 1 < v) v = distIn[idx + 1] + 1;
        if (y < winH - 1 && distIn[idx + winW] + 1 < v) v = distIn[idx + winW] + 1;
        distIn[idx] = v;
      }
      if (distOut[idx] > 0) {
        let v = distOut[idx];
        if (x < winW - 1 && distOut[idx + 1] + 1 < v) v = distOut[idx + 1] + 1;
        if (y < winH - 1 && distOut[idx + winW] + 1 < v) v = distOut[idx + winW] + 1;
        distOut[idx] = v;
      }
    }
  }

  let outerR = 0, outerG = 0, outerB = 0, outerCount = 0;
  let innerR = 0, innerG = 0, innerB = 0, innerCount = 0;

  for (let i = 0; i < total; i++) {
    const p4 = i * 4;
    if (!binaryMask[i] && distOut[i] >= 1 && distOut[i] <= 3) {
      outerR += origData[p4]; outerG += origData[p4 + 1]; outerB += origData[p4 + 2]; outerCount++;
    } else if (binaryMask[i] && distIn[i] >= 1 && distIn[i] <= 3) {
      innerR += filledData[p4]; innerG += filledData[p4 + 1]; innerB += filledData[p4 + 2]; innerCount++;
    }
  }

  const clampShift = (d: number) => Math.max(-10, Math.min(10, d * 0.6));
  const shiftR = outerCount > 0 && innerCount > 0 ? clampShift(outerR / outerCount - innerR / innerCount) : 0;
  const shiftG = outerCount > 0 && innerCount > 0 ? clampShift(outerG / outerCount - innerG / innerCount) : 0;
  const shiftB = outerCount > 0 && innerCount > 0 ? clampShift(outerB / outerCount - innerB / innerCount) : 0;

  let ringHfSq = 0, ringHfCount = 0, fillHfSq = 0, fillHfCount = 0;
  for (let y = 1; y < winH - 1; y++) {
    const row = y * winW;
    for (let x = 1; x < winW - 1; x++) {
      const idx = row + x;
      const src = binaryMask[idx] ? filledData : origData;
      const p4 = idx * 4;
      const lum = 0.299 * src[p4] + 0.587 * src[p4 + 1] + 0.114 * src[p4 + 2];
      const lL = 0.299 * src[(idx - 1) * 4] + 0.587 * src[(idx - 1) * 4 + 1] + 0.114 * src[(idx - 1) * 4 + 2];
      const lR = 0.299 * src[(idx + 1) * 4] + 0.587 * src[(idx + 1) * 4 + 1] + 0.114 * src[(idx + 1) * 4 + 2];
      const lU = 0.299 * src[(idx - winW) * 4] + 0.587 * src[(idx - winW) * 4 + 1] + 0.114 * src[(idx - winW) * 4 + 2];
      const lD = 0.299 * src[(idx + winW) * 4] + 0.587 * src[(idx + winW) * 4 + 1] + 0.114 * src[(idx + winW) * 4 + 2];
      const hp = lum - 0.25 * (lL + lR + lU + lD);

      if (!binaryMask[idx] && distOut[idx] >= 2 && distOut[idx] <= 6) {
        ringHfSq += hp * hp; ringHfCount++;
      } else if (binaryMask[idx] && distIn[idx] >= 2) {
        fillHfSq += hp * hp; fillHfCount++;
      }
    }
  }

  const ringHfStd = ringHfCount > 8 ? Math.sqrt(ringHfSq / ringHfCount) : 0;
  const fillHfStd = fillHfCount > 8 ? Math.sqrt(fillHfSq / fillHfCount) : ringHfStd;
  const needsLightGrain = ringHfStd > 1.2 && fillHfStd < ringHfStd * 0.7;
  const grainAmp = needsLightGrain ? Math.min(3.0, (ringHfStd - fillHfStd) * 0.7) : 0;
  const rng = createSeededRng(seed ^ 0x9e3779b9);

  for (let i = 0; i < total; i++) {
    if (!binaryMask[i]) continue;
    const p4 = i * 4;
    const d = distIn[i];
    const alpha = d <= 1 ? 0.5 : d === 2 ? 0.88 : 1.0;

    const g = grainAmp > 0 ? (rng() * 2 - 1) * grainAmp : 0;
    const fr = clampByte(filledData[p4] + shiftR + g);
    const fg = clampByte(filledData[p4 + 1] + shiftG + g);
    const fb = clampByte(filledData[p4 + 2] + shiftB + g);

    const invA = 1 - alpha;
    out[p4] = Math.round(origData[p4] * invA + fr * alpha);
    out[p4 + 1] = Math.round(origData[p4 + 1] * invA + fg * alpha);
    out[p4 + 2] = Math.round(origData[p4 + 2] * invA + fb * alpha);
    out[p4 + 3] = origData[p4 + 3];
  }

  return out;
}

export function diffusionFallbackInpaint(
  origData: Uint8ClampedArray,
  winW: number,
  winH: number,
  binaryMask: Uint8Array,
  seed = 1337
): Uint8ClampedArray {
  const total = winW * winH;
  const out = new Uint8ClampedArray(origData);
  const maskedList: number[] = [];

  let ringR = 0, ringG = 0, ringB = 0, ringCount = 0;
  for (let y = 0; y < winH; y++) {
    const row = y * winW;
    for (let x = 0; x < winW; x++) {
      const idx = row + x;
      if (binaryMask[idx]) {
        maskedList.push(idx);
      } else {
        const adj =
          (x > 0 && binaryMask[idx - 1]) ||
          (x < winW - 1 && binaryMask[idx + 1]) ||
          (y > 0 && binaryMask[idx - winW]) ||
          (y < winH - 1 && binaryMask[idx + winW]);
        if (adj) {
          const p4 = idx * 4;
          ringR += origData[p4]; ringG += origData[p4 + 1]; ringB += origData[p4 + 2]; ringCount++;
        }
      }
    }
  }

  if (maskedList.length === 0) return out;
  const avgR = ringCount > 0 ? ringR / ringCount : 128;
  const avgG = ringCount > 0 ? ringG / ringCount : 128;
  const avgB = ringCount > 0 ? ringB / ringCount : 128;

  const bufR = new Float32Array(total);
  const bufG = new Float32Array(total);
  const bufB = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    if (binaryMask[i]) {
      bufR[i] = avgR; bufG[i] = avgG; bufB[i] = avgB;
    } else {
      const p4 = i * 4;
      bufR[i] = origData[p4]; bufG[i] = origData[p4 + 1]; bufB[i] = origData[p4 + 2];
    }
  }

  const maxX = winW - 1, maxY = winH - 1;
  const interiorList: number[] = [], edgeList: number[] = [];
  for (let k = 0; k < maskedList.length; k++) {
    const idx = maskedList[k];
    const py = (idx / winW) | 0;
    const px = idx - py * winW;
    if (px > 0 && px < maxX && py > 0 && py < maxY) interiorList.push(idx);
    else edgeList.push(idx);
  }
  const interiorOrder = new Int32Array(interiorList);
  const edgeOrder = new Int32Array(edgeList);

  for (let iter = 0; iter < 100; iter++) {
    const w = iter < 88 ? 1.65 : 1.0;
    const wQuarter = w * 0.25;
    const oneMinusW = 1.0 - w;

    for (let k = 0; k < interiorOrder.length; k++) {
      const idx = interiorOrder[k];
      bufR[idx] = bufR[idx] * oneMinusW + (bufR[idx - 1] + bufR[idx + 1] + bufR[idx - winW] + bufR[idx + winW]) * wQuarter;
      bufG[idx] = bufG[idx] * oneMinusW + (bufG[idx - 1] + bufG[idx + 1] + bufG[idx - winW] + bufG[idx + winW]) * wQuarter;
      bufB[idx] = bufB[idx] * oneMinusW + (bufB[idx - 1] + bufB[idx + 1] + bufB[idx - winW] + bufB[idx + winW]) * wQuarter;
    }

    for (let k = 0; k < edgeOrder.length; k++) {
      const idx = edgeOrder[k];
      const py = (idx / winW) | 0;
      const px = idx - py * winW;
      let sR = 0, sG = 0, sB = 0, cnt = 0;
      if (px > 0)    { const n = idx - 1;    sR += bufR[n]; sG += bufG[n]; sB += bufB[n]; cnt++; }
      if (px < maxX) { const n = idx + 1;    sR += bufR[n]; sG += bufG[n]; sB += bufB[n]; cnt++; }
      if (py > 0)    { const n = idx - winW; sR += bufR[n]; sG += bufG[n]; sB += bufB[n]; cnt++; }
      if (py < maxY) { const n = idx + winW; sR += bufR[n]; sG += bufG[n]; sB += bufB[n]; cnt++; }
      const inv = 1 / cnt;
      bufR[idx] += w * (sR * inv - bufR[idx]);
      bufG[idx] += w * (sG * inv - bufG[idx]);
      bufB[idx] += w * (sB * inv - bufB[idx]);
    }
  }

  const filled = new Uint8ClampedArray(origData);
  for (let k = 0; k < maskedList.length; k++) {
    const idx = maskedList[k];
    const p4 = idx * 4;
    filled[p4] = clampByte(Math.round(bufR[idx]));
    filled[p4 + 1] = clampByte(Math.round(bufG[idx]));
    filled[p4 + 2] = clampByte(Math.round(bufB[idx]));
  }
  return blendRegion(origData, filled, winW, winH, binaryMask, seed);
}

/**
 * Full image restoration orchestrator operating on full-image `Uint8ClampedArray`:
 * 1) Multi-scale, multi-margin + NCC bottom-right 25% detection (unless manual override is provided).
 * 2) If no watermark is detected (and manual override is off), returns untouched original image.
 * 3) Extracts ONLY the ~3x local region window and applies Reverse Alpha Blending + Micro-Inpainting
 *    (or Texture Patch / Fast Diffusion) and writes back seamlessly.
 */
export function removeImageWatermark(
  fullData: Uint8ClampedArray,
  W: number,
  H: number,
  params: RemovalParams = {}
): RemovalResult {
  const maskGrow = params.maskGrow ?? DEFAULT_MASK_GROW;
  const quality: RemovalQuality = params.quality ?? 'reverse-alpha';

  let region: DetectedRegion;
  if (params.manualRegion) {
    const mr = params.manualRegion;
    region = buildRegionFromBox(W, H, mr.x + mr.w * 0.5, mr.y + mr.h * 0.5, Math.max(mr.w, mr.h), 0.1, {
      detected: true,
      confidence: 1,
      sourceLabel: 'Manual override'
    });
  } else if (params.wm) {
    region = computeRegion(W, H, params.wm);
  } else {
    region = detectWatermarkRegion(fullData, W, H);
  }

  // If manual brush mask is provided, build region around painted bounding box and inpaint cleanly
  if (params.manualBrushMask) {
    const fullBrush = params.manualBrushMask;
    let minX = W, minY = H, maxX = -1, maxY = -1;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        if (fullBrush[row + x]) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX >= minX && maxY >= minY) {
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      region = buildRegionFromBox(W, H, minX + bw * 0.5, minY + bh * 0.5, Math.max(bw, bh), 0.15, {
        detected: true,
        confidence: 1,
        sourceLabel: 'Manual brush'
      });
      const { winX, winY, winW, winH } = region;
      const patchOrig = new Uint8ClampedArray(winW * winH * 4);
      const patchMask = new Uint8Array(winW * winH);
      for (let py = 0; py < winH; py++) {
        const srcRow = ((winY + py) * W + winX);
        const dstRow = py * winW;
        patchMask.set(fullBrush.subarray(srcRow, srcRow + winW), dstRow);
        patchOrig.set(fullData.subarray(srcRow * 4, (srcRow + winW) * 4), dstRow * 4);
      }
      const dilatedBrush = dilateMask(patchMask, winW, winH, Math.max(1, Math.min(4, maskGrow)));
      const seed = ((W * 73856093) ^ (H * 19349663) ^ 0x517cc1b7) >>> 0;
      let patchOut: Uint8ClampedArray;
      let usedFallback = false;
      let methodUsed = 'Manual brush · Texture patch';

      // Measure local outer-ring curvature around the brush to distinguish high-frequency woven textures
      // (which need Criminisi patch synthesis) from smooth/wood/shelf/wall edges (where structure-aware continuation shines).
      const bSmoothed = new Float32Array(winW * winH);
      for (let py = 1; py < winH - 1; py++) {
        const row = py * winW;
        for (let px = 1; px < winW - 1; px++) {
          let sL = 0;
          for (let oy = -1; oy <= 1; oy++) {
            for (let ox = -1; ox <= 1; ox++) {
              const p4 = ((py + oy) * winW + (px + ox)) * 4;
              sL += 0.299 * patchOrig[p4] + 0.587 * patchOrig[p4 + 1] + 0.114 * patchOrig[p4 + 2];
            }
          }
          bSmoothed[row + px] = sL / 9;
        }
      }
      const bCurvs: number[] = [];
      for (let py = 3; py < winH - 3; py++) {
        const row = py * winW;
        for (let px = 3; px < winW - 3; px++) {
          const idx = row + px;
          if (dilatedBrush[idx]) continue;
          const near =
            (px > 3 && dilatedBrush[idx - 4]) || (px < winW - 4 && dilatedBrush[idx + 4]) ||
            (py > 3 && dilatedBrush[idx - 4 * winW]) || (py < winH - 4 && dilatedBrush[idx + 4 * winW]);
          if (!near) continue;
          const cX = Math.abs(bSmoothed[idx] - 0.5 * (bSmoothed[idx - 3] + bSmoothed[idx + 3]));
          const cY = Math.abs(bSmoothed[idx] - 0.5 * (bSmoothed[idx - 3 * winW] + bSmoothed[idx + 3 * winW]));
          bCurvs.push(Math.sqrt(cX * cY) * 1.414);
        }
      }
      let brushRingCurv = 1.5;
      if (bCurvs.length > 6) {
        const sC = Float32Array.from(bCurvs).sort();
        brushRingCurv = sC[Math.floor(sC.length * 0.65)];
      }

      const harmCheck = computeHarmonicBackground(patchOrig, winW, winH, dilatedBrush, 0, 0, winW, winH, 44);
      const isDirStrong = harmCheck.dirMode !== 'iso' && harmCheck.aniso >= 2.8 && harmCheck.bestEdgeDiff <= 11.5;

      if (isDirStrong || brushRingCurv < 4.5) {
        patchOut = new Uint8ClampedArray(patchOrig);
        const grainR: number[] = [];
        const grainG: number[] = [];
        const grainB: number[] = [];
        for (let py = 1; py < winH - 1; py++) {
          for (let px = 1; px < winW - 1; px++) {
            const idx = py * winW + px;
            if (dilatedBrush[idx]) continue;
            const near =
              (px > 2 && dilatedBrush[idx - 3]) || (px < winW - 3 && dilatedBrush[idx + 3]) ||
              (py > 2 && dilatedBrush[idx - 3 * winW]) || (py < winH - 3 && dilatedBrush[idx + 3 * winW]);
            if (!near) continue;
            const p4 = idx * 4;
            const pL = (idx - 1) * 4, pR = (idx + 1) * 4, pU = (idx - winW) * 4, pD = (idx + winW) * 4;
            const mR = 0.25 * (patchOrig[pL] + patchOrig[pR] + patchOrig[pU] + patchOrig[pD]);
            const mG = 0.25 * (patchOrig[pL + 1] + patchOrig[pR + 1] + patchOrig[pU + 1] + patchOrig[pD + 1]);
            const mB = 0.25 * (patchOrig[pL + 2] + patchOrig[pR + 2] + patchOrig[pU + 2] + patchOrig[pD + 2]);
            const dMax = Math.max(Math.abs(patchOrig[p4] - mR), Math.abs(patchOrig[p4 + 1] - mG), Math.abs(patchOrig[p4 + 2] - mB));
            if (dMax <= 7) {
              grainR.push(patchOrig[p4] - mR);
              grainG.push(patchOrig[p4 + 1] - mG);
              grainB.push(patchOrig[p4 + 2] - mB);
            }
          }
        }
        const bRng = createSeededRng(seed);
        const gLen = grainR.length;
        const pLum = (idx: number) => {
          const p4 = idx * 4;
          return 0.299 * patchOrig[p4] + 0.587 * patchOrig[p4 + 1] + 0.114 * patchOrig[p4 + 2];
        };

        // Subpixel bilinear sample constrained to non-masked outer pixels when available
        const sampleUnmasked = (fx: number, fy: number): [number, number, number, number] => {
          const cx = Math.max(0, Math.min(winW - 1, fx));
          const cy = Math.max(0, Math.min(winH - 1, fy));
          const x0 = Math.floor(cx);
          const y0 = Math.floor(cy);
          const x1 = Math.min(winW - 1, x0 + 1);
          const y1 = Math.min(winH - 1, y0 + 1);
          const tx = cx - x0;
          const ty = cy - y0;
          const pts: Array<[number, number, number]> = [
            [x0, y0, (1 - tx) * (1 - ty)],
            [x1, y0, tx * (1 - ty)],
            [x0, y1, (1 - tx) * ty],
            [x1, y1, tx * ty]
          ];
          let wSum = 0, r = 0, g = 0, b = 0;
          for (const [qx, qy, w] of pts) {
            const qi = qy * winW + qx;
            if (dilatedBrush[qi]) continue;
            const q4 = qi * 4;
            r += patchOrig[q4] * w;
            g += patchOrig[q4 + 1] * w;
            b += patchOrig[q4 + 2] * w;
            wSum += w;
          }
          if (wSum > 0.01) {
            r /= wSum; g /= wSum; b /= wSum;
            return [r, g, b, 0.299 * r + 0.587 * g + 0.114 * b];
          }
          const fi = Math.round(cy) * winW + Math.round(cx);
          const f4 = fi * 4;
          const cr = patchOrig[f4], cg = patchOrig[f4 + 1], cb = patchOrig[f4 + 2];
          return [cr, cg, cb, 0.299 * cr + 0.587 * cg + 0.114 * cb];
        };

        // Precompute horizontal & vertical spans per pixel and find one coherent global perspective slope
        const total = winW * winH;
        const fillBufR = new Float32Array(total);
        const fillBufG = new Float32Array(total);
        const fillBufB = new Float32Array(total);
        const domHoriz = new Uint8Array(total);

        let globalSlopeH = 0;
        let globalSlopeV = 0;
        if (!isDirStrong) {
          let bestHGlob = 1e9;
          for (let k = -7; k <= 7; k++) {
            const m = k * 0.02;
            let errSum = 0;
            let errCnt = 0;
            for (let py = 1; py < winH - 1; py++) {
              const row = py * winW;
              let minX = winW, maxX = -1;
              for (let px = 1; px < winW - 1; px++) {
                if (dilatedBrush[row + px]) {
                  if (px < minX) minX = px;
                  if (px > maxX) maxX = px;
                }
              }
              if (maxX < minX) continue;
              const lx = Math.max(0, minX - 1);
              const rx = Math.min(winW - 1, maxX + 1);
              const midX = 0.5 * (lx + rx);
              const ly = Math.round(py + m * (lx - midX));
              const ry = Math.round(py + m * (rx - midX));
              if (ly < 0 || ly >= winH || ry < 0 || ry >= winH) continue;
              const lIdx = ly * winW + lx;
              const rIdx = ry * winW + rx;
              if (dilatedBrush[lIdx] || dilatedBrush[rIdx]) continue;
              errSum += Math.abs(pLum(lIdx) - pLum(rIdx));
              errCnt++;
            }
            if (errCnt > 2) {
              const sc = errSum / errCnt + Math.abs(m) * 10;
              if (sc < bestHGlob) {
                bestHGlob = sc;
                globalSlopeH = m;
              }
            }
          }

          let bestVGlob = 1e9;
          for (let k = -7; k <= 7; k++) {
            const m = k * 0.02;
            let errSum = 0;
            let errCnt = 0;
            for (let px = 1; px < winW - 1; px++) {
              let minY = winH, maxY = -1;
              for (let py = 1; py < winH - 1; py++) {
                if (dilatedBrush[py * winW + px]) {
                  if (py < minY) minY = py;
                  if (py > maxY) maxY = py;
                }
              }
              if (maxY < minY) continue;
              const ty = Math.max(0, minY - 1);
              const by = Math.min(winH - 1, maxY + 1);
              const midY = 0.5 * (ty + by);
              const tx = Math.round(px + m * (ty - midY));
              const bx = Math.round(px + m * (by - midY));
              if (tx < 0 || tx >= winW || bx < 0 || bx >= winW) continue;
              const tIdx = ty * winW + tx;
              const bIdx = by * winW + bx;
              if (dilatedBrush[tIdx] || dilatedBrush[bIdx]) continue;
              errSum += Math.abs(pLum(tIdx) - pLum(bIdx));
              errCnt++;
            }
            if (errCnt > 2) {
              const sc = errSum / errCnt + Math.abs(m) * 10;
              if (sc < bestVGlob) {
                bestVGlob = sc;
                globalSlopeV = m;
              }
            }
          }
        }

        for (let py = 0; py < winH; py++) {
          const row = py * winW;
          for (let px = 0; px < winW; px++) {
            const i = row + px;
            const p4 = i * 4;
            if (!dilatedBrush[i]) {
              fillBufR[i] = patchOrig[p4];
              fillBufG[i] = patchOrig[p4 + 1];
              fillBufB[i] = patchOrig[p4 + 2];
              continue;
            }
            let fillR = harmCheck.r[i];
            let fillG = harmCheck.g[i];
            let fillB = harmCheck.b[i];

            if (!isDirStrong) {
              let lx = px - 1;
              while (lx > 0 && dilatedBrush[row + lx]) lx--;
              let rx = px + 1;
              while (rx < winW - 1 && dilatedBrush[row + rx]) rx++;
              let ty = py - 1;
              while (ty > 0 && dilatedBrush[ty * winW + px]) ty--;
              let by = py + 1;
              while (by < winH - 1 && dilatedBrush[by * winW + px]) by++;

              // Axis 0: Horizontal (aligned with globalSlopeH)
              let hDiff = 999, predHR = fillR, predHG = fillG, predHB = fillB;
              if (!dilatedBrush[row + lx] && !dilatedBrush[row + rx]) {
                const tH = (px - lx) / Math.max(1, rx - lx);
                const lyF = py + globalSlopeH * (lx - px);
                const ryF = py + globalSlopeH * (rx - px);
                const sL = sampleUnmasked(lx, lyF);
                const sR = sampleUnmasked(rx, ryF);
                const sL0 = sampleUnmasked(lx, py);
                const sR0 = sampleUnmasked(rx, py);
                const dSlope = Math.hypot(sL[0] - sR[0], sL[1] - sR[1], sL[2] - sR[2]) * 0.58;
                const dFlat = Math.hypot(sL0[0] - sR0[0], sL0[1] - sR0[1], sL0[2] - sR0[2]) * 0.58;
                if (dSlope <= dFlat + 2.5) {
                  hDiff = dSlope;
                  predHR = sL[0] * (1 - tH) + sR[0] * tH;
                  predHG = sL[1] * (1 - tH) + sR[1] * tH;
                  predHB = sL[2] * (1 - tH) + sR[2] * tH;
                } else {
                  hDiff = dFlat;
                  predHR = sL0[0] * (1 - tH) + sR0[0] * tH;
                  predHG = sL0[1] * (1 - tH) + sR0[1] * tH;
                  predHB = sL0[2] * (1 - tH) + sR0[2] * tH;
                }
              }

              // Axis 1: Vertical (aligned with globalSlopeV)
              let vDiff = 999, predVR = fillR, predVG = fillG, predVB = fillB;
              if (!dilatedBrush[ty * winW + px] && !dilatedBrush[by * winW + px]) {
                const tV = (py - ty) / Math.max(1, by - ty);
                const txF = px + globalSlopeV * (ty - py);
                const bxF = px + globalSlopeV * (by - py);
                const sT = sampleUnmasked(txF, ty);
                const sB = sampleUnmasked(bxF, by);
                const sT0 = sampleUnmasked(px, ty);
                const sB0 = sampleUnmasked(px, by);
                const dSlope = Math.hypot(sT[0] - sB[0], sT[1] - sB[1], sT[2] - sB[2]) * 0.58;
                const dFlat = Math.hypot(sT0[0] - sB0[0], sT0[1] - sB0[1], sT0[2] - sB0[2]) * 0.58;
                if (dSlope <= dFlat + 2.5) {
                  vDiff = dSlope;
                  predVR = sT[0] * (1 - tV) + sB[0] * tV;
                  predVG = sT[1] * (1 - tV) + sB[1] * tV;
                  predVB = sT[2] * (1 - tV) + sB[2] * tV;
                } else {
                  vDiff = dFlat;
                  predVR = sT0[0] * (1 - tV) + sB0[0] * tV;
                  predVG = sT0[1] * (1 - tV) + sB0[1] * tV;
                  predVB = sT0[2] * (1 - tV) + sB0[2] * tV;
                }
              }

              // Axis 2: +45° diagonal (top-right <-> bottom-left)
              let d1Diff = 999, predD1R = fillR, predD1G = fillG, predD1B = fillB;
              let s1m = 1;
              while (px - s1m > 0 && py + s1m < winH - 1 && dilatedBrush[(py + s1m) * winW + (px - s1m)]) s1m++;
              let s1p = 1;
              while (px + s1p < winW - 1 && py - s1p > 0 && dilatedBrush[(py - s1p) * winW + (px + s1p)]) s1p++;
              const blIdx = (py + s1m) * winW + (px - s1m);
              const trIdx = (py - s1p) * winW + (px + s1p);
              if (
                px - s1m >= 0 && py + s1m < winH &&
                px + s1p < winW && py - s1p >= 0 &&
                !dilatedBrush[blIdx] && !dilatedBrush[trIdx]
              ) {
                const t1 = s1m / Math.max(1, s1m + s1p);
                const bl4 = blIdx * 4, tr4 = trIdx * 4;
                d1Diff = Math.hypot(patchOrig[bl4] - patchOrig[tr4], patchOrig[bl4 + 1] - patchOrig[tr4 + 1], patchOrig[bl4 + 2] - patchOrig[tr4 + 2]) * 0.58 + 2.0;
                predD1R = patchOrig[bl4] * (1 - t1) + patchOrig[tr4] * t1;
                predD1G = patchOrig[bl4 + 1] * (1 - t1) + patchOrig[tr4 + 1] * t1;
                predD1B = patchOrig[bl4 + 2] * (1 - t1) + patchOrig[tr4 + 2] * t1;
              }

              // Axis 3: -45° diagonal (top-left <-> bottom-right)
              let d2Diff = 999, predD2R = fillR, predD2G = fillG, predD2B = fillB;
              let s2m = 1;
              while (px - s2m > 0 && py - s2m > 0 && dilatedBrush[(py - s2m) * winW + (px - s2m)]) s2m++;
              let s2p = 1;
              while (px + s2p < winW - 1 && py + s2p < winH - 1 && dilatedBrush[(py + s2p) * winW + (px + s2p)]) s2p++;
              const tlIdx = (py - s2m) * winW + (px - s2m);
              const brIdx = (py + s2p) * winW + (px + s2p);
              if (
                px - s2m >= 0 && py - s2m >= 0 &&
                px + s2p < winW && py + s2p < winH &&
                !dilatedBrush[tlIdx] && !dilatedBrush[brIdx]
              ) {
                const t2 = s2m / Math.max(1, s2m + s2p);
                const tl4 = tlIdx * 4, br4 = brIdx * 4;
                d2Diff = Math.hypot(patchOrig[tl4] - patchOrig[br4], patchOrig[tl4 + 1] - patchOrig[br4 + 1], patchOrig[tl4 + 2] - patchOrig[br4 + 2]) * 0.58 + 2.0;
                predD2R = patchOrig[tl4] * (1 - t2) + patchOrig[br4] * t2;
                predD2G = patchOrig[tl4 + 1] * (1 - t2) + patchOrig[br4 + 1] * t2;
                predD2B = patchOrig[tl4 + 2] * (1 - t2) + patchOrig[br4 + 2] * t2;
              }

              const diffs = [hDiff, vDiff, d1Diff, d2Diff];
              const minD = Math.min(hDiff, vDiff, d1Diff, d2Diff);
              let bestAx = 0;
              for (let k = 1; k < 4; k++) {
                if (diffs[k] < diffs[bestAx]) bestAx = k;
              }
              domHoriz[i] = bestAx;

              const axisW = (d: number) => {
                if (d >= 900) return 0;
                let w = 1 / (d * d + 24);
                if (d > minD * 1.35 + 5) w *= 0.05;
                return w;
              };
              const wH = axisW(hDiff);
              const wV = axisW(vDiff);
              const wD1 = axisW(d1Diff);
              const wD2 = axisW(d2Diff);
              const wHarm = minD > 60 ? 0.0008 : 0.0001;
              const wTot = wH + wV + wD1 + wD2 + wHarm;
              if (wTot > 0) {
                fillR = (predHR * wH + predVR * wV + predD1R * wD1 + predD2R * wD2 + fillR * wHarm) / wTot;
                fillG = (predHG * wH + predVG * wV + predD1G * wD1 + predD2G * wD2 + fillG * wHarm) / wTot;
                fillB = (predHB * wH + predVB * wV + predD1B * wD1 + predD2B * wD2 + fillB * wHarm) / wTot;
              }
            }

            fillBufR[i] = fillR;
            fillBufG[i] = fillG;
            fillBufB[i] = fillB;
          }
        }

        // 1-pass tangential smoothing strictly along each pixel's winning fill axis to remove any 1px ray striping
        const smoothR = new Float32Array(fillBufR);
        const smoothG = new Float32Array(fillBufG);
        const smoothB = new Float32Array(fillBufB);
        if (!isDirStrong) {
          for (let py = 1; py < winH - 1; py++) {
            const row = py * winW;
            for (let px = 1; px < winW - 1; px++) {
              const i = row + px;
              if (!dilatedBrush[i]) continue;
              const ax = domHoriz[i];
              let li = i - 1;
              let ri = i + 1;
              if (ax === 0) {
                const ly = Math.max(0, Math.min(winH - 1, Math.round(py - globalSlopeH)));
                const ry = Math.max(0, Math.min(winH - 1, Math.round(py + globalSlopeH)));
                li = ly * winW + (px - 1);
                ri = ry * winW + (px + 1);
              } else if (ax === 1) {
                const tx = Math.max(0, Math.min(winW - 1, Math.round(px - globalSlopeV)));
                const bx = Math.max(0, Math.min(winW - 1, Math.round(px + globalSlopeV)));
                li = (py - 1) * winW + tx;
                ri = (py + 1) * winW + bx;
              } else if (ax === 2) {
                li = (py + 1) * winW + (px - 1);
                ri = (py - 1) * winW + (px + 1);
              } else {
                li = (py - 1) * winW + (px - 1);
                ri = (py + 1) * winW + (px + 1);
              }
              smoothR[i] = 0.25 * fillBufR[li] + 0.5 * fillBufR[i] + 0.25 * fillBufR[ri];
              smoothG[i] = 0.25 * fillBufG[li] + 0.5 * fillBufG[i] + 0.25 * fillBufG[ri];
              smoothB[i] = 0.25 * fillBufB[li] + 0.5 * fillBufB[i] + 0.25 * fillBufB[ri];
            }
          }
        }

        for (let py = 0; py < winH; py++) {
          const row = py * winW;
          for (let px = 0; px < winW; px++) {
            const i = row + px;
            if (!dilatedBrush[i]) continue;
            const p4 = i * 4;
            let gR = 0, gG = 0, gB = 0;
            if (gLen > 0) {
              const gi = Math.floor(bRng() * gLen);
              gR = grainR[gi]; gG = grainG[gi]; gB = grainB[gi];
            }
            patchOut[p4] = clampByte(Math.round(smoothR[i] + gR));
            patchOut[p4 + 1] = clampByte(Math.round(smoothG[i] + gG));
            patchOut[p4 + 2] = clampByte(Math.round(smoothB[i] + gB));
            patchOut[p4 + 3] = patchOrig[p4 + 3];
          }
        }
        methodUsed = isDirStrong ? 'Manual brush · Directional edge fill' : 'Manual brush · Structure-aware fill';
      } else {
        try {
          const { filledData } = criminisiInpaint(patchOrig, winW, winH, dilatedBrush, seed);
          patchOut = blendRegion(patchOrig, filledData, winW, winH, dilatedBrush, seed);
        } catch {
          patchOut = diffusionFallbackInpaint(patchOrig, winW, winH, dilatedBrush, seed);
          usedFallback = true;
          methodUsed = 'Done (fallback)';
        }
      }
      const outFull = new Uint8ClampedArray(fullData);
      for (let py = 0; py < winH; py++) {
        const dstByte = ((winY + py) * W + winX) * 4;
        const srcByte = py * winW * 4;
        outFull.set(patchOut.subarray(srcByte, srcByte + winW * 4), dstByte);
      }
      let maskPixels = 0;
      for (let i = 0; i < dilatedBrush.length; i++) maskPixels += dilatedBrush[i];
      return {
        outputData: outFull,
        alphaMap: new Float32Array(winW * winH),
        mask: dilatedBrush,
        region,
        usedFallback,
        maskPixels,
        methodUsed
      };
    }
  }

  // If auto-detection ran and found NO watermark, return original pixels untouched
  if (!params.wm && !params.manualRegion && params.autoDetect !== false && !region.detected) {
    return {
      outputData: new Uint8ClampedArray(fullData),
      alphaMap: new Float32Array(region.winW * region.winH),
      mask: new Uint8Array(region.winW * region.winH),
      region,
      usedFallback: false,
      maskPixels: 0,
      methodUsed: 'No watermark'
    };
  }

  const { winX, winY, winW, winH } = region;
  const patchOrig = new Uint8ClampedArray(winW * winH * 4);
  for (let py = 0; py < winH; py++) {
    const srcByte = ((winY + py) * W + winX) * 4;
    const dstByte = py * winW * 4;
    patchOrig.set(fullData.subarray(srcByte, srcByte + winW * 4), dstByte);
  }

  const seed = ((W * 73856093) ^ (H * 19349663) ^ Math.round(region.centerX * 83492791) ^ (maskGrow * 2654435761)) >>> 0;
  const { alphaMap, binaryMask, logoColor } = buildSparkleAlphaAndMask(patchOrig, winW, winH, region, maskGrow);

  let maskPixels = 0;
  for (let i = 0; i < binaryMask.length; i++) maskPixels += binaryMask[i];

  let patchOut: Uint8ClampedArray;
  let usedFallback = false;
  let methodUsed = 'Reverse alpha';

  if (maskPixels === 0) {
    patchOut = new Uint8ClampedArray(patchOrig);
    usedFallback = false;
    methodUsed = 'No watermark';
  } else if (quality === 'reverse-alpha') {
    patchOut = reverseAlphaAndMicroInpaint(patchOrig, winW, winH, alphaMap, logoColor, binaryMask);
    methodUsed = 'Reverse alpha + Micro-inpaint';
  } else if (quality === 'fast') {
    patchOut = diffusionFallbackInpaint(patchOrig, winW, winH, binaryMask, seed);
    methodUsed = 'Fast (diffusion)';
  } else {
    try {
      const { filledData } = criminisiInpaint(patchOrig, winW, winH, binaryMask, seed);
      patchOut = blendRegion(patchOrig, filledData, winW, winH, binaryMask, seed);
      methodUsed = 'Texture patch';
    } catch {
      patchOut = diffusionFallbackInpaint(patchOrig, winW, winH, binaryMask, seed);
      usedFallback = true;
      methodUsed = 'Done (fallback)';
    }
  }

  const outFull = new Uint8ClampedArray(fullData);
  for (let py = 0; py < winH; py++) {
    const dstByte = ((winY + py) * W + winX) * 4;
    const srcByte = py * winW * 4;
    outFull.set(patchOut.subarray(srcByte, srcByte + winW * 4), dstByte);
  }

  return {
    outputData: outFull,
    alphaMap,
    mask: binaryMask,
    region,
    usedFallback,
    maskPixels,
    methodUsed
  };
}
