import {
  DEFAULT_MASK_GROW,
  DEFAULT_WM,
  DetectedRegion,
  formatAspectRatio,
  RemovalQuality,
  removeImageWatermark,
  WmConfig
} from './engine/sparkleTemplate';
import {
  buildCalibratedPatchFromMean,
  CalibratedVideoWatermark,
  createSampleVideoFile,
  disposeVideoSession,
  inspectVideoFile,
  processAndExportVideo,
  renderVideoPreviewAtTime,
  VideoExportResult,
  VideoSession
} from './engine/videoProcessor';
import { buildZipBytes } from './engine/zip';

// ============================================================
// Types & State
// ============================================================
type AppMode = 'image' | 'video';
type PreviewLayout = 'slider' | 'side';
type ImageExportFormat = 'png' | 'webp';

interface ProcessedImageItem {
  id: number;
  name: string;
  width: number;
  height: number;
  aspectRatio: string;
  origImageData: ImageData;
  cleanImageData: ImageData;
  alphaMap: Float32Array;
  mask: Uint8Array;
  region: DetectedRegion;
  maskPixels: number;
  elapsedMs: number;
  usedFallback: boolean;
  methodUsed: string;
  beforeCanvas: HTMLCanvasElement;
  afterCanvas: HTMLCanvasElement;
  thumbUrl: string;
  manualWmOverride: WmConfig | null;
  manualBrushMask: Uint8Array | null;
}

const state = {
  mode: 'image' as AppMode,
  // Image mode state
  items: [] as ProcessedImageItem[],
  activeId: null as number | null,
  nextId: 1,
  layout: 'slider' as PreviewLayout,
  zoom4x: false,
  showBox: false,
  showMask: false,
  manualBrushMode: false,
  sliderPct: 0.5,
  maskGrow: DEFAULT_MASK_GROW,
  quality: 'reverse-alpha' as RemovalQuality,
  exportFormat: 'png' as ImageExportFormat,
  // Video mode state
  videoSession: null as VideoSession | null,
  videoCalibration: null as CalibratedVideoWatermark | null,
  videoPreviewBefore: null as HTMLCanvasElement | null,
  videoPreviewAfter: null as HTMLCanvasElement | null,
  videoScrubTime: 0,
  videoLayout: 'slider' as PreviewLayout,
  videoZoom4x: false,
  videoShowBox: true,
  videoShowMask: false,
  videoSliderPct: 0.5,
  videoMaskGrow: DEFAULT_MASK_GROW,
  videoExportResult: null as VideoExportResult | null,
  videoAbortController: null as AbortController | null,
  videoScrubTimer: null as number | null
};

// ============================================================
// DOM Lookup Helper
// ============================================================
function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing required DOM element #${id}`);
  return node as T;
}

const dom = {
  // Mode switch & topbar
  modeImageBtn: el<HTMLButtonElement>('modeImageBtn'),
  modeVideoBtn: el<HTMLButtonElement>('modeVideoBtn'),
  topDownloadZipBtn: el<HTMLButtonElement>('topDownloadZipBtn'),
  imageModePanel: el<HTMLElement>('imageModePanel'),
  videoModePanel: el<HTMLElement>('videoModePanel'),
  errorBanner: el<HTMLElement>('errorBanner'),
  errorBannerText: el<HTMLElement>('errorBannerText'),
  dismissErrorBtn: el<HTMLButtonElement>('dismissErrorBtn'),

  // Image Mode DOM
  introSection: el<HTMLElement>('introSection'),
  dropZone: el<HTMLElement>('dropZone'),
  dropTitle: el<HTMLElement>('dropTitle'),
  dropSub: el<HTMLElement>('dropSub'),
  fileInput: el<HTMLInputElement>('fileInput'),
  chooseBtn: el<HTMLButtonElement>('chooseBtn'),
  sampleSquareBtn: el<HTMLButtonElement>('sampleSquareBtn'),
  sampleVerticalBtn: el<HTMLButtonElement>('sampleVerticalBtn'),
  processingBar: el<HTMLElement>('processingBar'),
  processingText: el<HTMLElement>('processingText'),
  workspace: el<HTMLElement>('workspace'),
  activeFileName: el<HTMLElement>('activeFileName'),
  activeDims: el<HTMLElement>('activeDims'),
  activeTime: el<HTMLElement>('activeTime'),
  activeStatus: el<HTMLElement>('activeStatus'),
  modeSliderBtn: el<HTMLButtonElement>('modeSliderBtn'),
  modeSideBtn: el<HTMLButtonElement>('modeSideBtn'),
  zoom4xBtn: el<HTMLButtonElement>('zoom4xBtn'),
  manualBrushBtn: el<HTMLButtonElement>('manualBrushBtn'),
  clearBrushBtn: el<HTMLButtonElement>('clearBrushBtn'),
  brushBanner: el<HTMLElement>('brushBanner'),
  showBoxToggle: el<HTMLInputElement>('showBoxToggle'),
  showMaskToggle: el<HTMLInputElement>('showMaskToggle'),
  exportFormatSelect: el<HTMLSelectElement>('exportFormatSelect'),
  downloadActiveBtn: el<HTMLButtonElement>('downloadActiveBtn'),
  compareStage: el<HTMLElement>('compareStage'),
  compareCanvas: el<HTMLCanvasElement>('compareCanvas'),
  compareDivider: el<HTMLElement>('compareDivider'),
  compareHandle: el<HTMLButtonElement>('compareHandle'),
  sliderLeftLabel: el<HTMLElement>('sliderLeftLabel'),
  sliderRightLabel: el<HTMLElement>('sliderRightLabel'),
  sideBySide: el<HTMLElement>('sideBySide'),
  beforeCanvas: el<HTMLCanvasElement>('beforeCanvas'),
  afterCanvas: el<HTMLCanvasElement>('afterCanvas'),
  sideBeforeLabel: el<HTMLElement>('sideBeforeLabel'),
  sideAfterLabel: el<HTMLElement>('sideAfterLabel'),
  fineTuneToggle: el<HTMLButtonElement>('fineTuneToggle'),
  fineTuneBody: el<HTMLElement>('fineTuneBody'),
  wmSummaryText: el<HTMLElement>('wmSummaryText'),
  sliderX: el<HTMLInputElement>('sliderX'),
  sliderY: el<HTMLInputElement>('sliderY'),
  sliderSize: el<HTMLInputElement>('sliderSize'),
  sliderGrow: el<HTMLInputElement>('sliderGrow'),
  valX: el<HTMLOutputElement>('valX'),
  valY: el<HTMLOutputElement>('valY'),
  valSize: el<HTMLOutputElement>('valSize'),
  valGrow: el<HTMLOutputElement>('valGrow'),
  qualitySelect: el<HTMLSelectElement>('qualitySelect'),
  resetWmBtn: el<HTMLButtonElement>('resetWmBtn'),
  reprocessAllBtn: el<HTMLButtonElement>('reprocessAllBtn'),
  batchSection: el<HTMLElement>('batchSection'),
  batchTitle: el<HTMLElement>('batchTitle'),
  thumbGrid: el<HTMLElement>('thumbGrid'),
  clearAllBtn: el<HTMLButtonElement>('clearAllBtn'),
  downloadAllBtn: el<HTMLButtonElement>('downloadAllBtn'),
  downloadZipBtn: el<HTMLButtonElement>('downloadZipBtn'),

  // Video Mode DOM
  videoIntroSection: el<HTMLElement>('videoIntroSection'),
  videoDropZone: el<HTMLElement>('videoDropZone'),
  videoFileInput: el<HTMLInputElement>('videoFileInput'),
  chooseVideoBtn: el<HTMLButtonElement>('chooseVideoBtn'),
  sampleVideo916Btn: el<HTMLButtonElement>('sampleVideo916Btn'),
  sampleVideo169Btn: el<HTMLButtonElement>('sampleVideo169Btn'),
  videoProcessingBar: el<HTMLElement>('videoProcessingBar'),
  videoProcessingText: el<HTMLElement>('videoProcessingText'),
  videoWorkspace: el<HTMLElement>('videoWorkspace'),
  videoFileName: el<HTMLElement>('videoFileName'),
  videoSpecsLine: el<HTMLElement>('videoSpecsLine'),
  videoStatusLine: el<HTMLElement>('videoStatusLine'),
  videoSliderModeBtn: el<HTMLButtonElement>('videoSliderModeBtn'),
  videoSideModeBtn: el<HTMLButtonElement>('videoSideModeBtn'),
  videoZoom4xBtn: el<HTMLButtonElement>('videoZoom4xBtn'),
  videoShowBoxToggle: el<HTMLInputElement>('videoShowBoxToggle'),
  videoShowMaskToggle: el<HTMLInputElement>('videoShowMaskToggle'),
  videoExportBtn: el<HTMLButtonElement>('videoExportBtn'),
  videoCancelBtn: el<HTMLButtonElement>('videoCancelBtn'),
  videoDownloadBtn: el<HTMLButtonElement>('videoDownloadBtn'),
  videoCompareStage: el<HTMLElement>('videoCompareStage'),
  videoCompareCanvas: el<HTMLCanvasElement>('videoCompareCanvas'),
  videoCompareDivider: el<HTMLElement>('videoCompareDivider'),
  videoCompareHandle: el<HTMLButtonElement>('videoCompareHandle'),
  videoSideBySide: el<HTMLElement>('videoSideBySide'),
  videoBeforeCanvas: el<HTMLCanvasElement>('videoBeforeCanvas'),
  videoAfterCanvas: el<HTMLCanvasElement>('videoAfterCanvas'),
  videoScrubber: el<HTMLInputElement>('videoScrubber'),
  videoScrubLabel: el<HTMLElement>('videoScrubLabel'),
  videoProgressPanel: el<HTMLElement>('videoProgressPanel'),
  videoProgressTitle: el<HTMLElement>('videoProgressTitle'),
  videoProgressStats: el<HTMLElement>('videoProgressStats'),
  videoProgressFill: el<HTMLElement>('videoProgressFill'),
  videoFineTuneToggle: el<HTMLButtonElement>('videoFineTuneToggle'),
  videoFineTuneBody: el<HTMLElement>('videoFineTuneBody'),
  videoBoxSummary: el<HTMLElement>('videoBoxSummary'),
  videoSliderX: el<HTMLInputElement>('videoSliderX'),
  videoSliderY: el<HTMLInputElement>('videoSliderY'),
  videoSliderSize: el<HTMLInputElement>('videoSliderSize'),
  videoSliderGrow: el<HTMLInputElement>('videoSliderGrow'),
  videoValX: el<HTMLOutputElement>('videoValX'),
  videoValY: el<HTMLOutputElement>('videoValY'),
  videoValSize: el<HTMLOutputElement>('videoValSize'),
  videoValGrow: el<HTMLOutputElement>('videoValGrow'),
  videoRecalibrateBtn: el<HTMLButtonElement>('videoRecalibrateBtn')
};

// ============================================================
// Shared Utility Helpers
// ============================================================
function showError(msg: string): void {
  dom.errorBannerText.textContent = msg;
  dom.errorBanner.classList.add('visible');
}

function clearError(): void {
  dom.errorBanner.classList.remove('visible');
}

function nextPaint(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

function getCleanImageFilename(name: string, ext: ImageExportFormat): string {
  const dot = name.lastIndexOf('.');
  const base = dot > 0 ? name.slice(0, dot) : name;
  return `${base}_clean.${ext}`;
}

function canvasToBlob(canvas: HTMLCanvasElement, mime: string, quality?: number): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error('Failed to encode canvas output'));
      },
      mime,
      quality
    );
  });
}

function triggerDownloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function getSrgb2dContext(
  canvas: HTMLCanvasElement,
  opts: CanvasRenderingContext2DSettings = {}
): CanvasRenderingContext2D | null {
  try {
    const srgbOpts: CanvasRenderingContext2DSettings = { ...opts, colorSpace: 'srgb' };
    const ctx = canvas.getContext('2d', srgbOpts);
    if (ctx) return ctx;
  } catch {
    // Fallback for browsers rejecting colorSpace option
  }
  const fallbackOpts: CanvasRenderingContext2DSettings = { ...opts };
  return canvas.getContext('2d', fallbackOpts);
}

function decodeImageFile(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const done = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      if (typeof img.decode === 'function') {
        img.decode().then(done, done);
      } else {
        done();
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Unable to decode image "${file.name}".`));
    };
    img.src = url;
  });
}

function drawRegionAndMaskOverlay(
  ctx: CanvasRenderingContext2D,
  region: DetectedRegion,
  mask: Uint8Array,
  alphaMap: Float32Array,
  showBox: boolean,
  showMask: boolean,
  cropX: number,
  cropY: number,
  scaleX: number,
  scaleY: number
): void {
  if (showMask && mask && region.winW > 0 && region.winH > 0) {
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = region.winW;
    maskCanvas.height = region.winH;
    const mCtx = maskCanvas.getContext('2d');
    if (mCtx) {
      const mImg = mCtx.createImageData(region.winW, region.winH);
      const md = mImg.data;
      for (let i = 0; i < mask.length; i++) {
        const aVal = alphaMap ? alphaMap[i] : 0;
        if (mask[i] || aVal > 0.02) {
          const p4 = i * 4;
          md[p4] = 239;
          md[p4 + 1] = 68;
          md[p4 + 2] = 68;
          md[p4 + 3] = Math.round(90 + Math.min(1, aVal) * 95);
        }
      }
      mCtx.putImageData(mImg, 0, 0);
      ctx.save();
      ctx.drawImage(
        maskCanvas,
        (region.winX - cropX) * scaleX,
        (region.winY - cropY) * scaleY,
        region.winW * scaleX,
        region.winH * scaleY
      );
      ctx.restore();
    }
  }

  if (showBox) {
    const rx = (region.x - cropX) * scaleX;
    const ry = (region.y - cropY) * scaleY;
    const rw = region.w * scaleX;
    const rh = region.h * scaleY;
    ctx.save();
    ctx.strokeStyle = '#1d4ed8';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(rx + 1, ry + 1, Math.max(2, rw - 2), Math.max(2, rh - 2));
    ctx.restore();
  }
}

function getZoomCrop(W: number, H: number, region: DetectedRegion): { x: number; y: number; w: number; h: number } {
  const cropSide = Math.max(120, Math.min(Math.min(W, H), Math.round(Math.min(W, H) * 0.28)));
  const cx = Math.max(cropSide / 2, Math.min(W - cropSide / 2, region.centerX));
  const cy = Math.max(cropSide / 2, Math.min(H - cropSide / 2, region.centerY));
  return {
    x: Math.round(cx - cropSide / 2),
    y: Math.round(cy - cropSide / 2),
    w: cropSide,
    h: cropSide
  };
}

// ============================================================
// Mode Switching
// ============================================================
function setAppMode(mode: AppMode): void {
  state.mode = mode;
  dom.modeImageBtn.setAttribute('aria-pressed', String(mode === 'image'));
  dom.modeVideoBtn.setAttribute('aria-pressed', String(mode === 'video'));
  dom.imageModePanel.hidden = mode !== 'image';
  dom.videoModePanel.hidden = mode !== 'video';
  dom.topDownloadZipBtn.hidden = mode !== 'image' || state.items.length < 2;
  clearError();
}

// ============================================================
// IMAGE MODE PIPELINE
// ============================================================
function processImageItem(item: ProcessedImageItem): void {
  const t0 = performance.now();
  const result = removeImageWatermark(item.origImageData.data, item.width, item.height, {
    wm: item.manualWmOverride ?? undefined,
    manualBrushMask: item.manualBrushMask,
    maskGrow: state.maskGrow,
    quality: state.quality,
    autoDetect: !item.manualWmOverride
  });

  item.cleanImageData = new ImageData(new Uint8ClampedArray(result.outputData), item.width, item.height);
  item.alphaMap = result.alphaMap;
  item.mask = result.mask;
  item.region = result.region;
  item.maskPixels = result.maskPixels;
  item.usedFallback = result.usedFallback;
  item.methodUsed = result.methodUsed;
  item.elapsedMs = Math.max(1, Math.round(performance.now() - t0));

  const aCtx = item.afterCanvas.getContext('2d');
  if (aCtx) {
    aCtx.putImageData(item.cleanImageData, 0, 0);
  }
}

async function addImageFiles(fileList: FileList | File[]): Promise<void> {
  clearError();
  const files = Array.from(fileList).filter(
    (f) => f.type.startsWith('image/') || /\.(png|jpe?g|webp|avif|bmp|jfif)$/i.test(f.name)
  );
  if (files.length === 0) {
    showError('Please choose PNG, JPG, WEBP, or AVIF image files.');
    return;
  }

  dom.processingBar.classList.add('visible');
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    dom.processingText.textContent =
      files.length > 1
        ? `Processing image ${i + 1} of ${files.length} (${file.name})…`
        : `Processing ${file.name}…`;
    await nextPaint();

    try {
      const img = await decodeImageFile(file);
      const W = img.naturalWidth;
      const H = img.naturalHeight;
      if (W <= 0 || H <= 0) {
        throw new Error(`Image "${file.name}" has invalid dimensions.`);
      }

      const beforeCanvas = document.createElement('canvas');
      beforeCanvas.width = W;
      beforeCanvas.height = H;
      const bCtx = getSrgb2dContext(beforeCanvas, { willReadFrequently: true });
      if (!bCtx) throw new Error('Canvas 2D context unavailable.');
      bCtx.drawImage(img, 0, 0, W, H);
      const origImageData = bCtx.getImageData(0, 0, W, H);

      const afterCanvas = document.createElement('canvas');
      afterCanvas.width = W;
      afterCanvas.height = H;

      const thumbCanvas = document.createElement('canvas');
      const thumbMax = 320;
      const scale = Math.min(1, thumbMax / Math.max(W, H));
      thumbCanvas.width = Math.max(1, Math.round(W * scale));
      thumbCanvas.height = Math.max(1, Math.round(H * scale));

      const item: ProcessedImageItem = {
        id: state.nextId++,
        name: file.name,
        width: W,
        height: H,
        aspectRatio: formatAspectRatio(W, H),
        origImageData,
        cleanImageData: new ImageData(W, H),
        alphaMap: new Float32Array(0),
        mask: new Uint8Array(0),
        region: {
          x: 0,
          y: 0,
          w: 0,
          h: 0,
          centerX: W * DEFAULT_WM.cx,
          centerY: H * DEFAULT_WM.cy,
          starSize: 48,
          starRadius: 24,
          radius: 30,
          winX: 0,
          winY: 0,
          winW: 1,
          winH: 1,
          confidence: 0,
          ncc: 0,
          deltaL: 0,
          detected: false,
          sourceLabel: 'Auto'
        },
        maskPixels: 0,
        elapsedMs: 0,
        usedFallback: false,
        methodUsed: 'Reverse alpha',
        beforeCanvas,
        afterCanvas,
        thumbUrl: '',
        manualWmOverride: null,
        manualBrushMask: null
      };

      processImageItem(item);

      const tCtx = thumbCanvas.getContext('2d');
      if (tCtx) {
        tCtx.drawImage(item.afterCanvas, 0, 0, thumbCanvas.width, thumbCanvas.height);
        item.thumbUrl = thumbCanvas.toDataURL('image/png');
      }

      state.items.push(item);
      state.activeId = item.id;
    } catch (err) {
      showError(err instanceof Error ? err.message : `Failed to process ${file.name}.`);
    }
  }

  dom.processingBar.classList.remove('visible');
  syncImageWorkspace();
}

function getActiveImageItem(): ProcessedImageItem | null {
  if (state.activeId === null) return null;
  return state.items.find((it) => it.id === state.activeId) ?? state.items[0] ?? null;
}

function renderImagePreview(): void {
  const item = getActiveImageItem();
  if (!item) return;

  const W = item.width;
  const H = item.height;
  const crop = state.zoom4x ? getZoomCrop(W, H, item.region) : { x: 0, y: 0, w: W, h: H };

  // Display dimensions bounded cleanly inside stage while keeping exact aspect ratio
  const maxStageW = 900;
  const scale = Math.min(1, maxStageW / crop.w);
  const dispW = Math.max(1, Math.round(crop.w * scale));
  const dispH = Math.max(1, Math.round(crop.h * scale));
  const sx = dispW / crop.w;
  const sy = dispH / crop.h;

  // Render slider canvas
  dom.compareCanvas.width = dispW;
  dom.compareCanvas.height = dispH;
  const cCtx = dom.compareCanvas.getContext('2d');
  if (cCtx) {
    const splitX = Math.round(dispW * state.sliderPct);

    // Left: Before
    cCtx.save();
    cCtx.beginPath();
    cCtx.rect(0, 0, splitX, dispH);
    cCtx.clip();
    cCtx.drawImage(item.beforeCanvas, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    if (item.region.detected || state.showBox || state.showMask) {
      drawRegionAndMaskOverlay(
        cCtx,
        item.region,
        item.mask,
        item.alphaMap,
        state.showBox,
        state.showMask,
        crop.x,
        crop.y,
        sx,
        sy
      );
    }
    cCtx.restore();

    // Right: After
    cCtx.save();
    cCtx.beginPath();
    cCtx.rect(splitX, 0, dispW - splitX, dispH);
    cCtx.clip();
    cCtx.drawImage(item.afterCanvas, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    if (state.showBox) {
      drawRegionAndMaskOverlay(
        cCtx,
        item.region,
        item.mask,
        item.alphaMap,
        true,
        false,
        crop.x,
        crop.y,
        sx,
        sy
      );
    }
    cCtx.restore();
  }

  dom.compareDivider.style.left = `${(state.sliderPct * 100).toFixed(2)}%`;
  dom.compareHandle.style.left = `${(state.sliderPct * 100).toFixed(2)}%`;
  dom.compareHandle.setAttribute('aria-valuenow', String(Math.round(state.sliderPct * 100)));

  // Render Side-by-side canvases
  dom.beforeCanvas.width = dispW;
  dom.beforeCanvas.height = dispH;
  const bCtx = dom.beforeCanvas.getContext('2d');
  if (bCtx) {
    bCtx.drawImage(item.beforeCanvas, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    drawRegionAndMaskOverlay(
      bCtx,
      item.region,
      item.mask,
      item.alphaMap,
      state.showBox,
      state.showMask,
      crop.x,
      crop.y,
      sx,
      sy
    );
  }

  dom.afterCanvas.width = dispW;
  dom.afterCanvas.height = dispH;
  const aCtx = dom.afterCanvas.getContext('2d');
  if (aCtx) {
    aCtx.drawImage(item.afterCanvas, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    if (state.showBox) {
      drawRegionAndMaskOverlay(
        aCtx,
        item.region,
        item.mask,
        item.alphaMap,
        true,
        false,
        crop.x,
        crop.y,
        sx,
        sy
      );
    }
  }

  const labelZoom = state.zoom4x ? ' (4× corner)' : '';
  dom.sliderLeftLabel.textContent = `Before${labelZoom}`;
  dom.sliderRightLabel.textContent = `After${labelZoom}`;
  dom.sideBeforeLabel.textContent = `Before${labelZoom}`;
  dom.sideAfterLabel.textContent = `After${labelZoom}`;
}

function syncImageWorkspace(): void {
  const hasItems = state.items.length > 0;
  dom.workspace.classList.toggle('visible', hasItems);
  dom.dropZone.classList.toggle('compact', hasItems);
  dom.introSection.hidden = hasItems;
  dom.topDownloadZipBtn.hidden = state.mode !== 'image' || state.items.length < 2;

  if (!hasItems) {
    dom.dropTitle.textContent = 'Drop images of any aspect ratio here';
    dom.batchSection.classList.remove('visible');
    return;
  }

  dom.dropTitle.textContent = 'Add more images';
  const item = getActiveImageItem();
  if (!item) return;

  dom.activeFileName.textContent = item.name;
  dom.activeDims.textContent = `${item.aspectRatio} · ${item.width} × ${item.height}`;
  dom.activeTime.textContent = `${item.elapsedMs} ms`;

  if (item.manualBrushMask) {
    dom.activeStatus.textContent = `Manual brush · ${item.maskPixels} px`;
    dom.activeStatus.className = 'status-ok';
  } else if (!item.region.detected && !item.manualWmOverride) {
    dom.activeStatus.textContent = 'No watermark — untouched';
    dom.activeStatus.className = 'status-neutral';
  } else {
    const pct = Math.round(item.region.confidence * 100);
    dom.activeStatus.textContent = item.manualWmOverride
      ? `Manual region · ${item.methodUsed}`
      : `Sparkle Detected (${pct}%) · ${item.methodUsed}`;
    dom.activeStatus.className = item.usedFallback ? 'status-fallback' : 'status-ok';
  }

  // Update layout & toggle buttons
  dom.modeSliderBtn.setAttribute('aria-pressed', String(state.layout === 'slider'));
  dom.modeSideBtn.setAttribute('aria-pressed', String(state.layout === 'side'));
  dom.compareStage.classList.toggle('hidden', state.layout !== 'slider');
  dom.sideBySide.classList.toggle('active', state.layout === 'side');
  dom.zoom4xBtn.setAttribute('aria-pressed', String(state.zoom4x));
  dom.manualBrushBtn.setAttribute('aria-pressed', String(state.manualBrushMode));
  dom.compareStage.classList.toggle('brush-active', state.manualBrushMode);
  dom.brushBanner.hidden = !state.manualBrushMode;
  dom.clearBrushBtn.hidden = !item.manualBrushMask;

  // Sync fine-tune sliders to active item's detected/manual center
  const cxNorm = item.region.centerX / item.width;
  const cyNorm = item.region.centerY / item.height;
  const szNorm = item.region.starSize / Math.min(item.width, item.height);
  dom.sliderX.value = cxNorm.toFixed(3);
  dom.sliderY.value = cyNorm.toFixed(3);
  dom.sliderSize.value = szNorm.toFixed(3);
  dom.sliderGrow.value = String(state.maskGrow);
  dom.valX.textContent = cxNorm.toFixed(3);
  dom.valY.textContent = cyNorm.toFixed(3);
  dom.valSize.textContent = szNorm.toFixed(3);
  dom.valGrow.textContent = `${state.maskGrow} px`;
  dom.wmSummaryText.textContent = `${item.region.detected ? 'Auto' : 'Clean'} · X ${cxNorm.toFixed(3)} · Y ${cyNorm.toFixed(3)} · ${Math.round(item.region.starSize)}px`;

  renderImagePreview();
  renderBatchGrid();
}

function renderBatchGrid(): void {
  const showBatch = state.items.length > 0;
  dom.batchSection.classList.toggle('visible', showBatch);
  dom.batchTitle.textContent = `Images (${state.items.length})`;
  dom.downloadAllBtn.hidden = state.items.length < 2;
  dom.downloadZipBtn.hidden = state.items.length < 2;

  dom.thumbGrid.innerHTML = '';
  for (const item of state.items) {
    const card = document.createElement('div');
    card.className = `thumb-card${item.id === state.activeId ? ' active' : ''}`;

    const selectBtn = document.createElement('button');
    selectBtn.type = 'button';
    selectBtn.className = 'thumb-select';
    selectBtn.setAttribute('aria-label', `Select ${item.name}`);
    const img = document.createElement('img');
    img.src = item.thumbUrl;
    img.alt = item.name;
    selectBtn.appendChild(img);
    selectBtn.addEventListener('click', () => {
      state.activeId = item.id;
      syncImageWorkspace();
    });

    const info = document.createElement('div');
    info.className = 'thumb-info';

    const nameEl = document.createElement('div');
    nameEl.className = 'thumb-name';
    nameEl.textContent = item.name;

    const metaEl = document.createElement('div');
    metaEl.className = 'thumb-meta tabular';
    metaEl.textContent = `${item.aspectRatio} · ${item.width}×${item.height}`;

    const statusEl = document.createElement('div');
    statusEl.className = 'thumb-status';
    statusEl.textContent = item.region.detected || item.manualBrushMask
      ? `${item.methodUsed} · ${item.elapsedMs} ms`
      : 'No watermark';

    const actions = document.createElement('div');
    actions.className = 'thumb-actions';

    const dlBtn = document.createElement('button');
    dlBtn.type = 'button';
    dlBtn.className = 'btn btn-secondary btn-sm';
    dlBtn.textContent = state.exportFormat === 'webp' ? 'WebP' : 'PNG';
    dlBtn.addEventListener('click', () => void downloadImageItem(item));

    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'btn btn-ghost btn-sm thumb-remove';
    rmBtn.textContent = '×';
    rmBtn.setAttribute('aria-label', `Remove ${item.name}`);
    rmBtn.addEventListener('click', () => {
      state.items = state.items.filter((x) => x.id !== item.id);
      if (state.activeId === item.id) {
        state.activeId = state.items[0]?.id ?? null;
      }
      syncImageWorkspace();
    });

    actions.append(dlBtn, rmBtn);
    info.append(nameEl, metaEl, statusEl, actions);
    card.append(selectBtn, info);
    dom.thumbGrid.appendChild(card);
  }
}

async function downloadImageItem(item: ProcessedImageItem): Promise<void> {
  const mime = state.exportFormat === 'webp' ? 'image/webp' : 'image/png';
  const quality = state.exportFormat === 'webp' ? 0.96 : undefined;
  const blob = await canvasToBlob(item.afterCanvas, mime, quality);
  triggerDownloadBlob(blob, getCleanImageFilename(item.name, state.exportFormat));
}

async function downloadAllZip(): Promise<void> {
  if (state.items.length === 0) return;
  const mime = state.exportFormat === 'webp' ? 'image/webp' : 'image/png';
  const quality = state.exportFormat === 'webp' ? 0.96 : undefined;
  const entries: Array<{ name: string; data: Uint8Array }> = [];

  for (const item of state.items) {
    const blob = await canvasToBlob(item.afterCanvas, mime, quality);
    const buf = await blob.arrayBuffer();
    entries.push({
      name: getCleanImageFilename(item.name, state.exportFormat),
      data: new Uint8Array(buf)
    });
  }

  const zipBytes = buildZipBytes(entries);
  const zipBlob = new Blob([zipBytes.buffer as ArrayBuffer], { type: 'application/zip' });
  triggerDownloadBlob(zipBlob, 'sparkleclean_images.zip');
}

async function createSampleImageFile(preset: '1:1' | '9:16'): Promise<File> {
  const W = preset === '1:1' ? 1024 : 1080;
  const H = preset === '1:1' ? 1024 : 1920;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable.');

  const grad = ctx.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, '#1e293b');
  grad.addColorStop(0.5, '#334155');
  grad.addColorStop(1, '#1e3a5f');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // Subtle architectural / fabric grid texture so restoration is clearly verifiable
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 28) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }
  for (let y = 0; y < H; y += 28) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }

  // Stamp realistic 4-point Gemini sparkle watermark in bottom-right corner
  const boxSize = preset === '1:1' ? 88 : 48;
  const margin = preset === '1:1' ? 82 : 32;
  const cx = W - margin - boxSize * 0.5;
  const cy = H - margin - boxSize * 0.5;
  const starR = boxSize * 0.44;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.beginPath();
  ctx.moveTo(0, -starR);
  ctx.quadraticCurveTo(2.5, -2.5, starR, 0);
  ctx.quadraticCurveTo(2.5, 2.5, 0, starR);
  ctx.quadraticCurveTo(-2.5, 2.5, -starR, 0);
  ctx.quadraticCurveTo(-2.5, -2.5, 0, -starR);
  ctx.closePath();
  ctx.fillStyle = 'rgba(255, 255, 255, 0.78)';
  ctx.shadowColor = 'rgba(255, 255, 255, 0.45)';
  ctx.shadowBlur = 4;
  ctx.fill();
  ctx.restore();

  const blob = await canvasToBlob(canvas, 'image/png');
  return new File([blob], preset === '1:1' ? 'sample-gemini-1x1.png' : 'sample-gemini-9x16.png', {
    type: 'image/png'
  });
}

// ============================================================
// IMAGE MANUAL BRUSH OVERRIDE INTERACTION
// ============================================================
function paintManualBrushAtClientPoint(item: ProcessedImageItem, clientX: number, clientY: number): void {
  const rect = dom.compareCanvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const crop = state.zoom4x ? getZoomCrop(item.width, item.height, item.region) : { x: 0, y: 0, w: item.width, h: item.height };
  const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
  const ix = Math.round(crop.x + nx * crop.w);
  const iy = Math.round(crop.y + ny * crop.h);

  if (!item.manualBrushMask) {
    item.manualBrushMask = new Uint8Array(item.width * item.height);
  }
  const brushR = Math.max(8, Math.round(Math.min(item.width, item.height) * 0.018));
  const r2 = brushR * brushR;
  const xMin = Math.max(0, ix - brushR);
  const xMax = Math.min(item.width - 1, ix + brushR);
  const yMin = Math.max(0, iy - brushR);
  const yMax = Math.min(item.height - 1, iy + brushR);

  for (let y = yMin; y <= yMax; y++) {
    const dy = y - iy;
    const row = y * item.width;
    for (let x = xMin; x <= xMax; x++) {
      const dx = x - ix;
      if (dx * dx + dy * dy <= r2) {
        item.manualBrushMask[row + x] = 1;
      }
    }
  }

  // Draw live visual brush stroke on compareCanvas
  const ctx = dom.compareCanvas.getContext('2d');
  if (ctx) {
    const sx = dom.compareCanvas.width / crop.w;
    const sy = dom.compareCanvas.height / crop.h;
    ctx.save();
    ctx.fillStyle = 'rgba(239, 68, 68, 0.45)';
    ctx.beginPath();
    ctx.ellipse(
      (ix - crop.x) * sx,
      (iy - crop.y) * sy,
      brushR * sx,
      brushR * sy,
      0,
      0,
      Math.PI * 2
    );
    ctx.fill();
    ctx.restore();
  }
}

// ============================================================
// VIDEO MODE PIPELINE
// ============================================================
function clearVideoExportResult(): void {
  if (state.videoExportResult?.url) {
    URL.revokeObjectURL(state.videoExportResult.url);
  }
  state.videoExportResult = null;
  dom.videoDownloadBtn.hidden = true;
}

async function handleVideoFile(file: File): Promise<void> {
  clearError();
  clearVideoExportResult();
  disposeVideoSession(state.videoSession);
  state.videoSession = null;
  state.videoCalibration = null;
  state.videoScrubTime = 0;

  dom.videoProcessingBar.classList.add('visible');
  dom.videoProcessingText.textContent = `Inspecting ${file.name} & calibrating keyframes…`;
  await nextPaint();

  try {
    const session = await inspectVideoFile(file);
    state.videoSession = session;
    state.videoCalibration = session.calibration;
    state.videoMaskGrow = DEFAULT_MASK_GROW;

    await updateVideoPreviewFrame(0);
    syncVideoWorkspace();
  } catch (err) {
    showError(err instanceof Error ? err.message : 'Unable to load video file.');
  } finally {
    dom.videoProcessingBar.classList.remove('visible');
  }
}

async function updateVideoPreviewFrame(timeSec: number): Promise<void> {
  const session = state.videoSession;
  const calib = state.videoCalibration;
  if (!session || !calib) return;

  const { beforeImageData, afterImageData, actualTimestamp } = await renderVideoPreviewAtTime(
    session,
    timeSec,
    calib
  );
  state.videoScrubTime = actualTimestamp;

  const W = session.specs.width;
  const H = session.specs.height;

  if (!state.videoPreviewBefore) state.videoPreviewBefore = document.createElement('canvas');
  if (!state.videoPreviewAfter) state.videoPreviewAfter = document.createElement('canvas');

  state.videoPreviewBefore.width = W;
  state.videoPreviewBefore.height = H;
  state.videoPreviewBefore.getContext('2d')?.putImageData(beforeImageData, 0, 0);

  state.videoPreviewAfter.width = W;
  state.videoPreviewAfter.height = H;
  state.videoPreviewAfter.getContext('2d')?.putImageData(afterImageData, 0, 0);

  renderVideoPreviewStage();
}

function renderVideoPreviewStage(): void {
  const session = state.videoSession;
  const calib = state.videoCalibration;
  const bSrc = state.videoPreviewBefore;
  const aSrc = state.videoPreviewAfter;
  if (!session || !calib || !bSrc || !aSrc) return;

  const W = session.specs.width;
  const H = session.specs.height;
  const crop = state.videoZoom4x ? getZoomCrop(W, H, calib.region) : { x: 0, y: 0, w: W, h: H };

  const maxStageW = 860;
  const scale = Math.min(1, maxStageW / crop.w);
  const dispW = Math.max(1, Math.round(crop.w * scale));
  const dispH = Math.max(1, Math.round(crop.h * scale));
  const sx = dispW / crop.w;
  const sy = dispH / crop.h;

  dom.videoCompareCanvas.width = dispW;
  dom.videoCompareCanvas.height = dispH;
  const cCtx = dom.videoCompareCanvas.getContext('2d');
  if (cCtx) {
    const splitX = Math.round(dispW * state.videoSliderPct);

    cCtx.save();
    cCtx.beginPath();
    cCtx.rect(0, 0, splitX, dispH);
    cCtx.clip();
    cCtx.drawImage(bSrc, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    drawRegionAndMaskOverlay(
      cCtx,
      calib.region,
      calib.binaryMask,
      calib.alphaMap,
      state.videoShowBox,
      state.videoShowMask,
      crop.x,
      crop.y,
      sx,
      sy
    );
    cCtx.restore();

    cCtx.save();
    cCtx.beginPath();
    cCtx.rect(splitX, 0, dispW - splitX, dispH);
    cCtx.clip();
    cCtx.drawImage(aSrc, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    if (state.videoShowBox) {
      drawRegionAndMaskOverlay(
        cCtx,
        calib.region,
        calib.binaryMask,
        calib.alphaMap,
        true,
        false,
        crop.x,
        crop.y,
        sx,
        sy
      );
    }
    cCtx.restore();
  }

  dom.videoCompareDivider.style.left = `${(state.videoSliderPct * 100).toFixed(2)}%`;
  dom.videoCompareHandle.style.left = `${(state.videoSliderPct * 100).toFixed(2)}%`;
  dom.videoCompareHandle.setAttribute('aria-valuenow', String(Math.round(state.videoSliderPct * 100)));

  dom.videoBeforeCanvas.width = dispW;
  dom.videoBeforeCanvas.height = dispH;
  const vbCtx = dom.videoBeforeCanvas.getContext('2d');
  if (vbCtx) {
    vbCtx.drawImage(bSrc, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    drawRegionAndMaskOverlay(
      vbCtx,
      calib.region,
      calib.binaryMask,
      calib.alphaMap,
      state.videoShowBox,
      state.videoShowMask,
      crop.x,
      crop.y,
      sx,
      sy
    );
  }

  dom.videoAfterCanvas.width = dispW;
  dom.videoAfterCanvas.height = dispH;
  const vaCtx = dom.videoAfterCanvas.getContext('2d');
  if (vaCtx) {
    vaCtx.drawImage(aSrc, crop.x, crop.y, crop.w, crop.h, 0, 0, dispW, dispH);
    if (state.videoShowBox) {
      drawRegionAndMaskOverlay(
        vaCtx,
        calib.region,
        calib.binaryMask,
        calib.alphaMap,
        true,
        false,
        crop.x,
        crop.y,
        sx,
        sy
      );
    }
  }
}

function syncVideoWorkspace(): void {
  const session = state.videoSession;
  const calib = state.videoCalibration;
  const hasVideo = Boolean(session && calib);

  dom.videoWorkspace.classList.toggle('visible', hasVideo);
  dom.videoDropZone.classList.toggle('compact', hasVideo);
  dom.videoIntroSection.hidden = hasVideo;

  if (!session || !calib) return;
  const s = session.specs;
  dom.videoFileName.textContent = s.filename;
  const audioLabel = s.hasAudio ? `Audio: ${(s.audioCodec || 'track').toUpperCase()}` : 'No audio';
  dom.videoSpecsLine.textContent = `${s.aspectRatio} · ${s.width} × ${s.height} · ${s.fps} fps · ${s.duration.toFixed(2)}s · ${audioLabel}`;

  if (calib.region.detected) {
    dom.videoStatusLine.textContent = `Sparkle calibrated · ${Math.round(calib.region.starSize)}px · α ${calib.peakOpacity.toFixed(2)}`;
    dom.videoStatusLine.className = 'status-ok';
  } else {
    dom.videoStatusLine.textContent = 'No static sparkle detected (adjust box below if needed)';
    dom.videoStatusLine.className = 'status-neutral';
  }

  dom.videoSliderModeBtn.setAttribute('aria-pressed', String(state.videoLayout === 'slider'));
  dom.videoSideModeBtn.setAttribute('aria-pressed', String(state.videoLayout === 'side'));
  dom.videoCompareStage.classList.toggle('hidden', state.videoLayout !== 'slider');
  dom.videoSideBySide.classList.toggle('active', state.videoLayout === 'side');
  dom.videoZoom4xBtn.setAttribute('aria-pressed', String(state.videoZoom4x));

  // Sync scrubber
  dom.videoScrubber.min = '0';
  dom.videoScrubber.max = String(Math.max(0.05, s.duration));
  dom.videoScrubber.step = '0.01';
  dom.videoScrubber.value = state.videoScrubTime.toFixed(2);
  dom.videoScrubLabel.textContent = `${state.videoScrubTime.toFixed(2)}s / ${s.duration.toFixed(2)}s`;

  // Sync box calibration sliders
  dom.videoSliderX.min = String(Math.round(s.width * 0.5));
  dom.videoSliderX.max = String(s.width - 10);
  dom.videoSliderX.value = String(Math.round(calib.region.centerX));
  dom.videoValX.textContent = `${Math.round(calib.region.centerX)} px`;

  dom.videoSliderY.min = String(Math.round(s.height * 0.5));
  dom.videoSliderY.max = String(s.height - 10);
  dom.videoSliderY.value = String(Math.round(calib.region.centerY));
  dom.videoValY.textContent = `${Math.round(calib.region.centerY)} px`;

  dom.videoSliderSize.min = '18';
  dom.videoSliderSize.max = String(Math.min(240, Math.round(Math.min(s.width, s.height) * 0.25)));
  dom.videoSliderSize.value = String(Math.round(calib.region.starSize));
  dom.videoValSize.textContent = `${Math.round(calib.region.starSize)} px`;

  dom.videoSliderGrow.value = String(state.videoMaskGrow);
  dom.videoValGrow.textContent = `${state.videoMaskGrow} px`;
  dom.videoBoxSummary.textContent = `Center (${Math.round(calib.region.centerX)}, ${Math.round(calib.region.centerY)}) · ${Math.round(calib.region.starSize)}px · Grow ${state.videoMaskGrow}px`;

  renderVideoPreviewStage();
}

function applyVideoBoxSliderUpdate(): void {
  const session = state.videoSession;
  if (!session) return;
  const cx = Number(dom.videoSliderX.value);
  const cy = Number(dom.videoSliderY.value);
  const size = Number(dom.videoSliderSize.value);
  state.videoMaskGrow = Number(dom.videoSliderGrow.value);

  state.videoCalibration = buildCalibratedPatchFromMean(
    session.meanData,
    session.specs.width,
    session.specs.height,
    { centerX: cx, centerY: cy, starSize: size },
    state.videoMaskGrow
  );

  syncVideoWorkspace();
  if (state.videoScrubTimer !== null) window.clearTimeout(state.videoScrubTimer);
  state.videoScrubTimer = window.setTimeout(() => {
    void updateVideoPreviewFrame(state.videoScrubTime);
  }, 40);
}

async function startVideoExport(): Promise<void> {
  const session = state.videoSession;
  const calib = state.videoCalibration;
  if (!session || !calib) return;

  clearError();
  clearVideoExportResult();
  const controller = new AbortController();
  state.videoAbortController = controller;

  dom.videoExportBtn.hidden = true;
  dom.videoCancelBtn.hidden = false;
  dom.videoProgressPanel.hidden = false;
  dom.videoProgressTitle.textContent = 'Processing frames with WebCodecs…';
  dom.videoProgressStats.textContent = `Frame 0 / ${session.specs.estimatedTotalFrames}`;
  dom.videoProgressFill.style.width = '0%';

  try {
    const result = await processAndExportVideo(session, calib, {
      abortSignal: controller.signal,
      onProgress: (info) => {
        const pct = Math.min(100, Math.round((info.frame / Math.max(1, info.totalFrames)) * 100));
        dom.videoProgressFill.style.width = `${pct}%`;
        dom.videoProgressTitle.textContent =
          info.phase === 'finalizing' ? 'Muxing MP4 container & audio…' : 'Removing watermark & stabilizing frames…';
        dom.videoProgressStats.textContent = `Frame ${info.frame} / ${info.totalFrames} · ${info.processingFps.toFixed(1)} fps · ETA ${info.etaSeconds.toFixed(1)}s`;
      }
    });

    state.videoExportResult = result;
    const sizeMb = (result.blob.size / (1024 * 1024)).toFixed(2);
    dom.videoProgressFill.style.width = '100%';
    dom.videoProgressTitle.textContent = 'Export complete';
    dom.videoProgressStats.textContent = `${result.frameCount} frames · ${result.codecLabel} · ${sizeMb} MB · ${(result.elapsedMs / 1000).toFixed(1)}s`;
    dom.videoDownloadBtn.hidden = false;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      dom.videoProgressTitle.textContent = 'Export cancelled';
      dom.videoProgressStats.textContent = 'Ready';
    } else {
      dom.videoProgressPanel.hidden = true;
      showError(err instanceof Error ? err.message : 'Video export failed.');
    }
  } finally {
    state.videoAbortController = null;
    dom.videoExportBtn.hidden = false;
    dom.videoCancelBtn.hidden = true;
  }
}

// ============================================================
// Event Wiring
// ============================================================
function bindSliderDrag(
  stageEl: HTMLElement,
  handleEl: HTMLElement,
  onChange: (pct: number) => void,
  canDrag: () => boolean
): void {
  let dragging = false;

  const updateFromClientX = (clientX: number) => {
    const rect = stageEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0.02, Math.min(0.98, (clientX - rect.left) / rect.width));
    onChange(pct);
  };

  stageEl.addEventListener('pointerdown', (e) => {
    if (!canDrag()) return;
    dragging = true;
    stageEl.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  });

  stageEl.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  });

  const end = (e: PointerEvent) => {
    if (!dragging) return;
    dragging = false;
    try {
      stageEl.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
  };
  stageEl.addEventListener('pointerup', end);
  stageEl.addEventListener('pointercancel', end);

  handleEl.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      onChange(Math.max(0.02, state.sliderPct - 0.04));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      onChange(Math.min(0.98, state.sliderPct + 0.04));
    }
  });
}

function init(): void {
  // Mode switching
  dom.modeImageBtn.addEventListener('click', () => setAppMode('image'));
  dom.modeVideoBtn.addEventListener('click', () => setAppMode('video'));
  dom.dismissErrorBtn.addEventListener('click', clearError);

  // Image Dropzone & File Input
  dom.chooseBtn.addEventListener('click', () => dom.fileInput.click());
  dom.fileInput.addEventListener('change', () => {
    if (dom.fileInput.files && dom.fileInput.files.length > 0) {
      void addImageFiles(dom.fileInput.files);
      dom.fileInput.value = '';
    }
  });

  dom.dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dom.dropZone.classList.add('dragover');
  });
  dom.dropZone.addEventListener('dragleave', () => {
    dom.dropZone.classList.remove('dragover');
  });
  dom.dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dom.dropZone.classList.remove('dragover');
    if (e.dataTransfer?.files?.length) {
      void addImageFiles(e.dataTransfer.files);
    }
  });

  dom.sampleSquareBtn.addEventListener('click', async () => {
    const f = await createSampleImageFile('1:1');
    await addImageFiles([f]);
  });

  dom.sampleVerticalBtn.addEventListener('click', async () => {
    const f = await createSampleImageFile('9:16');
    await addImageFiles([f]);
  });

  // Image Preview Controls
  dom.modeSliderBtn.addEventListener('click', () => {
    state.layout = 'slider';
    syncImageWorkspace();
  });
  dom.modeSideBtn.addEventListener('click', () => {
    state.layout = 'side';
    syncImageWorkspace();
  });
  dom.zoom4xBtn.addEventListener('click', () => {
    state.zoom4x = !state.zoom4x;
    syncImageWorkspace();
  });

  dom.manualBrushBtn.addEventListener('click', () => {
    state.manualBrushMode = !state.manualBrushMode;
    if (state.manualBrushMode && state.layout !== 'slider') {
      state.layout = 'slider';
    }
    syncImageWorkspace();
  });

  dom.clearBrushBtn.addEventListener('click', () => {
    const item = getActiveImageItem();
    if (!item) return;
    item.manualBrushMask = null;
    processImageItem(item);
    syncImageWorkspace();
  });

  dom.showBoxToggle.addEventListener('change', () => {
    state.showBox = dom.showBoxToggle.checked;
    renderImagePreview();
  });
  dom.showMaskToggle.addEventListener('change', () => {
    state.showMask = dom.showMaskToggle.checked;
    renderImagePreview();
  });

  dom.exportFormatSelect.addEventListener('change', () => {
    state.exportFormat = dom.exportFormatSelect.value as ImageExportFormat;
    renderBatchGrid();
  });

  dom.downloadActiveBtn.addEventListener('click', () => {
    const item = getActiveImageItem();
    if (item) void downloadImageItem(item);
  });
  dom.topDownloadZipBtn.addEventListener('click', () => void downloadAllZip());
  dom.downloadZipBtn.addEventListener('click', () => void downloadAllZip());
  dom.downloadAllBtn.addEventListener('click', async () => {
    for (const item of state.items) {
      await downloadImageItem(item);
    }
  });
  dom.clearAllBtn.addEventListener('click', () => {
    state.items = [];
    state.activeId = null;
    syncImageWorkspace();
  });

  // Manual Brush Drawing + Compare Slider Drag
  let paintingBrush = false;
  dom.compareStage.addEventListener('pointerdown', (e) => {
    if (!state.manualBrushMode) return;
    const item = getActiveImageItem();
    if (!item) return;
    paintingBrush = true;
    dom.compareStage.setPointerCapture(e.pointerId);
    paintManualBrushAtClientPoint(item, e.clientX, e.clientY);
  });
  dom.compareStage.addEventListener('pointermove', (e) => {
    if (!paintingBrush || !state.manualBrushMode) return;
    const item = getActiveImageItem();
    if (item) paintManualBrushAtClientPoint(item, e.clientX, e.clientY);
  });
  const finishBrush = (e: PointerEvent) => {
    if (!paintingBrush) return;
    paintingBrush = false;
    try {
      dom.compareStage.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    const item = getActiveImageItem();
    if (item && item.manualBrushMask) {
      processImageItem(item);
      syncImageWorkspace();
    }
  };
  dom.compareStage.addEventListener('pointerup', finishBrush);
  dom.compareStage.addEventListener('pointercancel', finishBrush);

  bindSliderDrag(
    dom.compareStage,
    dom.compareHandle,
    (pct) => {
      state.sliderPct = pct;
      renderImagePreview();
    },
    () => !state.manualBrushMode
  );

  // Image Fine-Tune Panel
  dom.fineTuneToggle.addEventListener('click', () => {
    const open = dom.fineTuneToggle.getAttribute('aria-expanded') === 'true';
    dom.fineTuneToggle.setAttribute('aria-expanded', String(!open));
    dom.fineTuneBody.classList.toggle('open', !open);
  });

  const applyImageFineTune = () => {
    const item = getActiveImageItem();
    if (!item) return;
    const cx = Number(dom.sliderX.value);
    const cy = Number(dom.sliderY.value);
    const sz = Number(dom.sliderSize.value);
    state.maskGrow = Number(dom.sliderGrow.value);
    state.quality = dom.qualitySelect.value as RemovalQuality;
    item.manualWmOverride = { cx, cy, size: sz };
    processImageItem(item);
    syncImageWorkspace();
  };

  dom.sliderX.addEventListener('input', applyImageFineTune);
  dom.sliderY.addEventListener('input', applyImageFineTune);
  dom.sliderSize.addEventListener('input', applyImageFineTune);
  dom.sliderGrow.addEventListener('input', () => {
    state.maskGrow = Number(dom.sliderGrow.value);
    const item = getActiveImageItem();
    if (item) {
      processImageItem(item);
      syncImageWorkspace();
    }
  });
  dom.qualitySelect.addEventListener('change', () => {
    state.quality = dom.qualitySelect.value as RemovalQuality;
    const item = getActiveImageItem();
    if (item) {
      processImageItem(item);
      syncImageWorkspace();
    }
  });

  dom.resetWmBtn.addEventListener('click', () => {
    const item = getActiveImageItem();
    state.maskGrow = DEFAULT_MASK_GROW;
    state.quality = 'reverse-alpha';
    dom.qualitySelect.value = 'reverse-alpha';
    if (item) {
      item.manualWmOverride = null;
      item.manualBrushMask = null;
      processImageItem(item);
      syncImageWorkspace();
    }
  });

  dom.reprocessAllBtn.addEventListener('click', () => {
    for (const item of state.items) {
      processImageItem(item);
    }
    syncImageWorkspace();
  });

  // ============================================================
  // Video Mode Event Listeners
  // ============================================================
  dom.chooseVideoBtn.addEventListener('click', () => dom.videoFileInput.click());
  dom.videoFileInput.addEventListener('change', () => {
    if (dom.videoFileInput.files?.[0]) {
      void handleVideoFile(dom.videoFileInput.files[0]);
      dom.videoFileInput.value = '';
    }
  });

  dom.videoDropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dom.videoDropZone.classList.add('dragover');
  });
  dom.videoDropZone.addEventListener('dragleave', () => {
    dom.videoDropZone.classList.remove('dragover');
  });
  dom.videoDropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dom.videoDropZone.classList.remove('dragover');
    if (e.dataTransfer?.files?.[0]) {
      void handleVideoFile(e.dataTransfer.files[0]);
    }
  });

  dom.sampleVideo916Btn.addEventListener('click', async () => {
    clearError();
    dom.videoProcessingBar.classList.add('visible');
    dom.videoProcessingText.textContent = 'Generating sample 9:16 vertical MP4…';
    await nextPaint();
    try {
      const f = await createSampleVideoFile('9:16');
      await handleVideoFile(f);
    } catch (err) {
      dom.videoProcessingBar.classList.remove('visible');
      showError(err instanceof Error ? err.message : 'Unable to generate sample video.');
    }
  });

  dom.sampleVideo169Btn.addEventListener('click', async () => {
    clearError();
    dom.videoProcessingBar.classList.add('visible');
    dom.videoProcessingText.textContent = 'Generating sample 16:9 widescreen MP4…';
    await nextPaint();
    try {
      const f = await createSampleVideoFile('16:9');
      await handleVideoFile(f);
    } catch (err) {
      dom.videoProcessingBar.classList.remove('visible');
      showError(err instanceof Error ? err.message : 'Unable to generate sample video.');
    }
  });

  dom.videoSliderModeBtn.addEventListener('click', () => {
    state.videoLayout = 'slider';
    syncVideoWorkspace();
  });
  dom.videoSideModeBtn.addEventListener('click', () => {
    state.videoLayout = 'side';
    syncVideoWorkspace();
  });
  dom.videoZoom4xBtn.addEventListener('click', () => {
    state.videoZoom4x = !state.videoZoom4x;
    syncVideoWorkspace();
  });
  dom.videoShowBoxToggle.addEventListener('change', () => {
    state.videoShowBox = dom.videoShowBoxToggle.checked;
    renderVideoPreviewStage();
  });
  dom.videoShowMaskToggle.addEventListener('change', () => {
    state.videoShowMask = dom.videoShowMaskToggle.checked;
    renderVideoPreviewStage();
  });

  bindSliderDrag(
    dom.videoCompareStage,
    dom.videoCompareHandle,
    (pct) => {
      state.videoSliderPct = pct;
      renderVideoPreviewStage();
    },
    () => true
  );

  dom.videoScrubber.addEventListener('input', () => {
    const t = Number(dom.videoScrubber.value);
    state.videoScrubTime = t;
    if (state.videoSession) {
      dom.videoScrubLabel.textContent = `${t.toFixed(2)}s / ${state.videoSession.specs.duration.toFixed(2)}s`;
    }
    if (state.videoScrubTimer !== null) window.clearTimeout(state.videoScrubTimer);
    state.videoScrubTimer = window.setTimeout(() => {
      void updateVideoPreviewFrame(t);
    }, 35);
  });

  dom.videoFineTuneToggle.addEventListener('click', () => {
    const open = dom.videoFineTuneToggle.getAttribute('aria-expanded') === 'true';
    dom.videoFineTuneToggle.setAttribute('aria-expanded', String(!open));
    dom.videoFineTuneBody.classList.toggle('open', !open);
  });

  dom.videoSliderX.addEventListener('input', applyVideoBoxSliderUpdate);
  dom.videoSliderY.addEventListener('input', applyVideoBoxSliderUpdate);
  dom.videoSliderSize.addEventListener('input', applyVideoBoxSliderUpdate);
  dom.videoSliderGrow.addEventListener('input', applyVideoBoxSliderUpdate);

  dom.videoRecalibrateBtn.addEventListener('click', () => {
    const session = state.videoSession;
    if (!session) return;
    state.videoMaskGrow = DEFAULT_MASK_GROW;
    state.videoCalibration = buildCalibratedPatchFromMean(
      session.meanData,
      session.specs.width,
      session.specs.height,
      null,
      state.videoMaskGrow
    );
    syncVideoWorkspace();
    void updateVideoPreviewFrame(state.videoScrubTime);
  });

  dom.videoExportBtn.addEventListener('click', () => void startVideoExport());
  dom.videoCancelBtn.addEventListener('click', () => {
    state.videoAbortController?.abort();
  });
  dom.videoDownloadBtn.addEventListener('click', () => {
    if (state.videoExportResult) {
      triggerDownloadBlob(state.videoExportResult.blob, state.videoExportResult.filename);
    }
  });
}

init();
