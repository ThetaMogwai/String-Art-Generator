'use strict';

(() => {
  // DOM elements
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const dropPrompt = document.getElementById('dropPrompt');
  const filePreview = document.getElementById('filePreview');
  const thumbImg = document.getElementById('thumbImg');
  const fileNameEl = document.getElementById('fileName');
  const fileDimsEl = document.getElementById('fileDims');
  const changeImageBtn = document.getElementById('changeImageBtn');

  const colorButtons = Array.from(document.querySelectorAll('.seg-btn'));
  const invertRow = document.getElementById('invertRow');
  const invertHint = document.getElementById('invertHint');
  const invertInput = document.getElementById('invertInput');
  const imageSizeInput = document.getElementById('imageSizeInput');
  const imageSizeOut = document.getElementById('imageSizeOut');
  const nProjectionsInput = document.getElementById('nProjectionsInput');
  const nProjectionsOut = document.getElementById('nProjectionsOut');
  const nLinesInput = document.getElementById('nLinesInput');
  const nLinesOut = document.getElementById('nLinesOut');
  const contrastGroup = document.getElementById('contrastGroup');
  const contrastInput = document.getElementById('contrastInput');
  const contrastOut = document.getElementById('contrastOut');

  const generateBtn = document.getElementById('generateBtn');
  const progressWrap = document.getElementById('progressWrap');
  const statusText = document.getElementById('statusText');
  const progressPct = document.getElementById('progressPct');
  const progressBar = document.getElementById('progressBar');
  const errorBox = document.getElementById('errorBox');

  const alphaInput = document.getElementById('alphaInput');
  const alphaOut = document.getElementById('alphaOut');
  const lineWidthInput = document.getElementById('lineWidthInput');
  const lineWidthOut = document.getElementById('lineWidthOut');
  const reverseOrderInput = document.getElementById('reverseOrderInput');
  const logScaleRow = document.getElementById('logScaleRow');
  const logScaleInput = document.getElementById('logScaleInput');

  const exportPngBtn = document.getElementById('exportPngBtn');
  const exportSvgBtn = document.getElementById('exportSvgBtn');

  const tabButtons = Array.from(document.querySelectorAll('.tab-btn'));
  const statsBar = document.getElementById('statsBar');
  const emptyState = document.getElementById('emptyState');
  const outputCanvas = document.getElementById('outputCanvas');
  const ctx = outputCanvas.getContext('2d');

  // Application state
  const state = {
    colorMode: 'L',
    view: 'string_art',
    fileBaseName: 'string_art',
    sourceImage: null,       // HTMLImageElement / ImageBitmap
    sourceWidth: 0,
    sourceHeight: 0,
    thumbUrl: null,

    worker: null,
    running: false,
    jobId: 0,

    // Preprocessed & generated results
    palette: ['#000000'],
    effectiveColor: 'L',
    originalCanvas: null,    // circular original image
    sinogramCanvas: null,    // linear sinogram
    sinogramLogCanvas: null, // log-scale sinogram
    sinogramWidth: 0,
    sinogramHeight: 0,

    coords: null,            // Float32Array (4 * maxLines)
    colorIndices: null,      // Uint8Array (maxLines)
    lineCount: 0,
    targetLines: 0,
    elapsedMs: null,
    depleted: false,
  };

  // --- Helpers ---

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove('hidden');
  }

  function clearError() {
    errorBox.textContent = '';
    errorBox.classList.add('hidden');
  }

  function setProgress(text, fraction) {
    progressWrap.classList.remove('hidden');
    statusText.textContent = text;
    const pct = Math.max(0, Math.min(100, Math.round(fraction * 100)));
    progressPct.textContent = `${pct}%`;
    progressBar.style.width = `${pct}%`;
  }

  function updateStats() {
    if (!state.sourceImage) {
      statsBar.innerHTML = '<span>Drop an image to begin</span>';
      return;
    }
    const parts = [];
    if (state.lineCount > 0) {
      parts.push(`<span>${state.lineCount.toLocaleString()} lines${state.depleted ? ' (depleted)' : ''}</span>`);
      parts.push(`<span>${state.effectiveColor}</span>`);
      if (state.elapsedMs !== null) {
        parts.push(`<span>${(state.elapsedMs / 1000).toFixed(2)} s</span>`);
      }
    } else if (state.running) {
      parts.push('<span>Generating…</span>');
    } else {
      parts.push(`<span>${state.sourceWidth} × ${state.sourceHeight} px ready</span>`);
    }
    statsBar.innerHTML = parts.join('');
  }

  function updateControlVisibility() {
    const isCMYK = state.colorMode === 'CMYK';
    const isRGB = state.colorMode === 'RGB';

    contrastGroup.classList.toggle('hidden', !isCMYK);
    invertRow.classList.toggle('disabled', isRGB);
    invertHint.textContent = isRGB
      ? 'Not used in RGB mode'
      : isCMYK
      ? 'Invert black channel before pursuit'
      : 'Dark areas become dense threads';

    logScaleRow.classList.toggle('hidden', state.view !== 'sinogram');
  }

  function updateExportButtons() {
    const hasResult = state.lineCount > 0 && !state.running;
    exportPngBtn.disabled = !hasResult && !(state.view === 'sinogram' && state.sinogramCanvas);
    exportSvgBtn.disabled = !hasResult;
  }

  // --- Image loading ---

  async function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      showError('Please choose a valid image file (PNG, JPG, WebP, etc.).');
      return;
    }
    clearError();
    stopGeneration();

    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
      if (state.thumbUrl) {
        URL.revokeObjectURL(state.thumbUrl);
      }
      state.thumbUrl = URL.createObjectURL(file);
      state.sourceImage = bitmap;
      state.sourceWidth = bitmap.width;
      state.sourceHeight = bitmap.height;
      state.fileBaseName = file.name.replace(/\.[^.]+$/, '') || 'string_art';

      // Clear previous result
      state.coords = null;
      state.colorIndices = null;
      state.lineCount = 0;
      state.elapsedMs = null;
      state.depleted = false;
      state.originalCanvas = null;
      state.sinogramCanvas = null;
      state.sinogramLogCanvas = null;

      thumbImg.src = state.thumbUrl;
      fileNameEl.textContent = file.name;
      fileDimsEl.textContent = `${bitmap.width} × ${bitmap.height} px`;
      dropPrompt.classList.add('hidden');
      filePreview.classList.remove('hidden');
      generateBtn.disabled = false;
      progressWrap.classList.add('hidden');

      emptyState.classList.add('hidden');
      outputCanvas.classList.remove('hidden');
      render();
      updateStats();
      updateExportButtons();
    } catch (err) {
      showError(`Could not load image: ${err.message || err}`);
    }
  }

  function extractRgbaPixels(image, targetImageSize) {
    let w = image.width;
    let h = image.height;

    // Guard memory on huge photos while preserving crispness for integer block averaging
    const minDim = Math.min(w, h);
    const maxInputMin = Math.max(targetImageSize * 4, 800);
    if (minDim > maxInputMin) {
      const scale = maxInputMin / minDim;
      w = Math.round(w * scale);
      h = Math.round(h * scale);
    }

    const tmp = document.createElement('canvas');
    tmp.width = w;
    tmp.height = h;
    const tCtx = tmp.getContext('2d', { willReadFrequently: true });
    tCtx.drawImage(image, 0, 0, w, h);
    const imageData = tCtx.getImageData(0, 0, w, h);
    return { rgba: imageData.data, width: w, height: h };
  }

  // --- Offscreen canvas builders ---

  function rgbaToCanvas(rgba, width, height) {
    const c = document.createElement('canvas');
    c.width = width;
    c.height = height;
    const cCtx = c.getContext('2d');
    const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
    cCtx.putImageData(imgData, 0, 0);
    return c;
  }

  function buildLogSinogramCanvas(rgba, width, height) {
    const out = new Uint8ClampedArray(rgba.length);
    const logMax = Math.log(256);
    for (let i = 0; i < rgba.length; i += 4) {
      out[i] = Math.round((Math.log(rgba[i] + 1) / logMax) * 255);
      out[i + 1] = Math.round((Math.log(rgba[i + 1] + 1) / logMax) * 255);
      out[i + 2] = Math.round((Math.log(rgba[i + 2] + 1) / logMax) * 255);
      out[i + 3] = 255;
    }
    return rgbaToCanvas(out, width, height);
  }

  // --- Drawing helpers ---

  function drawSoftWhiteCircle(targetCtx, cx, cy, radius) {
    const feather = Math.max(2, radius * 0.015);
    const outer = radius + feather;
    const inner = Math.max(0, radius - feather * 0.5);
    const grad = targetCtx.createRadialGradient(cx, cy, inner, cx, cy, outer);
    grad.addColorStop(0, 'rgba(255, 255, 255, 1)');
    grad.addColorStop(0.65, 'rgba(255, 255, 255, 0.96)');
    grad.addColorStop(1, 'rgba(255, 255, 255, 0)');
    targetCtx.fillStyle = grad;
    targetCtx.beginPath();
    targetCtx.arc(cx, cy, outer, 0, Math.PI * 2);
    targetCtx.fill();
  }

  function getScaledLineWidth(radius) {
    // Matches matplotlib linewidths=0.4 pt on a 10x10 inch figure (~7.7in circle diameter)
    const baseWidth = parseFloat(lineWidthInput.value);
    const diameter = radius * 2;
    return Math.max(0.2, (baseWidth / (72 * 7.7)) * diameter);
  }

  function drawLinesRange(targetCtx, cx, cy, radius, startIdx, endIdx, reverse) {
    if (!state.coords || !state.colorIndices || state.lineCount === 0) return;

    const alpha = parseFloat(alphaInput.value);
    const lineWidth = getScaledLineWidth(radius);
    const palette = state.palette;
    const coords = state.coords;
    const colorIndices = state.colorIndices;

    targetCtx.save();
    targetCtx.lineWidth = lineWidth;
    targetCtx.lineCap = 'butt';
    targetCtx.globalAlpha = alpha;

    // Group consecutive lines of the same color to minimize canvas state changes
    let activeColor = -1;
    let pathOpen = false;

    const step = reverse ? -1 : 1;
    const from = reverse ? endIdx - 1 : startIdx;
    const to = reverse ? startIdx - 1 : endIdx;

    for (let i = from; i !== to; i += step) {
      const ci = colorIndices[i];
      if (ci !== activeColor) {
        if (pathOpen) targetCtx.stroke();
        activeColor = ci;
        targetCtx.strokeStyle = palette[ci] || '#000000';
        targetCtx.beginPath();
        pathOpen = true;
      }
      const b4 = i * 4;
      targetCtx.moveTo(cx + coords[b4] * radius, cy - coords[b4 + 1] * radius);
      targetCtx.lineTo(cx + coords[b4 + 2] * radius, cy - coords[b4 + 3] * radius);
    }

    if (pathOpen) targetCtx.stroke();
    targetCtx.restore();
  }

  function drawCircularPreview(targetCtx, cx, cy, radius) {
    const img = state.sourceImage;
    if (!img) return;

    const side = Math.min(img.width, img.height);
    const sx = (img.width - side) / 2;
    const sy = (img.height - side) / 2;

    targetCtx.save();
    targetCtx.beginPath();
    targetCtx.arc(cx, cy, radius, 0, Math.PI * 2);
    targetCtx.clip();
    if (state.colorMode === 'L') {
      targetCtx.filter = 'grayscale(1)';
    }
    targetCtx.drawImage(img, sx, sy, side, side, cx - radius, cy - radius, radius * 2, radius * 2);
    targetCtx.restore();

    targetCtx.save();
    targetCtx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
    targetCtx.lineWidth = 2;
    targetCtx.beginPath();
    targetCtx.arc(cx, cy, radius, 0, Math.PI * 2);
    targetCtx.stroke();
    targetCtx.restore();
  }

  function renderStringArt(targetCanvas, size, transparentBg) {
    targetCanvas.width = size;
    targetCanvas.height = size;
    const tCtx = targetCanvas.getContext('2d');
    tCtx.clearRect(0, 0, size, size);

    if (!transparentBg) {
      tCtx.fillStyle = '#050609';
      tCtx.fillRect(0, 0, size, size);
    }

    const cx = size / 2;
    const cy = size / 2;
    const radius = size * 0.46;

    if (state.lineCount === 0 && !state.running) {
      drawCircularPreview(tCtx, cx, cy, radius);
      return;
    }

    drawSoftWhiteCircle(tCtx, cx, cy, radius);
    drawLinesRange(tCtx, cx, cy, radius, 0, state.lineCount, reverseOrderInput.checked);
  }

  function renderComparison(targetCanvas, width, transparentBg) {
    const height = Math.round(width * 0.52);
    targetCanvas.width = width;
    targetCanvas.height = height;
    const tCtx = targetCanvas.getContext('2d');
    tCtx.clearRect(0, 0, width, height);

    if (!transparentBg) {
      tCtx.fillStyle = '#050609';
      tCtx.fillRect(0, 0, width, height);
    }

    const radius = height * 0.43;
    const leftCx = width * 0.27;
    const rightCx = width * 0.73;
    const cy = height * 0.5;

    // Left: circular original image
    if (state.originalCanvas) {
      tCtx.drawImage(
        state.originalCanvas,
        leftCx - radius,
        cy - radius,
        radius * 2,
        radius * 2
      );
    } else if (state.sourceImage) {
      drawCircularPreview(tCtx, leftCx, cy, radius);
    }

    // Right: string art
    if (state.lineCount > 0 || state.running) {
      drawSoftWhiteCircle(tCtx, rightCx, cy, radius);
      drawLinesRange(tCtx, rightCx, cy, radius, 0, state.lineCount, reverseOrderInput.checked);
    } else {
      tCtx.save();
      tCtx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
      tCtx.setLineDash([6, 6]);
      tCtx.lineWidth = 2;
      tCtx.beginPath();
      tCtx.arc(rightCx, cy, radius, 0, Math.PI * 2);
      tCtx.stroke();
      tCtx.restore();
    }
  }

  function renderSinogram(targetCanvas, width, transparentBg) {
    const height = Math.round(width * 0.52);
    targetCanvas.width = width;
    targetCanvas.height = height;
    const tCtx = targetCanvas.getContext('2d');
    tCtx.clearRect(0, 0, width, height);

    if (!transparentBg) {
      tCtx.fillStyle = '#050609';
      tCtx.fillRect(0, 0, width, height);
    }

    const pad = Math.round(width * 0.05);
    const leftSize = Math.min(height - pad * 2, Math.round(width * 0.3));
    const leftX = pad;
    const leftY = (height - leftSize) / 2;

    if (state.originalCanvas) {
      tCtx.drawImage(state.originalCanvas, leftX, leftY, leftSize, leftSize);
    } else if (state.sourceImage) {
      drawCircularPreview(tCtx, leftX + leftSize / 2, leftY + leftSize / 2, leftSize / 2);
    }

    const sinoX = leftX + leftSize + Math.round(width * 0.06);
    const sinoW = width - sinoX - pad;
    const sinoH = height - Math.round(pad * 2.1);
    const sinoY = Math.round(pad * 0.75);

    const sinoSrc = logScaleInput.checked ? state.sinogramLogCanvas : state.sinogramCanvas;
    if (!sinoSrc) {
      tCtx.save();
      tCtx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
      tCtx.strokeRect(sinoX, sinoY, sinoW, sinoH);
      tCtx.fillStyle = '#667085';
      tCtx.font = `${Math.max(13, Math.round(width * 0.014))}px sans-serif`;
      tCtx.textAlign = 'center';
      tCtx.fillText('Generate to compute the sinogram', sinoX + sinoW / 2, sinoY + sinoH / 2);
      tCtx.restore();
      return;
    }

    tCtx.drawImage(sinoSrc, sinoX, sinoY, sinoW, sinoH);
    tCtx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
    tCtx.lineWidth = 1;
    tCtx.strokeRect(sinoX, sinoY, sinoW, sinoH);

    // Axis ticks and labels
    const fontSize = Math.max(11, Math.round(width * 0.011));
    tCtx.fillStyle = '#c9d1df';
    tCtx.font = `${fontSize}px sans-serif`;
    tCtx.textAlign = 'center';
    tCtx.textBaseline = 'top';

    const angleTicks = [0, 45, 90, 135, 180];
    for (const deg of angleTicks) {
      const tx = sinoX + (deg / 180) * sinoW;
      tCtx.beginPath();
      tCtx.moveTo(tx, sinoY + sinoH);
      tCtx.lineTo(tx, sinoY + sinoH + 5);
      tCtx.stroke();
      tCtx.fillText(`${deg}`, tx, sinoY + sinoH + 8);
    }

    tCtx.fillText(
      'Projection angle (degrees)',
      sinoX + sinoW / 2,
      sinoY + sinoH + fontSize + 14
    );

    const halfR = Math.floor((state.sinogramHeight - 1) / 2);
    tCtx.textAlign = 'right';
    tCtx.textBaseline = 'middle';
    const yTicks = [
      { label: `-${halfR}`, frac: 0 },
      { label: '0', frac: 0.5 },
      { label: `${halfR}`, frac: 1 },
    ];
    for (const yt of yTicks) {
      const ty = sinoY + yt.frac * sinoH;
      tCtx.beginPath();
      tCtx.moveTo(sinoX - 5, ty);
      tCtx.lineTo(sinoX, ty);
      tCtx.stroke();
      tCtx.fillText(yt.label, sinoX - 8, ty);
    }

    tCtx.save();
    tCtx.translate(sinoX - fontSize * 3.1, sinoY + sinoH / 2);
    tCtx.rotate(-Math.PI / 2);
    tCtx.textAlign = 'center';
    tCtx.fillText('Projection position (pixels)', 0, 0);
    tCtx.restore();
  }

  function render() {
    if (!state.sourceImage) return;
    if (state.view === 'string_art') {
      renderStringArt(outputCanvas, 900, false);
    } else if (state.view === 'comparison') {
      renderComparison(outputCanvas, 1280, false);
    } else {
      renderSinogram(outputCanvas, 1280, false);
    }
  }

  function drawIncrementalBatch(startIdx, endIdx) {
    if (state.view === 'string_art') {
      const size = outputCanvas.width;
      drawLinesRange(ctx, size / 2, size / 2, size * 0.46, startIdx, endIdx, false);
    } else if (state.view === 'comparison') {
      const w = outputCanvas.width;
      const h = outputCanvas.height;
      drawLinesRange(ctx, w * 0.73, h * 0.5, h * 0.43, startIdx, endIdx, false);
    }
  }

  // --- Worker lifecycle ---

  function stopGeneration() {
    if (state.worker) {
      state.worker.terminate();
      state.worker = null;
    }
    if (state.running) {
      state.running = false;
      generateBtn.classList.remove('is-running');
      generateBtn.textContent = 'Generate String Art';
      setProgress('Stopped', state.targetLines ? state.lineCount / state.targetLines : 0);
      if (state.lineCount > 0) {
        render();
      }
      updateStats();
      updateExportButtons();
    }
  }

  function startGeneration() {
    if (!state.sourceImage) return;
    clearError();
    if (state.running) {
      stopGeneration();
      return;
    }

    const imageSize = parseInt(imageSizeInput.value, 10);
    const nProjections = parseInt(nProjectionsInput.value, 10);
    const nLines = parseInt(nLinesInput.value, 10);
    const contrast = parseFloat(contrastInput.value);

    const { rgba, width, height } = extractRgbaPixels(state.sourceImage, imageSize);

    state.jobId += 1;
    const activeJobId = state.jobId;
    state.running = true;
    state.targetLines = nLines;
    state.lineCount = 0;
    state.elapsedMs = null;
    state.depleted = false;
    state.coords = new Float32Array(nLines * 4);
    state.colorIndices = new Uint8Array(nLines);
    state.originalCanvas = null;
    state.sinogramCanvas = null;
    state.sinogramLogCanvas = null;

    generateBtn.classList.add('is-running');
    generateBtn.textContent = 'Stop Generation';
    setProgress('Starting worker…', 0);
    updateStats();
    updateExportButtons();

    emptyState.classList.add('hidden');
    outputCanvas.classList.remove('hidden');

    const worker = new Worker('worker.js');
    state.worker = worker;

    worker.onmessage = (e) => {
      const msg = e.data;
      if (msg.jobId !== activeJobId) return;

      if (msg.type === 'status') {
        setProgress(msg.message, msg.progress);
      } else if (msg.type === 'preprocessed') {
        state.palette = msg.palette;
        state.effectiveColor = msg.effectiveColor;
        state.originalCanvas = rgbaToCanvas(msg.originalRgba, msg.originalSize, msg.originalSize);
        state.sinogramWidth = msg.sinogramWidth;
        state.sinogramHeight = msg.sinogramHeight;
        state.sinogramCanvas = rgbaToCanvas(msg.sinogramRgba, msg.sinogramWidth, msg.sinogramHeight);
        state.sinogramLogCanvas = buildLogSinogramCanvas(
          msg.sinogramRgba,
          msg.sinogramWidth,
          msg.sinogramHeight
        );
        render();
      } else if (msg.type === 'batch') {
        const startIdx = state.lineCount;
        const count = msg.colorIndices.length;
        state.coords.set(msg.coords, startIdx * 4);
        state.colorIndices.set(msg.colorIndices, startIdx);
        state.lineCount = msg.generated;

        drawIncrementalBatch(startIdx, state.lineCount);

        const frac = 0.25 + (msg.generated / msg.total) * 0.75;
        setProgress(
          `Drawing lines… ${msg.generated.toLocaleString()} / ${msg.total.toLocaleString()}`,
          frac
        );
      } else if (msg.type === 'done') {
        state.running = false;
        state.elapsedMs = msg.elapsedMs;
        state.depleted = msg.depleted;
        state.palette = msg.palette;
        worker.terminate();
        state.worker = null;

        generateBtn.classList.remove('is-running');
        generateBtn.textContent = 'Generate String Art';

        const note = msg.depleted ? ' (sinogram depleted)' : '';
        setProgress(
          `Done · ${msg.generated.toLocaleString()} lines in ${(msg.elapsedMs / 1000).toFixed(2)} s${note}`,
          1
        );

        // Final render in exact configured order (reverse by default, matching visual.py)
        render();
        updateStats();
        updateExportButtons();
      } else if (msg.type === 'error') {
        state.running = false;
        worker.terminate();
        state.worker = null;
        generateBtn.classList.remove('is-running');
        generateBtn.textContent = 'Generate String Art';
        showError(msg.message);
        updateStats();
        updateExportButtons();
      }
    };

    worker.onerror = (err) => {
      state.running = false;
      worker.terminate();
      state.worker = null;
      generateBtn.classList.remove('is-running');
      generateBtn.textContent = 'Generate String Art';
      showError(err.message || 'Web Worker error.');
      updateStats();
      updateExportButtons();
    };

    worker.postMessage(
      {
        type: 'generate',
        jobId: activeJobId,
        rgba,
        width,
        height,
        config: {
          colorMode: state.colorMode,
          invert: invertInput.checked,
          imageSize,
          nProjections,
          nLines,
          contrast,
        },
      },
      [rgba.buffer]
    );
  }

  // --- Export ---

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportPng() {
    const exp = document.createElement('canvas');
    let suffix = '';
    if (state.view === 'string_art') {
      renderStringArt(exp, 2000, true);
      suffix = `stringart_${state.effectiveColor}_${state.lineCount}`;
    } else if (state.view === 'comparison') {
      renderComparison(exp, 2400, true);
      suffix = `comparison_${state.effectiveColor}_${state.lineCount}`;
    } else {
      renderSinogram(exp, 2000, true);
      suffix = `sinogram_${state.effectiveColor}`;
    }

    exp.toBlob((blob) => {
      if (blob) {
        triggerDownload(blob, `${state.fileBaseName}_${suffix}.png`);
      }
    }, 'image/png');
  }

  function exportSvg() {
    if (!state.coords || state.lineCount === 0) return;
    const size = 1000;
    const cx = size / 2;
    const cy = size / 2;
    const radius = 480;
    const alpha = parseFloat(alphaInput.value);
    const strokeWidth = getScaledLineWidth(radius).toFixed(3);
    const reverse = reverseOrderInput.checked;

    const parts = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}" width="${size}" height="${size}">`,
      `<circle cx="${cx}" cy="${cy}" r="${radius}" fill="#ffffff"/>`,
      `<g fill="none" stroke-width="${strokeWidth}" stroke-opacity="${alpha}">`,
    ];

    const start = reverse ? state.lineCount - 1 : 0;
    const end = reverse ? -1 : state.lineCount;
    const step = reverse ? -1 : 1;

    for (let i = start; i !== end; i += step) {
      const b4 = i * 4;
      const x1 = (cx + state.coords[b4] * radius).toFixed(2);
      const y1 = (cy - state.coords[b4 + 1] * radius).toFixed(2);
      const x2 = (cx + state.coords[b4 + 2] * radius).toFixed(2);
      const y2 = (cy - state.coords[b4 + 3] * radius).toFixed(2);
      const color = state.palette[state.colorIndices[i]] || '#000000';
      parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}"/>`);
    }

    parts.push('</g></svg>');
    const blob = new Blob([parts.join('\n')], { type: 'image/svg+xml;charset=utf-8' });
    triggerDownload(
      blob,
      `${state.fileBaseName}_stringart_${state.effectiveColor}_${state.lineCount}.svg`
    );
  }

  // --- Event wiring ---

  dropzone.addEventListener('click', (e) => {
    if (e.target === changeImageBtn) return;
    fileInput.click();
  });
  changeImageBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  });

  ['dragenter', 'dragover'].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add('drag-over');
    });
  });
  ['dragleave', 'drop'].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove('drag-over');
    });
  });
  dropzone.addEventListener('drop', (e) => {
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  // Allow dropping anywhere on the stage canvas area
  document.addEventListener('dragover', (e) => e.preventDefault());
  document.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  colorButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      colorButtons.forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-checked', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-checked', 'true');
      state.colorMode = btn.dataset.color;
      updateControlVisibility();
      if (state.lineCount === 0) render();
    });
  });

  imageSizeInput.addEventListener('input', () => {
    imageSizeOut.textContent = `${imageSizeInput.value} px`;
  });
  nProjectionsInput.addEventListener('input', () => {
    nProjectionsOut.textContent = nProjectionsInput.value;
  });
  nLinesInput.addEventListener('input', () => {
    nLinesOut.textContent = parseInt(nLinesInput.value, 10).toLocaleString();
  });
  contrastInput.addEventListener('input', () => {
    contrastOut.textContent = parseFloat(contrastInput.value).toFixed(1);
  });

  alphaInput.addEventListener('input', () => {
    alphaOut.textContent = parseFloat(alphaInput.value).toFixed(2);
    if (!state.running) render();
  });
  lineWidthInput.addEventListener('input', () => {
    lineWidthOut.textContent = parseFloat(lineWidthInput.value).toFixed(2);
    if (!state.running) render();
  });
  reverseOrderInput.addEventListener('change', () => {
    if (!state.running) render();
  });
  logScaleInput.addEventListener('change', () => {
    render();
  });

  tabButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      tabButtons.forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      state.view = btn.dataset.view;
      updateControlVisibility();
      updateExportButtons();
      render();
    });
  });

  generateBtn.addEventListener('click', startGeneration);
  exportPngBtn.addEventListener('click', exportPng);
  exportSvgBtn.addEventListener('click', exportSvg);

  updateControlVisibility();
  updateExportButtons();
})();
