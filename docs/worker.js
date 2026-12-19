/**
 * Web Worker implementing an optimized pure-JavaScript port of:
 *   - preprocessing.py (color conversion, block-average resize, circular mask, angles)
 *   - sinogram.py      (discrete Radon transform & analytical line Radon transform)
 *   - string_art.py    (greedy residual-sinogram line pursuit)
 *
 * Key optimizations over a literal NumPy port:
 *   1. Planar Float32Array sinogram layout [channel, offset, theta] for contiguous scans.
 *   2. Exact closed-form chord-intersection bounds [sMin, sMax] per column (no full-column scan).
 *   3. Precomputed trig & inverse projection-length lookup tables (zero per-cell divisions/trig).
 *   4. In-place subtraction (zero allocations inside the greedy loop).
 *   5. Per-column argmax tracking so each iteration scans only C * nProjections entries.
 *   6. Transferable Float32Array/Uint8Array batches for live progressive canvas rendering.
 */

'use strict';

const COLOR_CHANNELS = {
  1: ['#000000'],
  3: ['#ff0000', '#008000', '#0000ff'],
  4: ['#00ffff', '#ff00ff', '#ffff00', '#000000'],
};

/**
 * Convert raw RGBA pixel data to original (visualization) and working (sinogram)
 * planar float arrays, matching preprocessing.load_image & Pillow conversions.
 */
function convertColorMode(rgba, width, height, requestedColor, invert) {
  const nPixels = width * height;
  const effectiveColor =
    requestedColor === 'RGB' || requestedColor === 'CMYK' ? requestedColor : 'L';

  // ITU-R 601-2 luma transform matching Pillow's Image.convert('L')
  const gray = new Float32Array(nPixels);
  for (let i = 0; i < nPixels; i++) {
    const p = i << 2;
    const l = (rgba[p] * 19595 + rgba[p + 1] * 38470 + rgba[p + 2] * 7471 + 0x8000) >> 16;
    gray[i] = l;
  }

  let originalChannels;
  let original;
  let workChannels;
  let work;

  if (effectiveColor === 'RGB') {
    originalChannels = 3;
    workChannels = 3;
    original = new Float32Array(3 * nPixels);
    work = new Float32Array(3 * nPixels);
    for (let i = 0; i < nPixels; i++) {
      const p = i << 2;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      original[i] = r;
      original[nPixels + i] = g;
      original[2 * nPixels + i] = b;
      work[i] = r;
      work[nPixels + i] = g;
      work[2 * nPixels + i] = b;
    }
  } else if (effectiveColor === 'CMYK') {
    originalChannels = 3;
    workChannels = 4;
    original = new Float32Array(3 * nPixels);
    work = new Float32Array(4 * nPixels);
    for (let i = 0; i < nPixels; i++) {
      const p = i << 2;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const k = gray[i];
      original[i] = r;
      original[nPixels + i] = g;
      original[2 * nPixels + i] = b;
      // Pillow RGB -> CMYK sets C=255-R, M=255-G, Y=255-B, and preprocessing.py replaces K with grayscale
      work[i] = 255 - r;
      work[nPixels + i] = 255 - g;
      work[2 * nPixels + i] = 255 - b;
      work[3 * nPixels + i] = invert ? 255 - k : k;
    }
  } else {
    originalChannels = 1;
    workChannels = 1;
    original = new Float32Array(nPixels);
    work = new Float32Array(nPixels);
    for (let i = 0; i < nPixels; i++) {
      const v = gray[i];
      original[i] = v;
      work[i] = invert ? 255 - v : v;
    }
  }

  return {
    effectiveColor,
    original,
    originalChannels,
    work,
    workChannels,
    width,
    height,
  };
}

/**
 * Downscale a planar image by integer block averaging, matching preprocessing.resize_image.
 */
function resizePlanar(data, channels, width, height, factor) {
  const newW = Math.floor(width / factor);
  const newH = Math.floor(height / factor);
  const oldSize = width * height;
  const newSize = newW * newH;
  const out = new Float32Array(channels * newSize);
  const invBlock = 1 / (factor * factor);

  for (let c = 0; c < channels; c++) {
    const srcOff = c * oldSize;
    const dstOff = c * newSize;
    for (let ny = 0; ny < newH; ny++) {
      const sy0 = ny * factor;
      for (let nx = 0; nx < newW; nx++) {
        const sx0 = nx * factor;
        let sum = 0;
        for (let dy = 0; dy < factor; dy++) {
          const rowOff = srcOff + (sy0 + dy) * width + sx0;
          for (let dx = 0; dx < factor; dx++) {
            sum += data[rowOff + dx];
          }
        }
        out[dstOff + ny * newW + nx] = sum * invBlock;
      }
    }
  }

  return { data: out, width: newW, height: newH };
}

/**
 * Center-crop to an exact odd square (2*radius + 1) and apply a circular mask.
 * Matches preprocessing.image_geometry while preventing even-size boundary clipping.
 */
function cropAndMaskCircular(original, origC, work, workC, width, height) {
  const radius = Math.floor((Math.min(width, height) - 1) / 2);
  if (radius < 1) {
    throw new Error('Image is too small to generate string art.');
  }

  const diameter = 2 * radius + 1;
  const srcCenterX = Math.floor(width / 2);
  const srcCenterY = Math.floor(height / 2);
  const startX = srcCenterX - radius;
  const startY = srcCenterY - radius;
  const oldSize = width * height;
  const newSize = diameter * diameter;
  const r2 = radius * radius;

  const mask = new Uint8Array(newSize);
  const xCoord = new Float32Array(newSize);
  const yCoord = new Float32Array(newSize);
  const origOut = new Float32Array(origC * newSize);
  const workOut = new Float32Array(workC * newSize);

  const activeIndices = [];

  for (let y = 0; y < diameter; y++) {
    const sy = startY + y;
    const yc = radius - y;
    const yc2 = yc * yc;
    const rowDst = y * diameter;
    const rowSrc = sy * width + startX;

    for (let x = 0; x < diameter; x++) {
      const xc = x - radius;
      const idx = rowDst + x;
      xCoord[idx] = xc;
      yCoord[idx] = yc;

      if (xc * xc + yc2 <= r2) {
        mask[idx] = 1;
        activeIndices.push(idx);
        const sIdx = rowSrc + x;
        for (let c = 0; c < origC; c++) {
          origOut[c * newSize + idx] = original[c * oldSize + sIdx];
        }
        for (let c = 0; c < workC; c++) {
          workOut[c * newSize + idx] = work[c * oldSize + sIdx];
        }
      }
    }
  }

  return {
    original: origOut,
    work: workOut,
    xCoord,
    yCoord,
    mask,
    activeIndices: Int32Array.from(activeIndices),
    radius,
    diameter,
  };
}

/**
 * Precompute projection angles in [0, pi) and trig tables.
 */
function prepareAngles(nProjections) {
  const angles = new Float64Array(nProjections);
  const cosTheta = new Float64Array(nProjections);
  const sinTheta = new Float64Array(nProjections);
  const step = Math.PI / nProjections;

  for (let i = 0; i < nProjections; i++) {
    const a = i * step;
    angles[i] = a;
    cosTheta[i] = Math.cos(a);
    sinTheta[i] = Math.sin(a);
  }

  return { angles, cosTheta, sinTheta, step };
}

/**
 * Precompute parallel chord lengths of the circle for Radon normalization.
 * Matches np.linspace(-radius, radius, diameter + 2)[1:-1].
 */
function computeProjectionLengths(radius, diameter) {
  const projLen = new Float64Array(diameter);
  const invProjLen = new Float64Array(diameter);
  const step = (2 * radius) / (diameter + 1);
  const r2 = radius * radius;

  for (let k = 0; k < diameter; k++) {
    const p = -radius + (k + 1) * step;
    const len = 2 * Math.sqrt(r2 - p * p);
    projLen[k] = len;
    invProjLen[k] = 1 / len;
  }

  return { projLen, invProjLen };
}

/**
 * Compute discrete Radon transform / sinogram for a circular planar image.
 * Output layout: planar Float32Array [channel, offset, theta] of size C * diameter * nProjections.
 */
function generateSinogramImage(
  image,
  channels,
  xCoord,
  yCoord,
  activeIndices,
  anglesData,
  radius,
  diameter,
  invProjLen,
  onProgress
) {
  const { cosTheta, sinTheta } = anglesData;
  const nAngles = cosTheta.length;
  const imgSize = diameter * diameter;

  // Detector must fit the square diagonal
  const sRadius = Math.ceil(Math.sqrt(radius * radius + radius * radius));
  const sDiameter = 2 * sRadius + 1;
  const cropStart = sRadius - radius;

  const sinogram = new Float32Array(channels * diameter * nAngles);
  const tempDet = new Float32Array(channels * sDiameter);
  const nActive = activeIndices.length;

  // Pre-pack active pixel coordinates & channel values for cache-friendly inner loop
  const ax = new Float32Array(nActive);
  const ay = new Float32Array(nActive);
  const av = new Float32Array(nActive * channels);
  for (let p = 0; p < nActive; p++) {
    const idx = activeIndices[p];
    ax[p] = xCoord[idx];
    ay[p] = yCoord[idx];
    const base = p * channels;
    for (let c = 0; c < channels; c++) {
      av[base + c] = image[c * imgSize + idx];
    }
  }

  const planeSize = diameter * nAngles;

  for (let a = 0; a < nAngles; a++) {
    const ct = cosTheta[a];
    const st = sinTheta[a];
    tempDet.fill(0);

    for (let p = 0; p < nActive; p++) {
      const proj = ax[p] * ct + ay[p] * st + sRadius;
      const lower = Math.floor(proj);
      const weight = proj - lower;
      const wLow = 1 - weight;
      const base = p * channels;

      for (let c = 0; c < channels; c++) {
        const val = av[base + c];
        if (val !== 0) {
          const detOff = c * sDiameter + lower;
          tempDet[detOff] += wLow * val;
          tempDet[detOff + 1] += weight * val;
        }
      }
    }

    // Crop to circle diameter and normalize by parallel chord length
    for (let c = 0; c < channels; c++) {
      const sOff = c * planeSize + a;
      const dOff = c * sDiameter + cropStart;
      for (let r = 0; r < diameter; r++) {
        sinogram[sOff + r * nAngles] = tempDet[dOff + r] * invProjLen[r];
      }
    }

    if (onProgress && (a % 15 === 0 || a === nAngles - 1)) {
      onProgress((a + 1) / nAngles);
    }
  }

  return sinogram;
}

/**
 * Compute average intensity of a centered horizontal line sinogram,
 * matching generate_sinogram_line(0, nAngles // 2, ...).mean().
 */
function computeReferenceLineMean(radius, diameter, nAngles, step, invProjLen) {
  const theta = Math.floor(nAngles / 2);
  const r2 = radius * radius;
  const halfChord = radius; // offset = 0
  let total = 0;

  for (let t = 0; t < nAngles; t++) {
    if (t === theta) {
      // Matches sinogram.py: missing column has 1 at center bin, NOT divided by projection_length
      total += 255;
      continue;
    }
    const d = Math.abs(t - theta);
    const sinD = Math.abs(Math.sin(d * step));
    const sin2 = sinD * sinD;
    const invSin2 = 1 / sin2;
    const coeff = 255 / sinD;

    const half = halfChord * sinD;
    let sMin = Math.max(0, Math.floor(-half) + radius - 1);
    let sMax = Math.min(diameter - 1, Math.ceil(half) + radius + 1);

    for (let sIdx = sMin; sIdx <= sMax; sIdx++) {
      const s = sIdx - radius;
      if (s * s * invSin2 <= r2) {
        total += coeff * invProjLen[sIdx];
      }
    }
  }

  return total / (diameter * nAngles);
}

/**
 * Convert a planar image [C, H, W] (values ~[0, 255]) into RGBA Uint8ClampedArray.
 */
function planarToRgba(data, channels, width, height, mask) {
  const size = width * height;
  const rgba = new Uint8ClampedArray(size * 4);

  let minVal = 0;
  let maxVal = 255;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }
  const scale = 255 / (maxVal - minVal || 1);

  for (let i = 0; i < size; i++) {
    const p = i << 2;
    if (channels === 1) {
      const g = (data[i] - minVal) * scale;
      rgba[p] = g;
      rgba[p + 1] = g;
      rgba[p + 2] = g;
    } else {
      rgba[p] = (data[i] - minVal) * scale;
      rgba[p + 1] = (data[size + i] - minVal) * scale;
      rgba[p + 2] = (data[2 * size + i] - minVal) * scale;
    }
    rgba[p + 3] = mask ? (mask[i] ? 255 : 0) : 255;
  }

  return rgba;
}

/**
 * Greedy residual-sinogram line pursuit with closed-form chord bounds
 * and per-column argmax tracking.
 */
function runGreedyPursuit(
  sinogram,
  channels,
  diameter,
  radius,
  anglesData,
  invProjLen,
  nLines,
  contrast,
  onBatch
) {
  const { angles, step } = anglesData;
  const nAngles = angles.length;
  const planeSize = diameter * nAngles;
  const r2 = radius * radius;

  // Step 1: Normalize sinogram intensity relative to a single line (matches string_art.py)
  let sum = 0;
  for (let i = 0; i < sinogram.length; i++) {
    sum += sinogram[i];
  }
  if (sum <= 0) {
    return { generated: 0, depleted: true };
  }

  const refMean = computeReferenceLineMean(radius, diameter, nAngles, step, invProjLen);
  const multiplier = (nLines * refMean) / (sum / planeSize);
  for (let i = 0; i < sinogram.length; i++) {
    sinogram[i] *= multiplier;
  }

  // CMYK black channel contrast multiplier
  if (channels === 4) {
    const kOff = 3 * planeSize;
    for (let i = 0; i < planeSize; i++) {
      sinogram[kOff + i] *= contrast;
    }
  }

  // Step 2: Precompute delta lookup tables indexed by |t - theta|
  const cosTable = new Float64Array(nAngles);
  const absSinTable = new Float64Array(nAngles);
  const invSin2Table = new Float64Array(nAngles);
  const coeffTable = new Float64Array(nAngles);
  for (let d = 1; d < nAngles; d++) {
    const angle = d * step;
    const c = Math.cos(angle);
    const s = Math.abs(Math.sin(angle));
    cosTable[d] = c;
    absSinTable[d] = s;
    invSin2Table[d] = 1 / (s * s);
    coeffTable[d] = 255 / s;
  }

  // Step 3: Initialize per-column maximum tracker: [channel * nAngles + theta]
  const nCols = channels * nAngles;
  const colMaxVal = new Float32Array(nCols);
  const colMaxRow = new Int32Array(nCols);

  function recomputeColMax(c, t) {
    const base = c * planeSize + t;
    let bestVal = -1;
    let bestRow = 0;
    for (let r = 0; r < diameter; r++) {
      const v = sinogram[base + r * nAngles];
      if (v > bestVal) {
        bestVal = v;
        bestRow = r;
      }
    }
    const ci = c * nAngles + t;
    colMaxVal[ci] = bestVal;
    colMaxRow[ci] = bestRow;
  }

  for (let c = 0; c < channels; c++) {
    for (let t = 0; t < nAngles; t++) {
      recomputeColMax(c, t);
    }
  }

  // Step 4: Iterative line extraction with batched streaming to UI
  const BATCH_SIZE = 200;
  let batchCoords = new Float32Array(BATCH_SIZE * 4);
  let batchColors = new Uint8Array(BATCH_SIZE);
  let batchCount = 0;
  let generated = 0;
  let depleted = false;

  for (let iter = 0; iter < nLines; iter++) {
    // Find global maximum across tracked column maxima
    let maxVal = 0;
    let bestCi = -1;
    for (let ci = 0; ci < nCols; ci++) {
      const v = colMaxVal[ci];
      if (v > maxVal) {
        maxVal = v;
        bestCi = ci;
      }
    }

    if (bestCi === -1 || maxVal <= 0) {
      depleted = true;
      break;
    }

    const channel = Math.floor(bestCi / nAngles);
    const theta = bestCi - channel * nAngles;
    const offsetIdx = colMaxRow[bestCi];
    const offset = offsetIdx - radius;
    const off2 = offset * offset;
    const halfChord = Math.sqrt(Math.max(0, r2 - off2));

    // Zero out this exact line across all channels so it cannot be picked twice
    const cellOff = offsetIdx * nAngles + theta;
    for (let c = 0; c < channels; c++) {
      sinogram[c * planeSize + cellOff] = 0;
      const ci = c * nAngles + theta;
      if (colMaxRow[ci] === offsetIdx) {
        recomputeColMax(c, theta);
      }
    }

    // Subtract analytical line sinogram from the selected channel in-place
    const chBase = channel * planeSize;
    const chColBase = channel * nAngles;

    for (let t = 0; t < nAngles; t++) {
      const ci = chColBase + t;

      if (t === theta) {
        // Missing parallel projection bin (matches sinogram.py line 174)
        const idx = chBase + offsetIdx * nAngles + t;
        const nv = sinogram[idx] - 255;
        sinogram[idx] = nv > 0 ? nv : 0;
        if (colMaxRow[ci] === offsetIdx) {
          recomputeColMax(channel, t);
        }
        continue;
      }

      if (colMaxVal[ci] <= 0) continue;

      const d = Math.abs(t - theta);
      const cosD = cosTable[d];
      const absSinD = absSinTable[d];
      const invSin2 = invSin2Table[d];
      const coeff = coeffTable[d];

      const center = offset * cosD;
      const half = halfChord * absSinD;
      const twoOffCos = 2 * offset * cosD;

      let sMin = Math.floor(center - half) + radius - 1;
      let sMax = Math.ceil(center + half) + radius + 1;
      if (sMin < 0) sMin = 0;
      if (sMax >= diameter) sMax = diameter - 1;

      // Exact boundary trimming to match Python's intersect <= r^2 with zero rounding mismatch
      while (sMin <= sMax) {
        const s = sMin - radius;
        if ((s * s + off2 - s * twoOffCos) * invSin2 <= r2) break;
        sMin++;
      }
      while (sMax >= sMin) {
        const s = sMax - radius;
        if ((s * s + off2 - s * twoOffCos) * invSin2 <= r2) break;
        sMax--;
      }

      if (sMin > sMax) continue;

      const maxRow = colMaxRow[ci];
      const maxTouched = maxRow >= sMin && maxRow <= sMax;

      for (let sIdx = sMin; sIdx <= sMax; sIdx++) {
        const idx = chBase + sIdx * nAngles + t;
        const nv = sinogram[idx] - coeff * invProjLen[sIdx];
        sinogram[idx] = nv > 0 ? nv : 0;
      }

      if (maxTouched) {
        recomputeColMax(channel, t);
      }
    }

    // Convert (offset, theta) into two nail endpoints on the unit circle
    const ratio = Math.max(-1, Math.min(1, offset / radius));
    const acosRatio = Math.acos(ratio);
    const angle = angles[theta];
    const nail1 = angle - acosRatio;
    const nail2 = angle + acosRatio;

    const b4 = batchCount * 4;
    batchCoords[b4] = Math.cos(nail1);
    batchCoords[b4 + 1] = Math.sin(nail1);
    batchCoords[b4 + 2] = Math.cos(nail2);
    batchCoords[b4 + 3] = Math.sin(nail2);
    batchColors[batchCount] = channel;
    batchCount++;
    generated++;

    if (batchCount === BATCH_SIZE) {
      onBatch(batchCoords, batchColors, generated, nLines);
      batchCoords = new Float32Array(BATCH_SIZE * 4);
      batchColors = new Uint8Array(BATCH_SIZE);
      batchCount = 0;
    }
  }

  if (batchCount > 0) {
    onBatch(
      batchCoords.slice(0, batchCount * 4),
      batchColors.slice(0, batchCount),
      generated,
      nLines
    );
  }

  return { generated, depleted };
}

self.onmessage = function (e) {
  const msg = e.data;
  if (msg.type !== 'generate') return;

  const { jobId, rgba, width, height, config } = msg;
  const startTime = performance.now();

  try {
    // 1. Color mode conversion
    self.postMessage({
      type: 'status',
      jobId,
      stage: 'preprocess',
      message: 'Preprocessing image…',
      progress: 0.02,
    });

    const converted = convertColorMode(
      rgba,
      width,
      height,
      config.colorMode,
      config.invert
    );

    // 2. Integer block-average downscale (matches preprocessing.resize_image)
    let work = converted.work;
    let original = converted.original;
    let curW = converted.width;
    let curH = converted.height;
    const minDim = Math.min(curW, curH);

    if (minDim > config.imageSize) {
      const factor = Math.max(1, Math.floor(minDim / config.imageSize));
      if (factor > 1) {
        const resW = resizePlanar(work, converted.workChannels, curW, curH, factor);
        const resO = resizePlanar(original, converted.originalChannels, curW, curH, factor);
        work = resW.data;
        original = resO.data;
        curW = resW.width;
        curH = resW.height;
      }
    }

    // 3. Circular crop & mask
    const geo = cropAndMaskCircular(
      original,
      converted.originalChannels,
      work,
      converted.workChannels,
      curW,
      curH
    );

    const anglesData = prepareAngles(config.nProjections);
    const { invProjLen } = computeProjectionLengths(geo.radius, geo.diameter);

    // 4. Discrete Radon transform (sinogram)
    self.postMessage({
      type: 'status',
      jobId,
      stage: 'sinogram',
      message: 'Computing Radon transform (sinogram)…',
      progress: 0.05,
    });

    const sinogram = generateSinogramImage(
      geo.work,
      converted.workChannels,
      geo.xCoord,
      geo.yCoord,
      geo.activeIndices,
      anglesData,
      geo.radius,
      geo.diameter,
      invProjLen,
      (p) => {
        self.postMessage({
          type: 'status',
          jobId,
          stage: 'sinogram',
          message: `Computing sinogram… ${Math.round(p * 100)}%`,
          progress: 0.05 + p * 0.2,
        });
      }
    );

    // Display sinogram: matches main.py (CMYK recomputes sinogram from RGB original)
    let displaySinogram = sinogram;
    let displayChannels = converted.workChannels;
    if (converted.effectiveColor === 'CMYK') {
      displaySinogram = generateSinogramImage(
        geo.original,
        converted.originalChannels,
        geo.xCoord,
        geo.yCoord,
        geo.activeIndices,
        anglesData,
        geo.radius,
        geo.diameter,
        invProjLen,
        null
      );
      displayChannels = converted.originalChannels;
    }

    const originalRgba = planarToRgba(
      geo.original,
      converted.originalChannels,
      geo.diameter,
      geo.diameter,
      geo.mask
    );
    const sinogramRgba = planarToRgba(
      displaySinogram,
      displayChannels,
      config.nProjections,
      geo.diameter,
      null
    );
    const palette = COLOR_CHANNELS[converted.workChannels];

    self.postMessage(
      {
        type: 'preprocessed',
        jobId,
        originalRgba,
        originalSize: geo.diameter,
        sinogramRgba,
        sinogramWidth: config.nProjections,
        sinogramHeight: geo.diameter,
        palette,
        effectiveColor: converted.effectiveColor,
      },
      [originalRgba.buffer, sinogramRgba.buffer]
    );

    // 5. Greedy line pursuit
    self.postMessage({
      type: 'status',
      jobId,
      stage: 'pursuit',
      message: `Extracting ${config.nLines.toLocaleString()} lines…`,
      progress: 0.25,
    });

    const result = runGreedyPursuit(
      sinogram,
      converted.workChannels,
      geo.diameter,
      geo.radius,
      anglesData,
      invProjLen,
      config.nLines,
      config.contrast,
      (coords, colorIndices, generated, total) => {
        self.postMessage(
          {
            type: 'batch',
            jobId,
            coords,
            colorIndices,
            generated,
            total,
          },
          [coords.buffer, colorIndices.buffer]
        );
      }
    );

    const elapsedMs = Math.round(performance.now() - startTime);
    self.postMessage({
      type: 'done',
      jobId,
      generated: result.generated,
      depleted: result.depleted,
      elapsedMs,
      palette,
    });
  } catch (err) {
    self.postMessage({
      type: 'error',
      jobId,
      message: err && err.message ? err.message : String(err),
    });
  }
};
