/* =====================================================================
   DeepGuard AI — Local Pixel Forensics & 3-Class Verdict Engine
   100% Client-Side: Zero uploads. Runs directly inside the browser.
   Outputs a direct verdict: REAL | DEEPFAKE | AI-GENERATED
   with probability breakdown computed from 6 real forensic signals:
     1. Laplacian Variance Sharpness
     2. 8×8 JPEG Block-Pattern Boundary Ratio
     3. Error Level Analysis (ELA) Re-compression & 4×4 Zone Spread
     4. High-Pass Sensor Noise & Smoothness Profile
     5. Face-vs-Background Sharpness / Noise Consistency
     6. Color Saturation & Binary Header / Metadata Tag Scan
   ===================================================================== */

(function (global) {
  'use strict';

  const DeepGuard = global.DeepGuard = global.DeepGuard || {};
  const MAX_ANALYSIS_DIM = 960;

  function createWorkingCanvas(source, sourceWidth, sourceHeight, maxDim) {
    maxDim = maxDim || MAX_ANALYSIS_DIM;
    const natW = sourceWidth || source.naturalWidth || source.videoWidth || source.width;
    const natH = sourceHeight || source.naturalHeight || source.videoHeight || source.height;
    let w = natW;
    let h = natH;
    let scaled = false;

    if (Math.max(w, h) > maxDim) {
      const ratio = maxDim / Math.max(w, h);
      w = Math.max(16, Math.round((w * ratio) / 8) * 8);
      h = Math.max(16, Math.round((h * ratio) / 8) * 8);
      scaled = true;
    }

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source, 0, 0, w, h);

    return { canvas, ctx, width: w, height: h, naturalWidth: natW, naturalHeight: natH, scaled };
  }

  function toGrayscale(imageData) {
    const d = imageData.data;
    const n = imageData.width * imageData.height;
    const gray = new Float32Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      gray[i] = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
    }
    return gray;
  }

  /** 1. Sharpness via Discrete 3×3 Laplacian Variance. */
  function computeSharpness(gray, w, h) {
    if (w < 3 || h < 3) return { variance: 0, meanAbs: 0 };
    let sum = 0, sumSq = 0, sumAbs = 0, count = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w, up = (y - 1) * w, dn = (y + 1) * w;
      for (let x = 1; x < w - 1; x++) {
        const lap = gray[up + x] + gray[dn + x] + gray[row + x - 1] + gray[row + x + 1] - 4 * gray[row + x];
        sum += lap;
        sumSq += lap * lap;
        sumAbs += lap < 0 ? -lap : lap;
        count++;
      }
    }
    const mean = sum / count;
    const variance = Math.max(0, sumSq / count - mean * mean);
    return {
      variance: Number(variance.toFixed(1)),
      meanAbs: Number((sumAbs / count).toFixed(2)),
    };
  }

  /** 2. JPEG 8×8 Block-Pattern Boundary Ratio. */
  function computeBlockPattern(gray, w, h) {
    let bSum = 0, bCount = 0, iSum = 0, iCount = 0;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 1; x < w; x++) {
        const diff = Math.abs(gray[row + x] - gray[row + x - 1]);
        if (x % 8 === 0) { bSum += diff; bCount++; } else { iSum += diff; iCount++; }
      }
    }
    for (let y = 1; y < h; y++) {
      const row = y * w, prev = (y - 1) * w;
      const isB = y % 8 === 0;
      for (let x = 0; x < w; x++) {
        const diff = Math.abs(gray[row + x] - gray[prev + x]);
        if (isB) { bSum += diff; bCount++; } else { iSum += diff; iCount++; }
      }
    }
    const bMean = bCount ? bSum / bCount : 0;
    const iMean = iCount ? iSum / iCount : 0;
    const ratio = iMean > 0.2 ? bMean / iMean : 1.0;
    return {
      ratio: Number(ratio.toFixed(2)),
      boundaryGrad: Number(bMean.toFixed(2)),
      interiorGrad: Number(iMean.toFixed(2)),
    };
  }

  /**
   * 3. High-Pass Sensor Noise & Smoothness Profile.
   * Separates fine high-frequency grain from smooth gradients across a 4×4 grid.
   * AI-generated scenes often have overly smooth regions or absent sensor noise,
   * while spliced deepfakes often exhibit uneven noise across grid tiles.
   */
  function computeNoiseProfile(gray, w, h) {
    if (w < 4 || h < 4) return { meanNoise: 0, noiseCV: 0, smoothPct: 0 };
    const cols = 4, rows = 4;
    const rSum = new Float64Array(cols * rows);
    const rCnt = new Uint32Array(cols * rows);
    let total = 0, flat = 0, count = 0;

    for (let y = 1; y < h - 1; y++) {
      const row = y * w, up = (y - 1) * w, dn = (y + 1) * w;
      const gy = Math.min(rows - 1, Math.floor((y * rows) / h));
      for (let x = 1; x < w - 1; x++) {
        const avg = (
          gray[up + x - 1] + gray[up + x] + gray[up + x + 1] +
          gray[row + x - 1] + gray[row + x + 1] +
          gray[dn + x - 1] + gray[dn + x] + gray[dn + x + 1]
        ) * 0.125;
        const resid = Math.abs(gray[row + x] - avg);
        total += resid;
        if (resid < 0.85) flat++;
        count++;
        const gx = Math.min(cols - 1, Math.floor((x * cols) / w));
        const ri = gy * cols + gx;
        rSum[ri] += resid;
        rCnt[ri]++;
      }
    }

    const meanNoise = count ? total / count : 0;
    const means = [];
    for (let i = 0; i < cols * rows; i++) {
      if (rCnt[i] > 0) means.push(rSum[i] / rCnt[i]);
    }
    const rAvg = means.reduce((a, b) => a + b, 0) / Math.max(1, means.length);
    const rVar = means.reduce((a, b) => a + (b - rAvg) * (b - rAvg), 0) / Math.max(1, means.length);
    const noiseCV = rAvg > 0.1 ? Math.sqrt(rVar) / rAvg : 0;

    return {
      meanNoise: Number(meanNoise.toFixed(2)),
      noiseCV: Number(noiseCV.toFixed(2)),
      smoothPct: Number(((flat / Math.max(1, count)) * 100).toFixed(1)),
    };
  }

  /** Color saturation & RGB correlation (subtle hint for synthetic rendering). */
  function computeColorStats(imageData) {
    const d = imageData.data;
    const step = Math.max(4, Math.floor(d.length / (4 * 12000)) * 4);
    let satSum = 0, count = 0;
    let rSum = 0, gSum = 0, bSum = 0;
    for (let p = 0; p < d.length; p += step) {
      const r = d[p] / 255, g = d[p + 1] / 255, b = d[p + 2] / 255;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      satSum += mx > 0.01 ? (mx - mn) / mx : 0;
      rSum += r; gSum += g; bSum += b;
      count++;
    }
    return {
      meanSaturation: Number((satSum / Math.max(1, count)).toFixed(2)),
      meanR: Number((rSum / Math.max(1, count)).toFixed(2)),
      meanG: Number((gSum / Math.max(1, count)).toFixed(2)),
      meanB: Number((bSum / Math.max(1, count)).toFixed(2)),
    };
  }

  /**
   * 4. Face-vs-Background Sharpness & Noise Consistency.
   * Swapped/pasted faces often differ in grain or edge sharpness vs the rest of the frame.
   */
  function computeFaceConsistency(gray, w, h, boxes) {
    if (!boxes || !boxes.length) {
      return { available: false, sharpnessRatio: 1.0, noiseRatio: 1.0, mismatchScore: 0 };
    }
    const b = boxes[0];
    const x0 = Math.max(1, b.x), y0 = Math.max(1, b.y);
    const x1 = Math.min(w - 2, b.x + b.width), y1 = Math.min(h - 2, b.y + b.height);

    let fLapSum = 0, fLapSq = 0, fNoise = 0, fCnt = 0;
    let oLapSum = 0, oLapSq = 0, oNoise = 0, oCnt = 0;

    // Sample every 2nd pixel for instant speed
    for (let y = 1; y < h - 1; y += 2) {
      const row = y * w, up = (y - 1) * w, dn = (y + 1) * w;
      const inY = y >= y0 && y <= y1;
      for (let x = 1; x < w - 1; x += 2) {
        const lap = gray[up + x] + gray[dn + x] + gray[row + x - 1] + gray[row + x + 1] - 4 * gray[row + x];
        const avg = (gray[up + x] + gray[dn + x] + gray[row + x - 1] + gray[row + x + 1]) * 0.25;
        const resid = Math.abs(gray[row + x] - avg);
        if (inY && x >= x0 && x <= x1) {
          fLapSum += lap; fLapSq += lap * lap; fNoise += resid; fCnt++;
        } else {
          oLapSum += lap; oLapSq += lap * lap; oNoise += resid; oCnt++;
        }
      }
    }

    if (fCnt < 30 || oCnt < 30) {
      return { available: false, sharpnessRatio: 1.0, noiseRatio: 1.0, mismatchScore: 0 };
    }

    const fMean = fLapSum / fCnt;
    const fVar = Math.max(1, fLapSq / fCnt - fMean * fMean);
    const oMean = oLapSum / oCnt;
    const oVar = Math.max(1, oLapSq / oCnt - oMean * oMean);
    const fN = Math.max(0.1, fNoise / fCnt);
    const oN = Math.max(0.1, oNoise / oCnt);

    const sharpnessRatio = fVar / oVar;
    const noiseRatio = fN / oN;
    const mismatchScore = Math.abs(Math.log(Math.max(0.05, sharpnessRatio))) * 0.45 +
                          Math.abs(Math.log(Math.max(0.05, noiseRatio))) * 0.55;

    return {
      available: true,
      sharpnessRatio: Number(sharpnessRatio.toFixed(2)),
      noiseRatio: Number(noiseRatio.toFixed(2)),
      mismatchScore: Number(mismatchScore.toFixed(2)),
    };
  }

  function heatmapColor(t) {
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    let r, g, b;
    if (t < 0.25) {
      const u = t / 0.25;
      r = Math.round(4 + u * 45); g = Math.round(6 + u * 24); b = Math.round(18 + u * 112);
    } else if (t < 0.52) {
      const u = (t - 0.25) / 0.27;
      r = Math.round(49 - u * 35); g = Math.round(30 + u * 102); b = Math.round(130 + u * 22);
    } else if (t < 0.78) {
      const u = (t - 0.52) / 0.26;
      r = Math.round(14 + u * 231); g = Math.round(132 + u * 26); b = Math.round(152 - u * 141);
    } else {
      const u = (t - 0.78) / 0.22;
      r = Math.round(245 + u * 10); g = Math.round(158 + u * 92); b = Math.round(11 + u * 175);
    }
    return [r, g, b];
  }

  function loadImageFromURL(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = (err) => reject(err);
      img.src = url;
    });
  }

  /** 5. Error Level Analysis ("X-ray" View). */
  async function computeELA(sourceCanvas, quality, gain) {
    quality = typeof quality === 'number' ? quality : 0.90;
    gain = typeof gain === 'number' ? gain : 18;
    const w = sourceCanvas.width, h = sourceCanvas.height;
    const srcData = sourceCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h);

    const jpegUrl = sourceCanvas.toDataURL('image/jpeg', quality);
    const reImg = await loadImageFromURL(jpegUrl);
    const tmp = document.createElement('canvas');
    tmp.width = w; tmp.height = h;
    const tctx = tmp.getContext('2d', { willReadFrequently: true });
    tctx.drawImage(reImg, 0, 0, w, h);
    const cmpData = tctx.getImageData(0, 0, w, h);

    const heatCanvas = document.createElement('canvas');
    heatCanvas.width = w; heatCanvas.height = h;
    const hctx = heatCanvas.getContext('2d');
    const heatImg = hctx.createImageData(w, h);

    const rawCanvas = document.createElement('canvas');
    rawCanvas.width = w; rawCanvas.height = h;
    const rctx = rawCanvas.getContext('2d');
    const rawImg = rctx.createImageData(w, h);

    const s = srcData.data, c = cmpData.data, hd = heatImg.data, rd = rawImg.data;
    const cols = 4, rows = 4;
    const rSum = new Float64Array(cols * rows);
    const rCnt = new Uint32Array(cols * rows);
    let totalDiff = 0, maxDiff = 0;

    for (let y = 0; y < h; y++) {
      const gy = Math.min(rows - 1, Math.floor((y * rows) / h));
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        const dr = Math.abs(s[idx] - c[idx]);
        const dg = Math.abs(s[idx + 1] - c[idx + 1]);
        const db = Math.abs(s[idx + 2] - c[idx + 2]);
        const avg = (dr + dg + db) / 3;
        totalDiff += avg;
        if (avg > maxDiff) maxDiff = avg;
        const gx = Math.min(cols - 1, Math.floor((x * cols) / w));
        rSum[gy * cols + gx] += avg;
        rCnt[gy * cols + gx]++;

        rd[idx] = Math.min(255, Math.round(dr * gain));
        rd[idx + 1] = Math.min(255, Math.round(dg * gain));
        rd[idx + 2] = Math.min(255, Math.round(db * gain));
        rd[idx + 3] = 255;

        const rgb = heatmapColor(Math.min(1, (avg * gain) / 255));
        hd[idx] = rgb[0]; hd[idx + 1] = rgb[1]; hd[idx + 2] = rgb[2]; hd[idx + 3] = 255;
      }
    }

    hctx.putImageData(heatImg, 0, 0);
    rctx.putImageData(rawImg, 0, 0);

    const regionMeans = [];
    let peakRegion = { row: 0, col: 0, mean: 0 };
    for (let ry = 0; ry < rows; ry++) {
      for (let rx = 0; rx < cols; rx++) {
        const ri = ry * cols + rx;
        const m = rCnt[ri] ? rSum[ri] / rCnt[ri] : 0;
        regionMeans.push(m);
        if (m > peakRegion.mean) peakRegion = { row: ry, col: rx, mean: m };
      }
    }

    const sorted = regionMeans.slice().sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)] || 0.01;
    const anomalyRatio = median > 0.05 ? peakRegion.mean / median : 1.0;
    const vLabel = peakRegion.row === 0 ? 'Top' : peakRegion.row === 3 ? 'Bottom' : 'Middle';
    const hLabel = peakRegion.col === 0 ? 'Left' : peakRegion.col === 3 ? 'Right' : 'Center';

    return {
      heatCanvas, rawCanvas,
      meanDiff: Number((totalDiff / (w * h)).toFixed(2)),
      maxDiff: Number(maxDiff.toFixed(1)),
      anomalyRatio: Number(anomalyRatio.toFixed(2)),
      peakZone: { row: peakRegion.row, col: peakRegion.col, label: `${vLabel}-${hLabel}`, mean: Number(peakRegion.mean.toFixed(2)) },
      regionMeans, quality, gain,
    };
  }

  /**
   * 6. Real Neural Face Localization (MediaPipe BlazeFace ~230 KB).
   * Accurately detects actual human/synthetic faces (never hands or clothing).
   * Falls back to Chromium FaceDetector API or skin-cluster heuristic only if offline.
   */
  const MP_VISION_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';
  const MP_WASM_DIR = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
  const MP_FACE_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite';

  let mpFaceDetector = null;
  let mpLoading = null;

  async function ensureMediaPipeFaceDetector() {
    if (mpFaceDetector) return mpFaceDetector;
    if (mpLoading) return mpLoading;
    mpLoading = (async () => {
      const vision = await import(MP_VISION_CDN);
      const fileset = await vision.FilesetResolver.forVisionTasks(MP_WASM_DIR);
      mpFaceDetector = await vision.FaceDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MP_FACE_MODEL, delegate: 'CPU' },
        runningMode: 'IMAGE',
        minDetectionConfidence: 0.35,
      });
      return mpFaceDetector;
    })();
    try {
      return await mpLoading;
    } catch (err) {
      mpLoading = null;
      throw err;
    }
  }

  async function detectFaces(canvas) {
    // 1. Primary: MediaPipe BlazeFace neural detector (accurate, ignores hands/armor)
    try {
      const detector = await ensureMediaPipeFaceDetector();
      const res = detector.detect(canvas);
      const detections = (res && res.detections) ? res.detections : [];
      const boxes = detections
        .map((d) => d.boundingBox)
        .filter((b) => b && b.width > 12 && b.height > 12)
        .map((b) => ({
          x: Math.max(0, Math.round(b.originX)),
          y: Math.max(0, Math.round(b.originY)),
          width: Math.min(canvas.width - Math.max(0, Math.round(b.originX)), Math.round(b.width)),
          height: Math.min(canvas.height - Math.max(0, Math.round(b.originY)), Math.round(b.height)),
        }))
        .sort((a, b) => b.width * b.height - a.width * a.height)
        .slice(0, 6);

      return {
        method: 'MediaPipe BlazeFace (Neural)',
        isHeuristic: false,
        count: boxes.length,
        boxes,
      };
    } catch (_) {
      // Fall through to browser native API or offline heuristic
    }

    if (typeof global.FaceDetector === 'function') {
      try {
        const det = new global.FaceDetector({ fastMode: true, maxDetectedFaces: 8 });
        const faces = await det.detect(canvas);
        return {
          method: 'Browser FaceDetector API', isHeuristic: false,
          count: faces.length,
          boxes: faces.map((f) => ({
            x: Math.round(f.boundingBox.x), y: Math.round(f.boundingBox.y),
            width: Math.round(f.boundingBox.width), height: Math.round(f.boundingBox.height),
          })),
        };
      } catch (_) { /* fallback below */ }
    }

    const targetW = 160;
    const scale = targetW / canvas.width;
    const sw = targetW, sh = Math.max(40, Math.round(canvas.height * scale));
    const small = document.createElement('canvas');
    small.width = sw; small.height = sh;
    const sctx = small.getContext('2d', { willReadFrequently: true });
    sctx.drawImage(canvas, 0, 0, sw, sh);
    const data = sctx.getImageData(0, 0, sw, sh).data;

    const mask = new Uint8Array(sw * sh);
    for (let i = 0, p = 0; i < sw * sh; i++, p += 4) {
      const r = data[p], g = data[p + 1], b = data[p + 2];
      const yV = 0.299 * r + 0.587 * g + 0.114 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      if (yV > 45 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 178) mask[i] = 1;
    }

    const visited = new Uint8Array(sw * sh);
    const boxes = [];
    const minArea = Math.max(80, Math.floor(sw * sh * 0.012));

    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const start = y * sw + x;
        if (!mask[start] || visited[start]) continue;
        let minX = x, maxX = x, minY = y, maxY = y, area = 0;
        const q = [start];
        visited[start] = 1;
        while (q.length) {
          const cur = q.pop();
          const cx = cur % sw, cy = (cur - cx) / sw;
          area++;
          if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
          const nbs = [cx > 0 ? cur - 1 : -1, cx + 1 < sw ? cur + 1 : -1, cy > 0 ? cur - sw : -1, cy + 1 < sh ? cur + sw : -1];
          for (let k = 0; k < 4; k++) {
            const nb = nbs[k];
            if (nb >= 0 && mask[nb] && !visited[nb]) { visited[nb] = 1; q.push(nb); }
          }
        }
        const bw = maxX - minX + 1, bh = maxY - minY + 1;
        const aspect = bw / Math.max(1, bh), fill = area / Math.max(1, bw * bh);
        if (area >= minArea && aspect >= 0.48 && aspect <= 1.65 && fill >= 0.36 && bh < sh * 0.85) {
          const inv = 1 / scale;
          boxes.push({ x: Math.round(minX * inv), y: Math.round(minY * inv), width: Math.round(bw * inv), height: Math.round(bh * inv) });
        }
      }
    }
    boxes.sort((a, b) => b.width * b.height - a.width * a.height);
    return { method: 'Skin-cluster region heuristic', isHeuristic: true, count: Math.min(boxes.length, 6), boxes: boxes.slice(0, 6) };
  }

  function extractHeaderStrings(buffer) {
    const bytes = new Uint8Array(buffer.slice(0, Math.min(buffer.byteLength, 65536)));
    let text = '';
    for (let i = 0; i < bytes.length; i++) {
      const ch = bytes[i];
      text += ch >= 32 && ch <= 126 ? String.fromCharCode(ch) : ' ';
    }
    return text.replace(/\s+/g, ' ');
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
  }

  const AI_KEYWORDS = [
    'midjourney', 'dall-e', 'dalle', 'stable diffusion', 'comfyui', 'automatic1111',
    'firefly', 'sdxl', 'imagen', 'flux', 'sora', 'runway', 'pika', 'kling',
    'leonardo', 'novelai', 'ai-generated', 'generated by ai', 'c2pa', 'jumb',
  ];
  const EDIT_KEYWORDS = [
    'faceapp', 'faceswap', 'deepfacelab', 'remini', 'photoshop', 'gimp',
    'after effects', 'premiere', 'capcut', 'lightroom', 'canva', 'snapseed',
  ];
  const CAMERA_KEYWORDS = ['canon', 'nikon', 'sony', 'fujifilm', 'olympus', 'leica', 'apple', 'iphone', 'samsung', 'pixel', 'xiaomi', 'oneplus'];

  /** Binary Header & Metadata Forensics Scan. */
  async function inspectMetadata(file, naturalWidth, naturalHeight) {
    const isFile = file && typeof file.arrayBuffer === 'function';
    const bytes = isFile ? file.size : 0;
    const pixels = Math.max(1, naturalWidth * naturalHeight);
    const bpp = isFile ? (bytes * 8) / pixels : 0;
    const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
    const g = gcd(naturalWidth, naturalHeight);
    const aspect = `${Math.round(naturalWidth / g)}:${Math.round(naturalHeight / g)}`;

    let hasExif = false;
    let foundAI = [];
    let foundEdit = [];
    let foundCamera = [];
    let softwareLabel = 'None detected';

    const nameHint = (file && file.name ? file.name : '').toLowerCase();
    const extraHint = (file && file.headerHint ? file.headerHint : '').toLowerCase();

    if (isFile) {
      try {
        const buf = await file.arrayBuffer();
        const header = (extractHeaderStrings(buf) + ' ' + nameHint).toLowerCase();
        hasExif = header.includes('exif');
        foundAI = AI_KEYWORDS.filter((k) => header.includes(k));
        foundEdit = EDIT_KEYWORDS.filter((k) => header.includes(k));
        foundCamera = CAMERA_KEYWORDS.filter((k) => header.includes(k));
      } catch (_) { /* ignore */ }
    } else if (extraHint || nameHint) {
      const text = (extraHint + ' ' + nameHint).toLowerCase();
      foundAI = AI_KEYWORDS.filter((k) => text.includes(k));
      foundEdit = EDIT_KEYWORDS.filter((k) => text.includes(k));
      foundCamera = CAMERA_KEYWORDS.filter((k) => text.includes(k));
      hasExif = Boolean(file && file.simulatedExif);
    }

    const combined = [...foundAI, ...foundEdit, ...foundCamera];
    if (combined.length) softwareLabel = combined.slice(0, 4).join(', ');

    return {
      name: file && file.name ? file.name : 'Media',
      type: file && file.type ? file.type : 'image/canvas-sample',
      sizeBytes: bytes,
      sizeFormatted: bytes ? formatBytes(bytes) : 'In-memory sample',
      dimensions: `${naturalWidth} × ${naturalHeight} px`,
      naturalWidth,
      naturalHeight,
      aspect,
      megapixels: `${(pixels / 1e6).toFixed(2)} MP`,
      bitsPerPixel: isFile ? bpp.toFixed(2) : '—',
      hasExif,
      foundAI,
      foundEdit,
      foundCamera,
      softwareLabel,
    };
  }

  /**
   * ---------------------------------------------------------------------
   * 3-Class Direct Verdict Classifier: REAL | DEEPFAKE | AI-GENERATED
   * Deterministic weighted log-odds scoring across all 6 real signals.
   * ---------------------------------------------------------------------
   */
  function classifyMedia(metrics, meta) {
    let sReal = 2.1;
    let sDeepfake = 0.2;
    let sAI = 0.15;

    const reasons = [];

    const sharp = metrics.sharpness.variance;
    const block = metrics.blocks.ratio;
    const elaRatio = metrics.ela.anomalyRatio;
    const noise = metrics.noise.meanNoise;
    const noiseCV = metrics.noise.noiseCV;
    const smoothPct = metrics.noise.smoothPct;
    const sat = metrics.color.meanSaturation;
    const fc = metrics.faceConsistency;

    // --- Metadata / Header Tag Signals ---
    if (meta && meta.foundAI && meta.foundAI.length) {
      sAI += 5.4;
      reasons.push({ tag: 'ai', text: `Header/metadata matches AI tool signature: ${meta.foundAI.join(', ')}.` });
    }
    if (meta && meta.foundEdit && meta.foundEdit.length) {
      sDeepfake += 2.6;
      reasons.push({ tag: 'deepfake', text: `Editing / face-swap tool tag detected: ${meta.foundEdit.join(', ')}.` });
    }
    if (meta && meta.hasExif && meta.foundCamera && meta.foundCamera.length) {
      sReal += 2.6;
      reasons.push({ tag: 'real', text: `Camera EXIF metadata present (${meta.foundCamera.join(', ')}).` });
    } else if (meta && meta.hasExif) {
      sReal += 1.4;
      reasons.push({ tag: 'real', text: `EXIF camera metadata block detected.` });
    }

    // Typical AI-generator output dimensions without EXIF (e.g. 512×512, 1024×1024)
    if (meta && !meta.hasExif) {
      const nw = meta.naturalWidth || metrics.width;
      const nh = meta.naturalHeight || metrics.height;
      const aiDims = (nw === nh && (nw === 512 || nw === 768 || nw === 1024 || nw === 1536 || nw === 2048)) ||
                     (Math.max(nw, nh) === 1024 && (Math.min(nw, nh) === 576 || Math.min(nw, nh) === 768 || Math.min(nw, nh) === 896));
      if (aiDims) {
        sAI += 1.5;
        reasons.push({ tag: 'ai', text: `Exact generator-style resolution (${nw}×${nh}) with no camera EXIF.` });
      }
    }

    // --- Error Level Analysis (ELA) — Strongest Deepfake / Splice Indicator ---
    if (elaRatio >= 2.8) {
      sDeepfake += 3.5;
      reasons.push({ tag: 'deepfake', text: `High ELA compression mismatch (${elaRatio}× in ${metrics.ela.peakZone.label}) — strong edit/splice pattern.` });
    } else if (elaRatio >= 2.15) {
      sDeepfake += 2.5;
      reasons.push({ tag: 'deepfake', text: `Uneven X-ray ELA energy (${elaRatio}× peak in ${metrics.ela.peakZone.label}) indicates possible altered region.` });
    } else if (elaRatio < 1.8) {
      sReal += 1.25;
      reasons.push({ tag: 'real', text: `Uniform ELA compression error across zones (${elaRatio}×).` });
    }

    // --- Face-vs-Background Consistency ---
    if (fc && fc.available) {
      if (fc.mismatchScore >= 0.65) {
        sDeepfake += 2.2;
        reasons.push({ tag: 'deepfake', text: `Face region sharpness/noise differs from background (ratio ${fc.sharpnessRatio}× / ${fc.noiseRatio}×).` });
      } else if (fc.mismatchScore <= 0.35) {
        sReal += 0.9;
        reasons.push({ tag: 'real', text: `Face texture aligns consistently with surrounding background.` });
      }
    }

    // --- High-Pass Noise & AI Smoothness Profile ---
    if (noise < 1.15 && smoothPct >= 62 && sharp < 320) {
      sAI += 2.55;
      reasons.push({ tag: 'ai', text: `Over-smooth micro-texture (${smoothPct}% flat pixels, low grain ${noise}) typical of synthetic rendering.` });
    } else if (noise < 1.45 && smoothPct >= 50) {
      sAI += 1.3;
      reasons.push({ tag: 'ai', text: `Low camera-sensor noise (${noise}) with smooth tonal transitions (${smoothPct}% flat).` });
    } else if (noise >= 1.5 && noise <= 13 && noiseCV < 0.78) {
      sReal += 1.35;
      reasons.push({ tag: 'real', text: `Consistent natural sensor grain (${noise}, CV ${noiseCV}).` });
    }

    if (noiseCV >= 0.85) {
      sDeepfake += 1.25;
      reasons.push({ tag: 'deepfake', text: `Irregular noise variance across image tiles (CV ${noiseCV}).` });
    }

    // --- Color Saturation (synthetic imagery tends to be over-saturated & smooth) ---
    if (sat >= 0.44 && smoothPct >= 48) {
      sAI += 1.15;
      reasons.push({ tag: 'ai', text: `Elevated color saturation (${Math.round(sat * 100)}%) paired with smooth surfaces.` });
    }

    // --- JPEG 8×8 Block Pattern & Sharpness ---
    if (block >= 1.6) {
      sDeepfake += 1.55;
      reasons.push({ tag: 'deepfake', text: `Heavy 8×8 JPEG block artifacts (${block}×) suggest re-encoding or compression tampering.` });
    } else if (block < 1.22) {
      sReal += 0.85;
      reasons.push({ tag: 'real', text: `Clean compression grid (${block}×) with minimal block artifacts.` });
    }

    if (sharp < 35) {
      sDeepfake += 1.1;
      reasons.push({ tag: 'deepfake', text: `Very low edge sharpness (${sharp}) — heavy blur can mask face-swap seams.` });
    } else if (sharp >= 260 && elaRatio < 2.15 && block < 1.3) {
      sReal += 1.1;
      reasons.push({ tag: 'real', text: `Crisp, natural edge detail (${sharp}).` });
    }

    // Softmax normalization to clean probabilities summing to 100%
    const maxS = Math.max(sReal, sDeepfake, sAI);
    const eR = Math.exp((sReal - maxS) * 0.92);
    const eD = Math.exp((sDeepfake - maxS) * 0.92);
    const eA = Math.exp((sAI - maxS) * 0.92);
    const sum = eR + eD + eA;

    let pReal = Math.round((eR / sum) * 100);
    let pDeep = Math.round((eD / sum) * 100);
    let pAI = 100 - pReal - pDeep;
    if (pAI < 0) {
      pAI = 0;
      pReal = 100 - pDeep;
    }

    // Determine winning direct verdict
    let label = 'REAL';
    let key = 'real';
    let confidence = pReal;
    let summary = 'Pixel noise, compression consistency, and edge sharpness match an authentic, unmodified capture.';

    if (pDeep >= pReal && pDeep >= pAI) {
      label = 'DEEPFAKE';
      key = 'deepfake';
      confidence = pDeep;
      summary = 'Detected compression mismatches, block artifacts, or region inconsistencies commonly left by face swaps or splicing.';
    } else if (pAI >= pReal && pAI >= pDeep) {
      label = 'AI-GENERATED';
      key = 'ai';
      confidence = pAI;
      summary = 'Detected synthetic smoothness, generator-like metadata/dimensions, or tonal uniformity typical of AI-created media.';
    }

    // Sort supporting reasons with winning class first
    reasons.sort((a, b) => (a.tag === key ? -1 : b.tag === key ? 1 : 0));

    return {
      key,           // 'real' | 'deepfake' | 'ai'
      label,         // 'REAL' | 'DEEPFAKE' | 'AI-GENERATED'
      confidence,    // integer 0..100
      summary,
      probs: { real: pReal, deepfake: pDeep, ai: pAI },
      reasons: reasons.slice(0, 5),
    };
  }

  /** Complete image analysis pipeline. */
  async function analyzeCanvas(canvas, options, meta) {
    options = options || {};
    const quality = typeof options.elaQuality === 'number' ? options.elaQuality : 0.90;
    const gain = typeof options.elaGain === 'number' ? options.elaGain : 18;

    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const gray = toGrayscale(imageData);

    const sharpness = computeSharpness(gray, canvas.width, canvas.height);
    const blocks = computeBlockPattern(gray, canvas.width, canvas.height);
    const noise = computeNoiseProfile(gray, canvas.width, canvas.height);
    const color = computeColorStats(imageData);
    const ela = await computeELA(canvas, quality, gain);
    const faces = options.skipFaces ? { method: 'Skipped', isHeuristic: true, count: 0, boxes: [] } : await detectFaces(canvas);
    const faceConsistency = computeFaceConsistency(gray, canvas.width, canvas.height, faces.boxes);

    const metrics = {
      width: canvas.width,
      height: canvas.height,
      sharpness,
      blocks,
      noise,
      color,
      ela,
      faces,
      faceConsistency,
    };
    metrics.verdict = classifyMedia(metrics, meta);
    return metrics;
  }

  /** Real degradation transform simulator (blur / jpeg50 / jpeg10 / resize). */
  async function transformCanvas(sourceCanvas, type) {
    const w = sourceCanvas.width, h = sourceCanvas.height;
    const out = document.createElement('canvas');
    out.width = w; out.height = h;
    const ctx = out.getContext('2d');

    if (type === 'blur') {
      ctx.filter = 'blur(4.5px)';
      ctx.drawImage(sourceCanvas, 0, 0);
      ctx.filter = 'none';
      return { canvas: out, label: 'Gaussian Blur (4.5 px)' };
    }
    if (type === 'jpeg50' || type === 'jpeg10') {
      const q = type === 'jpeg50' ? 0.50 : 0.10;
      const img = await loadImageFromURL(sourceCanvas.toDataURL('image/jpeg', q));
      ctx.drawImage(img, 0, 0, w, h);
      return { canvas: out, label: type === 'jpeg50' ? 'JPEG Quality 50' : 'JPEG Quality 10' };
    }
    if (type === 'resize') {
      const half = document.createElement('canvas');
      half.width = Math.max(16, Math.round(w * 0.5));
      half.height = Math.max(16, Math.round(h * 0.5));
      half.getContext('2d').drawImage(sourceCanvas, 0, 0, half.width, half.height);
      ctx.drawImage(half, 0, 0, w, h);
      return { canvas: out, label: 'Resized 50% → 100%' };
    }
    ctx.drawImage(sourceCanvas, 0, 0);
    return { canvas: out, label: 'Original' };
  }

  /** Video Frame-by-Frame Analyzer with aggregated 3-class overall verdict. */
  async function analyzeVideo(file, maxFrames, elaQuality, elaGain, onProgress) {
    maxFrames = Math.min(12, Math.max(2, maxFrames || 12));
    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.muted = true; video.playsInline = true; video.preload = 'auto'; video.src = url;

    try {
      await new Promise((resolve, reject) => {
        video.onloadedmetadata = resolve;
        video.onerror = () => reject(new Error('Could not decode video. Try MP4 (H.264) or WebM.'));
      });

      const duration = isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
      const count = duration < 1 ? Math.min(4, maxFrames) : maxFrames;
      const meta = await inspectMetadata(file, video.videoWidth, video.videoHeight);
      const frames = [];

      for (let i = 0; i < count; i++) {
        const targetTime = Math.min(Math.max(0, duration * ((i + 0.5) / count)), Math.max(0, duration - 0.05));
        if (onProgress) onProgress(i / count, `Analyzing frame ${i + 1} of ${count} (${targetTime.toFixed(2)}s)…`);

        await new Promise((resolve) => {
          const onSeeked = () => { cleanup(); resolve(); };
          const timer = setTimeout(() => { cleanup(); resolve(); }, 4000);
          function cleanup() { clearTimeout(timer); video.removeEventListener('seeked', onSeeked); }
          video.addEventListener('seeked', onSeeked);
          video.currentTime = targetTime;
        });

        const work = createWorkingCanvas(video, video.videoWidth, video.videoHeight, 800);
        const metrics = await analyzeCanvas(work.canvas, { elaQuality, elaGain }, meta);

        const thumb = document.createElement('canvas');
        thumb.width = 224; thumb.height = Math.round((224 * work.height) / work.width);
        thumb.getContext('2d').drawImage(work.canvas, 0, 0, thumb.width, thumb.height);

        frames.push({
          index: i + 1,
          timestamp: Number(targetTime.toFixed(2)),
          canvas: work.canvas,
          thumbUrl: thumb.toDataURL('image/jpeg', 0.72),
          metrics,
        });
      }

      // Aggregate overall video verdict from frame probabilities
      let avgR = 0, avgD = 0, avgA = 0;
      const counts = { real: 0, deepfake: 0, ai: 0 };
      frames.forEach((f) => {
        avgR += f.metrics.verdict.probs.real;
        avgD += f.metrics.verdict.probs.deepfake;
        avgA += f.metrics.verdict.probs.ai;
        counts[f.metrics.verdict.key]++;
      });
      const n = frames.length || 1;
      let pR = Math.round(avgR / n);
      let pD = Math.round(avgD / n);
      let pA = 100 - pR - pD;
      if (pA < 0) { pA = 0; pR = 100 - pD; }

      let key = 'real', label = 'REAL', confidence = pR;
      let summary = `Across ${n} sampled frames, ${counts.real} frame(s) scored Real with consistent compression and texture.`;
      if (pD >= pR && pD >= pA) {
        key = 'deepfake'; label = 'DEEPFAKE'; confidence = pD;
        summary = `Across ${n} sampled frames, ${counts.deepfake} frame(s) showed manipulation or compression-mismatch signals.`;
      } else if (pA >= pR && pA >= pD) {
        key = 'ai'; label = 'AI-GENERATED'; confidence = pA;
        summary = `Across ${n} sampled frames, ${counts.ai} frame(s) showed synthetic smoothness or AI-generation signatures.`;
      }

      if (onProgress) onProgress(1, `Completed ${n} frames.`);
      return {
        duration: Number(duration.toFixed(2)),
        width: video.videoWidth,
        height: video.videoHeight,
        meta,
        frames,
        counts,
        overallVerdict: { key, label, confidence, summary, probs: { real: pR, deepfake: pD, ai: pA } },
      };
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  DeepGuard.forensics = {
    createWorkingCanvas, toGrayscale, computeSharpness, computeBlockPattern,
    computeNoiseProfile, computeColorStats, computeFaceConsistency, computeELA,
    detectFaces, inspectMetadata, classifyMedia, analyzeCanvas, transformCanvas,
    analyzeVideo, loadImageFromURL, formatBytes,
  };
})(window);
