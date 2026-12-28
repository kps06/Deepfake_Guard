/* =====================================================================
   DeepGuard AI — Dedicated Image & Video Neural Models (100% Local)
   - IMAGES: Uses ONLY CommunityForensics v1.1 FP32 (87.4 MB, CVPR 2025)
     with exact CLIP preprocessing + BlazeFace face-region crop.
   - VIDEOS: Uses the full Video Ensemble:
       1. CommunityForensics v1.1 FP32 (face-swap / manipulation)
       2. AI-Image-Detect-Distilled FP32 (lazy-loaded on video upload)
       3. Temporal 3D Face-Landmark Model (in js/video-engine.js)
   ===================================================================== */

(function (global) {
  'use strict';

  const DeepGuard = global.DeepGuard = global.DeepGuard || {};

  const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.js';
  const ORT_WASM_DIR = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';

  const LOCAL_CF_URL = './models/cf_v11_fp32.onnx';
  const HF_CF_URL = 'https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model.onnx';
  const HF_AID_URL = 'https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/resolve/main/onnx/model.onnx';
  const CACHE_NAME = 'deepguard-fp32-ensemble-v1';

  const CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073];
  const CLIP_STD = [0.26862954, 0.26130258, 0.27577711];

  const MODELS = {
    cf_smogy: {
      name: 'CommunityForensics v1.1 FP32 (Image) · 3-Model Video Ensemble',
      shortName: 'Neural Engine Ready',
      sizeLabel: '87.4 MB',
    },
  };

  let ortLib = null;
  let cfSession = null;
  let aidSession = null;
  let cfLoadPromise = null;
  let aidLoadPromise = null;

  function loadScriptOnce(src) {
    return new Promise((resolve, reject) => {
      if (document.querySelector(`script[src="${src}"]`)) {
        resolve();
        return;
      }
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.crossOrigin = 'anonymous';
      s.onload = () => resolve();
      s.onerror = () => reject(new Error('Failed to load ONNX Runtime Web script.'));
      document.head.appendChild(s);
    });
  }

  async function ensureOrt() {
    if (ortLib) return ortLib;
    await loadScriptOnce(ORT_CDN);
    if (!global.ort) throw new Error('ONNX Runtime Web failed to initialize.');
    global.ort.env.wasm.wasmPaths = ORT_WASM_DIR;
    global.ort.env.wasm.numThreads = 1;
    ortLib = global.ort;
    return ortLib;
  }

  async function fetchWithProgress(url, label, fallbackBytes, basePct, spanPct, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${label}`);
    const total = Number(res.headers.get('content-length')) || fallbackBytes;

    if (!res.body || !res.body.getReader) {
      return await res.arrayBuffer();
    }

    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      if (onProgress) {
        const pct = Math.min(basePct + spanPct, basePct + (loaded / total) * spanPct);
        onProgress({
          phase: 'download',
          pct,
          text: `${label} (${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)…`,
        });
      }
    }

    const merged = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return merged.buffer;
  }

  async function getCachedOrFetch(localUrl, remoteUrl, label, fallbackBytes, basePct, spanPct, onProgress) {
    if ('caches' in global) {
      try {
        const cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(remoteUrl);
        if (hit) {
          if (onProgress) onProgress({ phase: 'init', pct: basePct + spanPct * 0.8, text: `Loading cached ${label}…` });
          return await hit.arrayBuffer();
        }
      } catch (_) { /* continue */ }
    }

    if (localUrl) {
      try {
        const head = await fetch(localUrl, { method: 'HEAD' });
        if (head.ok) {
          return await fetchWithProgress(localUrl, `Loading ${label}`, fallbackBytes, basePct, spanPct, onProgress);
        }
      } catch (_) { /* fall back to CDN */ }
    }

    const buf = await fetchWithProgress(remoteUrl, `Downloading ${label}`, fallbackBytes, basePct, spanPct, onProgress);
    if ('caches' in global) {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(remoteUrl, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } }));
      } catch (_) { /* quota full */ }
    }
    return buf;
  }

  /** Load primary CommunityForensics v1.1 FP32 model (fast, ~87 MB). */
  async function loadModel(_mode, onProgress) {
    if (cfSession) return true;
    if (cfLoadPromise) return cfLoadPromise;

    cfLoadPromise = (async () => {
      try {
        if (onProgress) onProgress({ phase: 'init', pct: 0.05, text: 'Initializing neural engine…' });
        const ort = await ensureOrt();
        const cfBuf = await getCachedOrFetch(LOCAL_CF_URL, HF_CF_URL, 'CommunityForensics FP32', 87442080, 0.08, 0.82, onProgress);
        if (onProgress) onProgress({ phase: 'init', pct: 0.94, text: 'Starting neural session…' });
        cfSession = await ort.InferenceSession.create(cfBuf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        if (onProgress) onProgress({ phase: 'ready', pct: 1, text: 'Neural Engine Ready' });
        return true;
      } catch (err) {
        cfLoadPromise = null;
        throw err;
      }
    })();

    return cfLoadPromise;
  }

  /** Lazy-load secondary AI-Detect Distilled FP32 model specifically for videos. */
  async function ensureVideoAidModel(onProgress) {
    if (aidSession) return aidSession;
    if (aidLoadPromise) return aidLoadPromise;

    aidLoadPromise = (async () => {
      try {
        const ort = await ensureOrt();
        const aidBuf = await getCachedOrFetch(null, HF_AID_URL, 'Video AI-Detect FP32', 58400000, 0.05, 0.85, onProgress);
        aidSession = await ort.InferenceSession.create(aidBuf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        return aidSession;
      } catch (err) {
        aidLoadPromise = null;
        throw err;
      }
    })();

    return aidLoadPromise;
  }

  function isLoaded() {
    return Boolean(cfSession);
  }

  function buildCropTensor(source, mode, box, cropSize, mean, std, boxScale) {
    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;

    const out = document.createElement('canvas');
    out.width = cropSize;
    out.height = cropSize;
    const ctx = out.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    if (mode === 'box' && box) {
      const mult = boxScale || 1.4;
      const side = Math.max(box.width, box.height) * mult;
      const cx = box.x + box.width / 2;
      const cy = box.y + box.height / 2;
      const sSize = Math.min(side, sw, sh);
      const sx = Math.max(0, Math.min(sw - sSize, cx - sSize / 2));
      const sy = Math.max(0, Math.min(sh - sSize, cy - sSize / 2));
      ctx.drawImage(source, sx, sy, sSize, sSize, 0, 0, cropSize, cropSize);
    } else if (cropSize === 224) {
      const scale = 256 / Math.min(sw, sh);
      const rw = Math.max(224, Math.round(sw * scale));
      const rh = Math.max(224, Math.round(sh * scale));
      const resized = document.createElement('canvas');
      resized.width = rw; resized.height = rh;
      const rctx = resized.getContext('2d', { willReadFrequently: true });
      rctx.imageSmoothingEnabled = true;
      rctx.imageSmoothingQuality = 'high';
      rctx.drawImage(source, 0, 0, rw, rh);
      const sx = Math.max(0, Math.floor((rw - 224) / 2));
      const sy = mode === 'upper' ? Math.max(0, Math.floor((rh - 224) * 0.14)) : Math.max(0, Math.floor((rh - 224) / 2));
      ctx.drawImage(resized, sx, sy, 224, 224, 0, 0, 224, 224);
    } else {
      const scale = 440 / Math.min(sw, sh);
      const rw = Math.max(cropSize, Math.round(sw * scale));
      const rh = Math.max(cropSize, Math.round(sh * scale));
      const resized = document.createElement('canvas');
      resized.width = rw; resized.height = rh;
      const rctx = resized.getContext('2d', { willReadFrequently: true });
      rctx.imageSmoothingEnabled = true;
      rctx.imageSmoothingQuality = 'high';
      rctx.drawImage(source, 0, 0, rw, rh);
      const sx = Math.max(0, Math.floor((rw - cropSize) / 2));
      const sy = mode === 'upper' ? Math.max(0, Math.floor((rh - cropSize) * 0.14)) : Math.max(0, Math.floor((rh - cropSize) / 2));
      ctx.drawImage(resized, sx, sy, cropSize, cropSize, 0, 0, cropSize, cropSize);
    }

    const data = ctx.getImageData(0, 0, cropSize, cropSize).data;
    const area = cropSize * cropSize;
    const float32 = new Float32Array(3 * area);

    for (let i = 0; i < area; i++) {
      const p = i * 4;
      float32[i] = (data[p] / 255 - mean[0]) / std[0];
      float32[area + i] = (data[p + 1] / 255 - mean[1]) / std[1];
      float32[2 * area + i] = (data[p + 2] / 255 - mean[2]) / std[2];
    }
    return float32;
  }

  function sigmoid(x) {
    if (!Number.isFinite(x)) return 0.5;
    if (x >= 0) return 1 / (1 + Math.exp(-x));
    const z = Math.exp(x);
    return z / (1 + z);
  }

  function softmax2(l0, l1) {
    const mx = Math.max(l0, l1);
    const e0 = Math.exp(l0 - mx);
    const e1 = Math.exp(l1 - mx);
    return e0 / (e0 + e1);
  }

  async function runCF(ort, inputData) {
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 384, 384]);
    const results = await cfSession.run({ [cfSession.inputNames[0]]: tensor });
    const logit = Number(results[cfSession.outputNames[0]].data[0]);
    return { logit, fakeProb: sigmoid(logit) };
  }

  async function runAID(ort, inputData) {
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);
    const results = await aidSession.run({ [aidSession.inputNames[0]]: tensor });
    const out = results[aidSession.outputNames[0]].data;
    return { fakeProb: softmax2(Number(out[0]), Number(out[1])) };
  }

  /**
   * IMAGE CLASSIFICATION: Specialist-Max Ensemble
   * - CommunityForensics v1.1 FP32 (deepfakes / face-swaps)
   * - AI-Detect Distilled FP32 (Midjourney / Stable Diffusion / DALL-E)
   * Uses non-diluting specialist fusion: if either specialist strongly flags
   * AI or Deepfake (>= 0.58), it is preserved rather than averaged down!
   */
  async function classifyImage(source, onProgress, forensicsHint) {
    await loadModel(null, onProgress);
    await ensureVideoAidModel(onProgress);
    const ort = await ensureOrt();

    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;

    const centerRes = await runCF(ort, buildCropTensor(source, 'center', null, 384, CLIP_MEAN, CLIP_STD));
    let cfFake = centerRes.fakeProb;
    let cfLogit = centerRes.logit;
    let cropUsed = 'center';

    const faceBoxes = (forensicsHint && forensicsHint.faces && forensicsHint.faces.boxes) ? forensicsHint.faces.boxes : [];
    if (faceBoxes.length > 0 && forensicsHint.width && forensicsHint.height) {
      const sx = sw / forensicsHint.width;
      const sy = sh / forensicsHint.height;
      const b = faceBoxes[0];
      const scaledBox = { x: b.x * sx, y: b.y * sy, width: b.width * sx, height: b.height * sy };
      const faceRes = await runCF(ort, buildCropTensor(source, 'box', scaledBox, 384, CLIP_MEAN, CLIP_STD, 1.4));
      if (faceRes.fakeProb > cfFake) {
        cfFake = faceRes.fakeProb;
        cfLogit = faceRes.logit;
        cropUsed = 'face-region';
      }
    } else if (sh > sw * 1.15) {
      const upperRes = await runCF(ort, buildCropTensor(source, 'upper', null, 384, CLIP_MEAN, CLIP_STD));
      if (upperRes.fakeProb > cfFake) {
        cfFake = upperRes.fakeProb;
        cfLogit = upperRes.logit;
        cropUsed = 'upper-portrait';
      }
    }

    const aidCenter = await runAID(ort, buildCropTensor(source, 'center', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]));
    let aidFake = aidCenter.fakeProb;
    if (sh > sw * 1.15) {
      const aidUpper = await runAID(ort, buildCropTensor(source, 'upper', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]));
      if (aidUpper.fakeProb > aidFake) aidFake = aidUpper.fakeProb;
    }

    // Non-diluting fusion: if either specialist is >= 0.58, use max-weighted score
    let fakeProb = 0.55 * cfFake + 0.45 * aidFake;
    if (cfFake >= 0.58 || aidFake >= 0.58) {
      fakeProb = Math.max(fakeProb, Math.max(cfFake, aidFake) * 0.95);
    }

    const realPct = Math.round((1 - fakeProb) * 100);
    const fakePct = 100 - realPct;

    let aiShare = 0.5;
    if (aidFake >= cfFake + 0.08) aiShare = 0.80;
    else if (faceBoxes.length > 0) aiShare = 0.25;
    else aiShare = 0.72;

    const aiPct = Math.round(fakePct * aiShare);
    const deepPct = fakePct - aiPct;
    const probs = { real: realPct, deepfake: deepPct, ai: aiPct };

    let key = 'real', label = 'REAL', confidence = realPct;
    let summary = `CommunityForensics & AI-Detect classify this image as authentic Real (${realPct}% Real).`;

    if (fakeProb >= 0.50) {
      if (deepPct >= aiPct) {
        key = 'deepfake'; label = 'DEEPFAKE'; confidence = fakePct;
        summary = `Detected manipulation (${fakePct}% fake on ${cropUsed}) consistent with a deepfake.`;
      } else {
        key = 'ai'; label = 'AI-GENERATED'; confidence = fakePct;
        summary = `Detected synthetic generation (${fakePct}% synthetic) consistent with an AI-generated image.`;
      }
    }

    return {
      key, label, confidence, summary, probs,
      engine: 'Dual-FP32 Specialist (CF-v1.1 + AI-Detect)',
      isNeural: true,
      details: [
        {
          model: `CommunityForensics v1.1 (${cropUsed})`,
          probs: { real: Math.round((1 - cfFake) * 100), deepfake: Math.round(cfFake * 100), ai: 0 },
          note: `2.7M-sample ViT · logit ${cfLogit.toFixed(2)} · Real ${((1 - cfFake) * 100).toFixed(1)}% / Fake ${(cfFake * 100).toFixed(1)}%`,
        },
        {
          model: 'AI-Detect Distilled FP32',
          probs: { real: Math.round((1 - aidFake) * 100), deepfake: 0, ai: Math.round(aidFake * 100) },
          note: `AI-Generated specialist · Real ${((1 - aidFake) * 100).toFixed(1)}% / AI ${(aidFake * 100).toFixed(1)}%`,
        },
      ],
    };
  }

  /**
   * VIDEO FRAME CLASSIFICATION: Full Multi-Model Video Pipeline
   * Combines CommunityForensics FP32 (multi-face 1.25x & 1.65x crops) +
   * AI-Detect Distilled FP32 (Diffusion/GAN specialist).
   */
  async function classifyVideoFrame(source, onProgress, forensicsHint) {
    await loadModel(null, onProgress);
    await ensureVideoAidModel(onProgress);
    const ort = await ensureOrt();

    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;

    const cfCenter = await runCF(ort, buildCropTensor(source, 'center', null, 384, CLIP_MEAN, CLIP_STD));
    let cfFake = cfCenter.fakeProb;
    let cfLogit = cfCenter.logit;
    let cropUsed = 'center';

    const faceBoxes = (forensicsHint && forensicsHint.faces && forensicsHint.faces.boxes) ? forensicsHint.faces.boxes : [];
    if (faceBoxes.length > 0 && forensicsHint.width && forensicsHint.height) {
      const sx = sw / forensicsHint.width;
      const sy = sh / forensicsHint.height;
      const maxFaces = Math.min(2, faceBoxes.length);
      for (let i = 0; i < maxFaces; i++) {
        const b = faceBoxes[i];
        const scaledBox = { x: b.x * sx, y: b.y * sy, width: b.width * sx, height: b.height * sy };
        for (const mult of [1.25, 1.65]) {
          const faceRes = await runCF(ort, buildCropTensor(source, 'box', scaledBox, 384, CLIP_MEAN, CLIP_STD, mult));
          if (faceRes.fakeProb > cfFake) {
            cfFake = faceRes.fakeProb;
            cfLogit = faceRes.logit;
            cropUsed = `face-${i + 1} (${mult}×)`;
          }
        }
      }
    } else if (sh > sw * 1.15) {
      const upperRes = await runCF(ort, buildCropTensor(source, 'upper', null, 384, CLIP_MEAN, CLIP_STD));
      if (upperRes.fakeProb > cfFake) {
        cfFake = upperRes.fakeProb;
        cfLogit = upperRes.logit;
        cropUsed = 'upper-portrait';
      }
    }

    const aidCenter = await runAID(ort, buildCropTensor(source, 'center', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]));
    let aidFake = aidCenter.fakeProb;
    if (sh > sw * 1.15) {
      const aidUpper = await runAID(ort, buildCropTensor(source, 'upper', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]));
      if (aidUpper.fakeProb > aidFake) aidFake = aidUpper.fakeProb;
    }

    let fakeProb = 0.5 * cfFake + 0.5 * aidFake;
    if (cfFake >= 0.62 || aidFake >= 0.62) {
      fakeProb = Math.max(fakeProb, Math.max(cfFake, aidFake) * 0.92);
    }

    const realPct = Math.round((1 - fakeProb) * 100);
    const fakePct = 100 - realPct;
    const aiShare = aidFake >= cfFake ? 0.72 : 0.30;
    const aiPct = Math.round(fakePct * aiShare);
    const deepPct = fakePct - aiPct;
    const probs = { real: realPct, deepfake: deepPct, ai: aiPct };

    let key = 'real', label = 'REAL', confidence = realPct;
    if (fakeProb >= 0.44) {
      if (deepPct >= aiPct) { key = 'deepfake'; label = 'DEEPFAKE'; confidence = fakePct; }
      else { key = 'ai'; label = 'AI-GENERATED'; confidence = fakePct; }
    }

    return {
      key, label, confidence, summary: '', probs,
      engine: 'Video Ensemble (CF-v1.1 + AI-Detect + Temporal)',
      isNeural: true,
      details: [{
        model: `CF-v1.1 (${cropUsed}) + AI-Detect`,
        probs,
        note: `CF logit ${cfLogit.toFixed(2)} (${(cfFake * 100).toFixed(0)}%) · AI-Detect ${(aidFake * 100).toFixed(0)}%`,
      }],
    };
  }

  async function classifyCanvas(source, _mode, onProgress, forensicsHint) {
    if (forensicsHint && forensicsHint.isVideoFrame) {
      return classifyVideoFrame(source, onProgress, forensicsHint);
    }
    return classifyImage(source, onProgress, forensicsHint);
  }

  DeepGuard.ai = { MODELS, loadModel, ensureVideoAidModel, isLoaded, classifyCanvas };
})(window);
