/* =====================================================================
   DeepGuard AI — Hybrid Local + GitHub Pages Neural Detector
   1. Tries ./models/cf_v11_fp32.onnx (instant on local PC / LAN).
   2. If not present (e.g., GitHub Pages where files >25 MB aren't uploaded),
      fetches from Hugging Face CDN once and persists in browser Cache API.
   ===================================================================== */

(function (global) {
  'use strict';

  const DeepGuard = global.DeepGuard = global.DeepGuard || {};

  const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.js';
  const ORT_WASM_DIR = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';
  const LOCAL_CF_URL = './models/cf_v11_fp32.onnx';
  const HF_CF_URL = 'https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model.onnx';
  const CACHE_NAME = 'deepguard-cf-fp32-v1';

  const CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073];
  const CLIP_STD = [0.26862954, 0.26130258, 0.27577711];

  const MODELS = {
    cf_smogy: {
      name: 'CommunityForensics v1.1 (FP32)',
      shortName: 'CF-v1.1 FP32',
      sizeLabel: '87.4 MB',
    },
  };

  let ortLib = null;
  let cfSession = null;
  let cfLoading = null;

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

  async function fetchWithProgress(url, label, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const total = Number(res.headers.get('content-length')) || 87442080;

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
        const pct = Math.min(0.92, 0.1 + (loaded / total) * 0.82);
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

  async function getModelBytes(onProgress) {
    // 1. Check browser Cache API first
    if ('caches' in global) {
      try {
        const cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(HF_CF_URL);
        if (hit) {
          if (onProgress) onProgress({ phase: 'init', pct: 0.75, text: 'Loading cached neural model…' });
          return await hit.arrayBuffer();
        }
      } catch (_) { /* continue */ }
    }

    // 2. Try local ./models/cf_v11_fp32.onnx (present on local PC/LAN server)
    try {
      const head = await fetch(LOCAL_CF_URL, { method: 'HEAD' });
      if (head.ok) {
        return await fetchWithProgress(LOCAL_CF_URL, 'Loading local FP32 model', onProgress);
      }
    } catch (_) { /* fall back to Hugging Face CDN */ }

    // 3. Online fallback (GitHub Pages / Netlify): download once from HF CDN and cache
    const buf = await fetchWithProgress(HF_CF_URL, 'Downloading neural model (1st visit)', onProgress);
    if ('caches' in global) {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(HF_CF_URL, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } }));
      } catch (_) { /* quota full, still works in memory */ }
    }
    return buf;
  }

  async function loadModel(_mode, onProgress) {
    if (cfSession) return true;
    if (cfLoading) return cfLoading;

    cfLoading = (async () => {
      try {
        if (onProgress) onProgress({ phase: 'init', pct: 0.08, text: 'Initializing neural engine…' });
        const ort = await ensureOrt();
        const buf = await getModelBytes(onProgress);

        if (onProgress) onProgress({ phase: 'init', pct: 0.94, text: 'Starting neural session…' });
        cfSession = await ort.InferenceSession.create(buf, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        if (onProgress) onProgress({ phase: 'ready', pct: 1, text: 'Neural Engine Ready' });
        return true;
      } catch (err) {
        cfLoading = null;
        throw err;
      }
    })();

    return cfLoading;
  }

  function isLoaded() {
    return Boolean(cfSession);
  }

  function preprocessForCF(source) {
    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;
    const scale = 440 / Math.min(sw, sh);
    const rw = Math.max(384, Math.round(sw * scale));
    const rh = Math.max(384, Math.round(sh * scale));

    const resized = document.createElement('canvas');
    resized.width = rw;
    resized.height = rh;
    const rctx = resized.getContext('2d', { willReadFrequently: true });
    rctx.imageSmoothingEnabled = true;
    rctx.imageSmoothingQuality = 'high';
    rctx.drawImage(source, 0, 0, rw, rh);

    const cropSize = 384;
    const sx = Math.max(0, Math.floor((rw - cropSize) / 2));
    const sy = Math.max(0, Math.floor((rh - cropSize) / 2));
    const cropData = rctx.getImageData(sx, sy, cropSize, cropSize).data;

    const area = cropSize * cropSize;
    const float32 = new Float32Array(3 * area);

    for (let i = 0; i < area; i++) {
      const p = i * 4;
      float32[i] = (cropData[p] / 255 - CLIP_MEAN[0]) / CLIP_STD[0];
      float32[area + i] = (cropData[p + 1] / 255 - CLIP_MEAN[1]) / CLIP_STD[1];
      float32[2 * area + i] = (cropData[p + 2] / 255 - CLIP_MEAN[2]) / CLIP_STD[2];
    }
    return float32;
  }

  function sigmoid(x) {
    if (x >= 0) return 1 / (1 + Math.exp(-x));
    const z = Math.exp(x);
    return z / (1 + z);
  }

  async function classifyCanvas(source, _mode, onProgress, forensicsHint) {
    await loadModel(_mode, onProgress);
    const ort = await ensureOrt();

    const inputData = preprocessForCF(source);
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 384, 384]);
    const results = await cfSession.run({ [cfSession.inputNames[0]]: tensor });
    const logit = Number(results[cfSession.outputNames[0]].data[0]);

    const fakeProb = sigmoid(logit);
    const realProb = 1 - fakeProb;

    const realPct = Math.round(realProb * 100);
    const fakePct = 100 - realPct;

    let aiShare = 0.45;
    let hasVisualCue = false;
    if (forensicsHint) {
      const hasFaces = forensicsHint.faces && forensicsHint.faces.count > 0;
      const highEla = forensicsHint.ela && forensicsHint.ela.anomalyRatio >= 2.0;
      hasVisualCue = highEla;
      if (hasFaces || highEla) aiShare = 0.22;
      else aiShare = 0.78;
    }

    const aiPct = Math.round(fakePct * aiShare);
    const deepPct = fakePct - aiPct;
    const probs = { real: realPct, deepfake: deepPct, ai: aiPct };

    const threshold = hasVisualCue ? 0.50 : 0.58;

    let key = 'real', label = 'REAL', confidence = realPct;
    let summary = `CommunityForensics v1.1 classifies this media as authentic Real (${realPct}% Real).`;

    if (fakeProb >= threshold) {
      if (deepPct >= aiPct) {
        key = 'deepfake'; label = 'DEEPFAKE'; confidence = fakePct;
        summary = `CommunityForensics v1.1 flagged manipulation (${fakePct}% fake) consistent with a face-swap or edited deepfake.`;
      } else {
        key = 'ai'; label = 'AI-GENERATED'; confidence = fakePct;
        summary = `CommunityForensics v1.1 flagged synthetic generation (${fakePct}% fake) consistent with an AI-created image.`;
      }
    }

    return {
      key, label, confidence, summary, probs,
      engine: 'CommunityForensics v1.1 (FP32)',
      isNeural: true,
      details: [{
        model: 'CommunityForensics v1.1',
        probs,
        note: `2.7M-sample CVPR 2025 ViT · logit ${logit.toFixed(2)} · Real ${(realProb * 100).toFixed(1)}% / Synthetic ${(fakeProb * 100).toFixed(1)}%`,
      }],
    };
  }

  DeepGuard.ai = { MODELS, loadModel, isLoaded, classifyCanvas };
})(window);
