/* =====================================================================
   DeepGuard AI — Dual-Model FP32 Ensemble (Mobile & Desktop Safe)
   Runs two unquantized FP32 Vision Transformer models via ONNX Runtime
   Web (zero ConvInteger errors, zero server uploads, Cache API persisted):

   1. CommunityForensics v1.1 FP32 (87.4 MB)
      - CVPR 2025 (2.7M samples, 4,803 generators), 384x384 CLIP-norm
      - Multi-crop: center + BlazeFace face-region crops (up to 2 faces)
   2. AI-Image-Detect-Distilled FP32 (58.4 MB)
      - Trained on Midjourney / Stable Diffusion / DALL-E vs Real (224x224)
      - Catches compressed social-media AI videos & reels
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
      name: 'Dual-FP32 Ensemble (CommunityForensics + AI-Detect)',
      shortName: 'Dual-FP32 Ready',
      sizeLabel: '145 MB once',
    },
  };

  let ortLib = null;
  let cfSession = null;
  let aidSession = null;
  let loadPromise = null;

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

  async function loadModel(_mode, onProgress) {
    if (cfSession && aidSession) return true;
    if (loadPromise) return loadPromise;

    loadPromise = (async () => {
      try {
        if (onProgress) onProgress({ phase: 'init', pct: 0.04, text: 'Initializing Dual-FP32 runtime…' });
        const ort = await ensureOrt();

        if (!cfSession) {
          const cfBuf = await getCachedOrFetch(LOCAL_CF_URL, HF_CF_URL, '[1/2] CommunityForensics FP32', 87442080, 0.05, 0.45, onProgress);
          if (onProgress) onProgress({ phase: 'init', pct: 0.52, text: 'Starting CommunityForensics session…' });
          cfSession = await ort.InferenceSession.create(cfBuf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        }

        if (!aidSession) {
          const aidBuf = await getCachedOrFetch(null, HF_AID_URL, '[2/2] AI-Detect Distilled FP32', 58400000, 0.54, 0.40, onProgress);
          if (onProgress) onProgress({ phase: 'init', pct: 0.96, text: 'Starting AI-Detect session…' });
          aidSession = await ort.InferenceSession.create(aidBuf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        }

        if (onProgress) onProgress({ phase: 'ready', pct: 1, text: 'Dual-FP32 Engine Ready' });
        return true;
      } catch (err) {
        loadPromise = null;
        throw err;
      }
    })();

    return loadPromise;
  }

  function isLoaded() {
    return Boolean(cfSession && aidSession);
  }

  function buildCropTensor(source, mode, box, cropSize, mean, std) {
    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;

    const out = document.createElement('canvas');
    out.width = cropSize;
    out.height = cropSize;
    const ctx = out.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    if (mode === 'box' && box) {
      const padX = box.width * 0.4;
      const padY = box.height * 0.4;
      const side = Math.max(box.width + padX * 2, box.height + padY * 2);
      const cx = box.x + box.width / 2;
      const cy = box.y + box.height / 2;
      const sx = Math.max(0, Math.min(sw - side, cx - side / 2));
      const sy = Math.max(0, Math.min(sh - side, cy - side / 2));
      const sSize = Math.min(side, sw, sh);
      ctx.drawImage(source, sx, sy, sSize, sSize, 0, 0, cropSize, cropSize);
    } else if (cropSize === 224) {
      // Standard 224x224 center-crop after shortest-edge 256 resize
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
    return e0 / (e0 + e1); // prob of index 0 ('fake' for ai-image-detect-distilled)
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
    // id2label: {'0': 'fake', '1': 'real'}
    const fakeProb = softmax2(Number(out[0]), Number(out[1]));
    return { fakeProb };
  }

  async function classifyCanvas(source, _mode, onProgress, forensicsHint) {
    await loadModel(_mode, onProgress);
    const ort = await ensureOrt();

    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;

    // 1. Run CommunityForensics FP32 (Center + up to 2 BlazeFace crops or Upper Portrait)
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
        const faceRes = await runCF(ort, buildCropTensor(source, 'box', scaledBox, 384, CLIP_MEAN, CLIP_STD));
        if (faceRes.fakeProb > cfFake) {
          cfFake = faceRes.fakeProb;
          cfLogit = faceRes.logit;
          cropUsed = `face-${i + 1}`;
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

    // 2. Run AI-Image-Detect-Distilled FP32 (Center + Upper if portrait)
    const aidCenter = await runAID(ort, buildCropTensor(source, 'center', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]));
    let aidFake = aidCenter.fakeProb;
    if (sh > sw * 1.15) {
      const aidUpper = await runAID(ort, buildCropTensor(source, 'upper', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]));
      if (aidUpper.fakeProb > aidFake) aidFake = aidUpper.fakeProb;
    }

    // Ensemble fusion: if either specialist model strongly flags synthetic/manipulated (>= 0.68),
    // preserve that signal; otherwise blend 55% CommunityForensics + 45% AI-Detect.
    let fakeProb = 0.55 * cfFake + 0.45 * aidFake;
    if (cfFake >= 0.68 || aidFake >= 0.68) {
      fakeProb = Math.max(fakeProb, Math.max(cfFake, aidFake) * 0.92);
    }

    const realProb = 1 - fakeProb;
    const realPct = Math.round(realProb * 100);
    const fakePct = 100 - realPct;

    // Separate Deepfake vs AI-Generated using model agreement + face presence
    let aiShare = 0.5;
    const hasFaces = faceBoxes.length > 0;
    const highEla = forensicsHint && forensicsHint.ela && forensicsHint.ela.anomalyRatio >= 2.0;
    if (aidFake > cfFake + 0.15 && !highEla) aiShare = 0.78;
    else if (hasFaces || highEla) aiShare = 0.28;
    else aiShare = 0.74;

    const aiPct = Math.round(fakePct * aiShare);
    const deepPct = fakePct - aiPct;
    const probs = { real: realPct, deepfake: deepPct, ai: aiPct };

    const isVideoFrame = Boolean(forensicsHint && forensicsHint.isVideoFrame);
    const threshold = isVideoFrame ? 0.45 : 0.50;

    let key = 'real', label = 'REAL', confidence = realPct;
    let summary = `Dual-FP32 ensemble classifies this media as authentic Real (${realPct}% Real).`;

    if (fakeProb >= threshold) {
      if (deepPct >= aiPct) {
        key = 'deepfake'; label = 'DEEPFAKE'; confidence = fakePct;
        summary = `Dual-FP32 ensemble flagged manipulation (${fakePct}% fake on ${cropUsed}) consistent with a deepfake.`;
      } else {
        key = 'ai'; label = 'AI-GENERATED'; confidence = fakePct;
        summary = `Dual-FP32 ensemble flagged synthetic generation (${fakePct}% synthetic) consistent with AI-generated media.`;
      }
    }

    return {
      key, label, confidence, summary, probs,
      engine: 'Dual-FP32 Ensemble (CommunityForensics + AI-Detect)',
      isNeural: true,
      details: [
        {
          model: `CommunityForensics v1.1 (${cropUsed})`,
          probs: { real: Math.round((1 - cfFake) * 100), deepfake: Math.round(cfFake * 100), ai: 0 },
          note: `2.7M-sample CVPR 2025 ViT · logit ${cfLogit.toFixed(2)} · Real ${((1 - cfFake) * 100).toFixed(1)}% / Fake ${(cfFake * 100).toFixed(1)}%`,
        },
        {
          model: 'AI-Detect Distilled FP32',
          probs: { real: Math.round((1 - aidFake) * 100), deepfake: 0, ai: Math.round(aidFake * 100) },
          note: `Diffusion/GAN specialist · Real ${((1 - aidFake) * 100).toFixed(1)}% / Synthetic ${(aidFake * 100).toFixed(1)}%`,
        },
      ],
    };
  }

  DeepGuard.ai = {
    MODELS,
    loadModel,
    isLoaded,
    classifyCanvas,
    getCloudConfig,
    setCloudConfig,
    isCloudConfigured,
    classifyCloud,
  };

  /* =====================================================================
     Cloud AI Mode (Sightengine genai + deepfake via Proxy or Direct Keys)
     ===================================================================== */
  const CLOUD_STORAGE_KEY = 'deepguard_cloud_cfg_v1';

  function getCloudConfig() {
    try {
      const raw = localStorage.getItem(CLOUD_STORAGE_KEY);
      if (raw) return JSON.parse(raw);
    } catch (_) { /* ignore */ }
    return { proxyUrl: '', apiUser: '', apiSecret: '' };
  }

  function setCloudConfig(cfg) {
    const clean = {
      proxyUrl: (cfg.proxyUrl || '').trim().replace(/\/+$/, ''),
      apiUser: (cfg.apiUser || '').trim(),
      apiSecret: (cfg.apiSecret || '').trim(),
    };
    localStorage.setItem(CLOUD_STORAGE_KEY, JSON.stringify(clean));
    return clean;
  }

  function isCloudConfigured() {
    const c = getCloudConfig();
    return Boolean(c.proxyUrl || (c.apiUser && c.apiSecret));
  }

  function mapSightengineScores(aiScore, dfScore, sourceLabel, extraNote) {
    const ai = Math.max(0, Math.min(1, Number(aiScore) || 0));
    const df = Math.max(0, Math.min(1, Number(dfScore) || 0));
    const fakeProb = Math.max(ai, df);
    const realProb = Math.max(0, 1 - fakeProb);

    const realPct = Math.round(realProb * 100);
    const fakePct = 100 - realPct;

    let aiPct = 0, deepPct = 0;
    if (ai + df > 0) {
      aiPct = Math.round(fakePct * (ai / (ai + df)));
      deepPct = fakePct - aiPct;
    }
    const probs = { real: realPct, deepfake: deepPct, ai: aiPct };

    let key = 'real', label = 'REAL', confidence = realPct;
    let summary = `Cloud AI (Sightengine) classifies this media as authentic Real (${realPct}% Real).`;

    if (fakeProb >= 0.50) {
      if (df >= ai) {
        key = 'deepfake'; label = 'DEEPFAKE'; confidence = Math.round(df * 100);
        summary = `Cloud AI (Sightengine) detected face manipulation / deepfake (${confidence}% deepfake score).`;
      } else {
        key = 'ai'; label = 'AI-GENERATED'; confidence = Math.round(ai * 100);
        summary = `Cloud AI (Sightengine) detected AI-generated synthesis (${confidence}% AI score).`;
      }
    }

    return {
      key,
      label,
      confidence,
      summary,
      probs,
      engine: `Cloud AI (${sourceLabel})`,
      isNeural: true,
      isCloud: true,
      details: [{
        model: 'Sightengine Cloud (genai + deepfake)',
        probs,
        note: extraNote || `AI-Generated: ${(ai * 100).toFixed(1)}% · Deepfake: ${(df * 100).toFixed(1)}% · Real: ${(realProb * 100).toFixed(1)}%`,
      }],
    };
  }

  async function classifyCloud(file, kind) {
    const cfg = getCloudConfig();
    if (!isCloudConfigured()) {
      throw new Error('Cloud AI is not configured.');
    }

    const form = new FormData();
    form.append('media', file);

    let url = '';
    if (cfg.proxyUrl) {
      url = cfg.proxyUrl;
      form.append('kind', kind === 'video' ? 'video' : 'image');
    } else {
      url = kind === 'video'
        ? 'https://api.sightengine.com/1.0/video/check-sync.json'
        : 'https://api.sightengine.com/1.0/check.json';
      form.append('models', 'genai,deepfake');
      form.append('api_user', cfg.apiUser);
      form.append('api_secret', cfg.apiSecret);
    }

    const res = await fetch(url, { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok || data.status === 'failure') {
      const msg = (data && data.error && data.error.message) || data.error || `HTTP ${res.status}`;
      throw new Error(msg);
    }

    if (kind === 'video') {
      const frames = (data.data && data.data.frames) || [];
      if (!frames.length) {
        throw new Error('Cloud video response contained no frames.');
      }
      let maxAi = 0, maxDf = 0;
      const frameScores = frames.map((fr, idx) => {
        const t = fr.type || {};
        const ai = Number(t.ai_generated) || 0;
        const df = Number(t.deepfake) || 0;
        if (ai > maxAi) maxAi = ai;
        if (df > maxDf) maxDf = df;
        return { frame: fr.frame_number || idx + 1, timestamp: fr.timestamp || 0, ai, df };
      });
      // Peak-aware aggregation across video frames
      const ranked = frameScores.slice().sort((a, b) => Math.max(b.ai, b.df) - Math.max(a.ai, a.df));
      const topK = ranked.slice(0, Math.max(1, Math.ceil(ranked.length * 0.4)));
      const avgTopAi = topK.reduce((s, x) => s + x.ai, 0) / topK.length;
      const avgTopDf = topK.reduce((s, x) => s + x.df, 0) / topK.length;

      return mapSightengineScores(
        Math.max(avgTopAi, maxAi * 0.9),
        Math.max(avgTopDf, maxDf * 0.9),
        'Sightengine Video',
        `Analyzed ${frames.length} video frames · Peak AI: ${(maxAi * 100).toFixed(1)}% · Peak Deepfake: ${(maxDf * 100).toFixed(1)}%`
      );
    }

    const t = data.type || {};
    return mapSightengineScores(t.ai_generated, t.deepfake, 'Sightengine Image');
  }
})(window);
