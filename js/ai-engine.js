/* =====================================================================
   DeepGuard AI — 100% Local Multi-Scale TTA + Forensic Fusion Engine
   Runs locally in browser WASM (zero uploads, zero API keys):

   1. CommunityForensics v1.1 FP32 (87.4 MB, CVPR 2025, 2.7M samples)
      - Multi-Scale Inference:
        * Center crop (384x384)
        * Horizontal-Flip TTA (Test-Time Augmentation) for +accuracy
        * Tight Face Crop (1.25x) + Face-Boundary Crop (1.65x) on up to
          2 BlazeFace detections (catches swapped faces & seam artifacts)
        * Upper-Portrait Crop on vertical 9:16 mobile images/videos
   2. AI-Image-Detect-Distilled FP32 (58.4 MB, Midjourney/SD/DALL-E)
   3. Local Pixel Forensic Fusion:
      - Blends neural probabilities with real ELA splice ratio,
        Face-vs-Background sharpness/noise mismatch, and AI smoothness.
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
      name: 'Local Dual-FP32 + Multi-Scale TTA + Forensics',
      shortName: 'Local AI Ready',
      sizeLabel: '145 MB cached',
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
        if (onProgress) onProgress({ phase: 'init', pct: 0.04, text: 'Initializing Local AI runtime…' });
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

        if (onProgress) onProgress({ phase: 'ready', pct: 1, text: 'Local AI Ready' });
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

  function buildCropTensor(source, mode, box, cropSize, mean, std, flipH, boxScale) {
    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;

    const out = document.createElement('canvas');
    out.width = cropSize;
    out.height = cropSize;
    const ctx = out.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    if (flipH) {
      ctx.translate(cropSize, 0);
      ctx.scale(-1, 1);
    }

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
   * Compute a bounded forensic suspicion boost [0 .. +0.18] from real pixel cues
   * (Face-vs-Background mismatch, ELA splice anomaly, and AI over-smoothness)
   * to help catch compressed deepfake/AI videos that soften ViT logits.
   */
  function computeForensicSignal(forensicsHint) {
    if (!forensicsHint) return { boost: 0, deepfakeBias: 0, notes: [] };
    let boost = 0;
    let deepfakeBias = 0;
    const notes = [];

    const elaR = forensicsHint.ela ? forensicsHint.ela.anomalyRatio : 1;
    if (elaR >= 2.2) {
      boost += 0.10;
      deepfakeBias += 0.25;
      notes.push(`ELA zone anomaly (${elaR}×)`);
    }

    const fc = forensicsHint.faceConsistency;
    if (fc && fc.available && fc.mismatchScore >= 0.55) {
      boost += 0.10;
      deepfakeBias += 0.30;
      notes.push(`Face-vs-background texture mismatch (${fc.mismatchScore})`);
    }

    const noise = forensicsHint.noise;
    const color = forensicsHint.color;
    if (noise && noise.meanNoise < 1.35 && noise.smoothPct >= 56) {
      boost += 0.08;
      deepfakeBias -= 0.15;
      notes.push(`Low sensor grain (${noise.meanNoise}, ${noise.smoothPct}% flat)`);
    }
    if (color && color.meanSaturation >= 0.42 && noise && noise.smoothPct >= 48) {
      boost += 0.05;
      deepfakeBias -= 0.10;
    }

    return { boost: Math.min(0.18, boost), deepfakeBias, notes };
  }

  async function classifyCanvas(source, _mode, onProgress, forensicsHint) {
    await loadModel(_mode, onProgress);
    const ort = await ensureOrt();

    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;

    // 1. CommunityForensics FP32 with Horizontal-Flip TTA on center crop
    const cfOrig = await runCF(ort, buildCropTensor(source, 'center', null, 384, CLIP_MEAN, CLIP_STD, false));
    const cfFlip = await runCF(ort, buildCropTensor(source, 'center', null, 384, CLIP_MEAN, CLIP_STD, true));
    let cfLogit = (cfOrig.logit + cfFlip.logit) * 0.5;
    let cfFake = sigmoid(cfLogit);
    let cropUsed = 'center+TTA';

    // 2. Multi-Scale BlazeFace Face Crops (1.25x tight face + 1.65x jawline/blend boundary)
    const faceBoxes = (forensicsHint && forensicsHint.faces && forensicsHint.faces.boxes) ? forensicsHint.faces.boxes : [];
    if (faceBoxes.length > 0 && forensicsHint.width && forensicsHint.height) {
      const sx = sw / forensicsHint.width;
      const sy = sh / forensicsHint.height;
      const maxFaces = Math.min(2, faceBoxes.length);
      for (let i = 0; i < maxFaces; i++) {
        const b = faceBoxes[i];
        const scaledBox = { x: b.x * sx, y: b.y * sy, width: b.width * sx, height: b.height * sy };
        for (const mult of [1.25, 1.65]) {
          const faceRes = await runCF(ort, buildCropTensor(source, 'box', scaledBox, 384, CLIP_MEAN, CLIP_STD, false, mult));
          if (faceRes.fakeProb > cfFake) {
            cfFake = faceRes.fakeProb;
            cfLogit = faceRes.logit;
            cropUsed = `face-${i + 1} (${mult}×)`;
          }
        }
      }
    } else if (sh > sw * 1.15) {
      const upperRes = await runCF(ort, buildCropTensor(source, 'upper', null, 384, CLIP_MEAN, CLIP_STD, false));
      if (upperRes.fakeProb > cfFake) {
        cfFake = upperRes.fakeProb;
        cfLogit = upperRes.logit;
        cropUsed = 'upper-portrait';
      }
    }

    // 3. AI-Detect Distilled FP32 (Center + Flip TTA + Upper if portrait)
    const aidOrig = await runAID(ort, buildCropTensor(source, 'center', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], false));
    const aidFlip = await runAID(ort, buildCropTensor(source, 'center', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], true));
    let aidFake = (aidOrig.fakeProb + aidFlip.fakeProb) * 0.5;
    if (sh > sw * 1.15) {
      const aidUpper = await runAID(ort, buildCropTensor(source, 'upper', null, 224, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], false));
      if (aidUpper.fakeProb > aidFake) aidFake = aidUpper.fakeProb;
    }

    // 4. Fuse Dual-FP32 Neural Scores + Local Pixel Forensic Signals
    const sig = computeForensicSignal(forensicsHint);
    let neuralFake = 0.55 * cfFake + 0.45 * aidFake;
    if (cfFake >= 0.65 || aidFake >= 0.65) {
      neuralFake = Math.max(neuralFake, Math.max(cfFake, aidFake) * 0.92);
    }
    const fakeProb = Math.min(0.99, neuralFake + sig.boost * (neuralFake >= 0.25 ? 1 : 0.4));

    const realProb = Math.max(0, 1 - fakeProb);
    const realPct = Math.round(realProb * 100);
    const fakePct = 100 - realPct;

    let aiShare = 0.5;
    const hasFaces = faceBoxes.length > 0;
    const highEla = forensicsHint && forensicsHint.ela && forensicsHint.ela.anomalyRatio >= 2.0;
    if (aidFake > cfFake + 0.15 && !highEla) aiShare = 0.78;
    else if (hasFaces || highEla) aiShare = 0.28;
    else aiShare = 0.74;
    aiShare = Math.max(0.1, Math.min(0.9, aiShare - sig.deepfakeBias));

    const aiPct = Math.round(fakePct * aiShare);
    const deepPct = fakePct - aiPct;
    const probs = { real: realPct, deepfake: deepPct, ai: aiPct };

    const isVideoFrame = Boolean(forensicsHint && forensicsHint.isVideoFrame);
    const threshold = isVideoFrame ? 0.44 : 0.50;

    let key = 'real', label = 'REAL', confidence = realPct;
    let summary = `Local Multi-Scale Dual-FP32 classifies this media as authentic Real (${realPct}% Real).`;

    if (fakeProb >= threshold) {
      if (deepPct >= aiPct) {
        key = 'deepfake'; label = 'DEEPFAKE'; confidence = fakePct;
        summary = `Detected manipulation (${fakePct}% fake on ${cropUsed}) consistent with a face-swap or edited deepfake.`;
      } else {
        key = 'ai'; label = 'AI-GENERATED'; confidence = fakePct;
        summary = `Detected synthetic generation (${fakePct}% synthetic) consistent with AI-generated media.`;
      }
    }

    const details = [
      {
        model: `CommunityForensics v1.1 (${cropUsed})`,
        probs: { real: Math.round((1 - cfFake) * 100), deepfake: Math.round(cfFake * 100), ai: 0 },
        note: `Multi-scale TTA · logit ${cfLogit.toFixed(2)} · Real ${((1 - cfFake) * 100).toFixed(1)}% / Fake ${(cfFake * 100).toFixed(1)}%`,
      },
      {
        model: 'AI-Detect Distilled FP32 (TTA)',
        probs: { real: Math.round((1 - aidFake) * 100), deepfake: 0, ai: Math.round(aidFake * 100) },
        note: `Diffusion/GAN specialist · Real ${((1 - aidFake) * 100).toFixed(1)}% / Synthetic ${(aidFake * 100).toFixed(1)}%`,
      },
    ];
    if (sig.notes.length) {
      details.push({
        model: 'Pixel Forensic Fusion',
        probs,
        note: `${sig.notes.join(' · ')} (+${Math.round(sig.boost * 100)}% sensitivity)`,
      });
    }

    return {
      key, label, confidence, summary, probs,
      engine: 'Local Dual-FP32 + Multi-Scale TTA + Forensics',
      isNeural: true,
      details,
    };
  }

  DeepGuard.ai = { MODELS, loadModel, isLoaded, classifyCanvas };
})(window);
