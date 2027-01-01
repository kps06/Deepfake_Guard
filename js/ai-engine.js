/* =====================================================================
   DeepGuard AI — 3-Model Full-FP32 Ensemble (~783 MB, < 1 GB Limit)
   Runs three unquantized FP32 Vision Transformer models via ONNX Runtime
   Web (cached in browser Cache API, graceful fallback on low-RAM phones):

   1. CommunityForensics v1.1 FP32 (87.4 MB)
      - CVPR 2025 (2.7M samples, 4,803 generators), 384x384 CLIP-norm
      - Output: single logit -> sigmoid(fakeProb)
   2. SMOGY AI-Images Detector FP32 (352.0 MB)
      - Fine-tuned on 50K+ AI vs Real images (SDXL/Midjourney/DALL-E)
      - 224x224 ImageNet-norm · id2label: {'0': 'artificial', '1': 'human'}
   3. DeepFake-Detector-v2 FP32 (343.4 MB)
      - ViT-Base patch16 (92.12% precision)
      - 224x224 0.5-norm · id2label: {'0': 'Realism', '1': 'Deepfake'}
   4. Deepfake-Detection-Exp-02-22 FP32 (350.0 MB)
      - ViT-Base patch32 (different patch scale for broader artifacts)
      - 224x224 0.5-norm · id2label: {'0': 'Deepfake', '1': 'Real'}
   Total: ~1.13 GB (with safe fallback on low-RAM mobile devices)
   ===================================================================== */

(function (global) {
  'use strict';

  const DeepGuard = global.DeepGuard = global.DeepGuard || {};

  const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.js';
  const ORT_WASM_DIR = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';

  const LOCAL_CF_URL = './models/cf_v11_fp32.onnx';
  const HF_CF_URL = 'https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model.onnx';
  const HF_SMOGY_URL = 'https://huggingface.co/onnx-community/SMOGY-Ai-images-detector-ONNX/resolve/main/onnx/model.onnx';
  const HF_DFV2_URL = 'https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/resolve/main/onnx/model.onnx';
  const HF_EXP22_URL = 'https://huggingface.co/prithivMLmods/Deepfake-Detection-Exp-02-22-ONNX/resolve/main/onnx/model.onnx';
  const CACHE_NAME = 'deepguard-fp32-1gb-v1';

  const CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073];
  const CLIP_STD = [0.26862954, 0.26130258, 0.27577711];
  const IMAGENET_MEAN = [0.485, 0.456, 0.406];
  const IMAGENET_STD = [0.229, 0.224, 0.225];
  const HALF_NORM = [0.5, 0.5, 0.5];

  const MODELS = {
    cf_smogy: {
      name: 'DeepGuard AI Neural Engine',
      shortName: 'Engine Ready',
      sizeLabel: 'Local',
    },
  };

  let ortLib = null;
  let cfSession = null;
  let smogySession = null;
  let dfv2Session = null;
  let exp22Session = null;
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
          if (onProgress) onProgress({ phase: 'init', pct: basePct + spanPct * 0.85, text: 'Loading cached engine…' });
          return await hit.arrayBuffer();
        }
      } catch (_) { /* continue */ }
    }

    if (localUrl) {
      try {
        const head = await fetch(localUrl, { method: 'HEAD' });
        if (head.ok) {
          return await fetchWithProgress(localUrl, 'Loading detection engine', fallbackBytes, basePct, spanPct, onProgress);
        }
      } catch (_) { /* fall back to CDN */ }
    }

    const buf = await fetchWithProgress(remoteUrl, 'Loading detection engine', fallbackBytes, basePct, spanPct, onProgress);
    if ('caches' in global) {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(remoteUrl, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } }));
      } catch (_) { /* browser cache quota full; still works in memory */ }
    }
    return buf;
  }

  async function loadModel(_mode, onProgress) {
    if (cfSession && (smogySession || dfv2Session)) return true;
    if (loadPromise) return loadPromise;

    loadPromise = (async () => {
      try {
        if (onProgress) onProgress({ phase: 'init', pct: 0.02, text: 'Initializing detector…' });
        const ort = await ensureOrt();

        // 1. Primary: CommunityForensics v1.1 FP32 (87.4 MB)
        if (!cfSession) {
          const cfBuf = await getCachedOrFetch(LOCAL_CF_URL, HF_CF_URL, 'Part 1/4', 87442080, 0.03, 0.10, onProgress);
          if (onProgress) onProgress({ phase: 'init', pct: 0.14, text: 'Preparing detector…' });
          cfSession = await ort.InferenceSession.create(cfBuf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        }

        // 2. SMOGY AI Detector FP32 (352.0 MB) — Swin architecture
        if (!smogySession) {
          try {
            const smBuf = await getCachedOrFetch(null, HF_SMOGY_URL, 'Part 2/4', 352000000, 0.15, 0.27, onProgress);
            if (onProgress) onProgress({ phase: 'init', pct: 0.43, text: 'Preparing detector…' });
            smogySession = await ort.InferenceSession.create(smBuf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
          } catch (smErr) {
            console.warn('Part 2 skipped (device memory/network):', smErr.message);
          }
        }

        // 3. DeepFake-Detector-v2 FP32 (343.4 MB) — ViT-Base patch16
        if (!dfv2Session) {
          try {
            const dfBuf = await getCachedOrFetch(null, HF_DFV2_URL, 'Part 3/4', 343400000, 0.44, 0.26, onProgress);
            if (onProgress) onProgress({ phase: 'init', pct: 0.71, text: 'Preparing detector…' });
            dfv2Session = await ort.InferenceSession.create(dfBuf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
          } catch (dfErr) {
            console.warn('Part 3 skipped (device memory/network):', dfErr.message);
          }
        }

        // 4. Deepfake-Detection-Exp-02-22 FP32 (350.0 MB) — ViT-Base patch32
        if (!exp22Session) {
          try {
            const e22Buf = await getCachedOrFetch(null, HF_EXP22_URL, 'Part 4/4', 350000000, 0.72, 0.25, onProgress);
            if (onProgress) onProgress({ phase: 'init', pct: 0.98, text: 'Finalizing detector…' });
            exp22Session = await ort.InferenceSession.create(e22Buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
          } catch (e22Err) {
            console.warn('Part 4 skipped (device memory/network):', e22Err.message);
          }
        }

        if (onProgress) onProgress({ phase: 'ready', pct: 1, text: 'Engine Ready' });
        return true;
      } catch (err) {
        loadPromise = null;
        throw err;
      }
    })();

    return loadPromise;
  }

  function isLoaded() {
    return Boolean(cfSession);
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

  function softmax2(l0, l1, targetIdx) {
    const mx = Math.max(l0, l1);
    const e0 = Math.exp(l0 - mx);
    const e1 = Math.exp(l1 - mx);
    return (targetIdx === 0 ? e0 : e1) / (e0 + e1);
  }

  async function runCF(ort, inputData) {
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 384, 384]);
    const results = await cfSession.run({ [cfSession.inputNames[0]]: tensor });
    const logit = Number(results[cfSession.outputNames[0]].data[0]);
    return { logit, fakeProb: sigmoid(logit) };
  }

  async function runSmogy(ort, inputData) {
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);
    const results = await smogySession.run({ [smogySession.inputNames[0]]: tensor });
    const out = results[smogySession.outputNames[0]].data;
    // id2label: {'0': 'artificial', '1': 'human'}
    return { aiProb: softmax2(Number(out[0]), Number(out[1]), 0) };
  }

  async function runDFv2(ort, inputData) {
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);
    const results = await dfv2Session.run({ [dfv2Session.inputNames[0]]: tensor });
    const out = results[dfv2Session.outputNames[0]].data;
    // id2label: {'0': 'Realism', '1': 'Deepfake'}
    return { deepfakeProb: softmax2(Number(out[0]), Number(out[1]), 1) };
  }

  async function runExp22(ort, inputData) {
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);
    const results = await exp22Session.run({ [exp22Session.inputNames[0]]: tensor });
    const out = results[exp22Session.outputNames[0]].data;
    // id2label: {'0': 'Deepfake', '1': 'Real'}
    return { deepfakeProb: softmax2(Number(out[0]), Number(out[1]), 0) };
  }

  /** Yield briefly to the browser UI/compositor so the page never freezes and the progress bar paints immediately. */
  function yieldUI() {
    return new Promise((resolve) => {
      if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => setTimeout(resolve, 16));
      } else {
        setTimeout(resolve, 20);
      }
    });
  }

  async function classifyCanvas(source, _mode, onProgress, forensicsHint) {
    await loadModel(_mode, onProgress);
    const ort = await ensureOrt();

    const report = async (pct, text) => {
      if (onProgress) onProgress({ phase: 'analyze', pct, text });
      await yieldUI();
    };

    const sw = source.naturalWidth || source.videoWidth || source.width;
    const sh = source.naturalHeight || source.videoHeight || source.height;
    const faceBoxes = (forensicsHint && forensicsHint.faces && forensicsHint.faces.boxes) ? forensicsHint.faces.boxes : [];
    const isVideoFrame = Boolean(forensicsHint && forensicsHint.isVideoFrame);

    // 1. Primary Model (center + 1 face crop on images, or up to 2 faces on videos — fast & non-freezing)
    await report(0.22, 'Scanning image details…');
    const cfOrig = await runCF(ort, buildCropTensor(source, 'center', null, 384, CLIP_MEAN, CLIP_STD, false));
    let cfLogit = cfOrig.logit;
    let cfFake = cfOrig.fakeProb;
    let cropUsed = 'center';

    if (faceBoxes.length > 0 && forensicsHint.width && forensicsHint.height) {
      const sx = sw / forensicsHint.width;
      const sy = sh / forensicsHint.height;
      const maxFaces = isVideoFrame ? Math.min(2, faceBoxes.length) : 1;
      for (let i = 0; i < maxFaces; i++) {
        await report(0.32 + i * 0.06, 'Inspecting detected face…');
        const b = faceBoxes[i];
        const scaledBox = { x: b.x * sx, y: b.y * sy, width: b.width * sx, height: b.height * sy };
        const r = await runCF(ort, buildCropTensor(source, 'box', scaledBox, 384, CLIP_MEAN, CLIP_STD, false, 1.4));
        if (r.fakeProb > cfFake) { cfFake = r.fakeProb; cfLogit = r.logit; cropUsed = `face-${i + 1}`; }
      }
    } else if (sh > sw * 1.15) {
      await report(0.34, 'Checking portrait region…');
      const u = await runCF(ort, buildCropTensor(source, 'upper', null, 384, CLIP_MEAN, CLIP_STD, false));
      if (u.fakeProb > cfFake) { cfFake = u.fakeProb; cfLogit = u.logit; cropUsed = 'upper-portrait'; }
    }

    // 2. AI-Generated Image Specialist (Swin Transformer — 1 clean pass)
    let smAI = null;
    if (smogySession) {
      await report(0.54, 'Checking AI-generation patterns…');
      const s1 = await runSmogy(ort, buildCropTensor(source, 'center', null, 224, IMAGENET_MEAN, IMAGENET_STD, false));
      smAI = s1.aiProb;
    }

    // 3. Face Manipulation Specialist p16 (1 pass on primary face or center)
    let df2Fake = null;
    if (dfv2Session) {
      await report(0.72, 'Checking facial manipulation…');
      if (faceBoxes.length > 0 && forensicsHint.width && forensicsHint.height) {
        const sx = sw / forensicsHint.width;
        const sy = sh / forensicsHint.height;
        const b = faceBoxes[0];
        const scaledBox = { x: b.x * sx, y: b.y * sy, width: b.width * sx, height: b.height * sy };
        const dfFace = await runDFv2(ort, buildCropTensor(source, 'box', scaledBox, 224, HALF_NORM, HALF_NORM, false, 1.35));
        df2Fake = dfFace.deepfakeProb;
      } else {
        const d1 = await runDFv2(ort, buildCropTensor(source, 'center', null, 224, HALF_NORM, HALF_NORM, false));
        df2Fake = d1.deepfakeProb;
      }
    }

    // 4. Secondary Manipulation Specialist p32 (1 pass on primary face or center)
    let exp22Fake = null;
    if (exp22Session) {
      await report(0.88, 'Cross-checking consistency…');
      if (faceBoxes.length > 0 && forensicsHint.width && forensicsHint.height) {
        const sx = sw / forensicsHint.width;
        const sy = sh / forensicsHint.height;
        const b = faceBoxes[0];
        const scaledBox = { x: b.x * sx, y: b.y * sy, width: b.width * sx, height: b.height * sy };
        const ef = await runExp22(ort, buildCropTensor(source, 'box', scaledBox, 224, HALF_NORM, HALF_NORM, false, 1.4));
        exp22Fake = ef.deepfakeProb;
      } else {
        const e1 = await runExp22(ort, buildCropTensor(source, 'center', null, 224, HALF_NORM, HALF_NORM, false));
        exp22Fake = e1.deepfakeProb;
      }
    }

    await report(0.96, 'Finalizing verdict…');

    // Weighted Consensus Fusion calibrated by training-data quality (NOT file size!):
    // - CommunityForensics v1.1 (2.7M samples, CVPR 2025, ~2.1% FP): 0.52
    // - SMOGY AI (50K+ balanced real/AI Swin): 0.34
    // - DeepFake-Detector-v2 (smaller face dataset — tie-breaker only): 0.08
    // - Deepfake-Exp-02-22 (smaller face dataset — tie-breaker only): 0.06
    let wSum = 0.52;
    let fakeWeighted = 0.52 * cfFake;
    if (smAI !== null) { wSum += 0.34; fakeWeighted += 0.34 * smAI; }
    if (df2Fake !== null) { wSum += 0.08; fakeWeighted += 0.08 * df2Fake; }
    if (exp22Fake !== null) { wSum += 0.06; fakeWeighted += 0.06 * exp22Fake; }

    let fakeProb = fakeWeighted / wSum;

    const activeScores = [cfFake];
    if (smAI !== null) activeScores.push(smAI);
    if (df2Fake !== null) activeScores.push(df2Fake);
    if (exp22Fake !== null) activeScores.push(exp22Fake);

    // Strong-Real Consensus Gate:
    // If both primary high-accuracy models strongly agree REAL, don't let noisy smaller-dataset
    // face fine-tunes (DF-v2 / Exp-02-22) drag down the verdict with false-positive drift.
    if (smAI !== null && cfFake < 0.25 && smAI < 0.25) {
      fakeProb = Math.min(fakeProb, Math.max(cfFake, smAI, 0.03));
    } else if (smAI !== null && cfFake < 0.42 && smAI < 0.42) {
      fakeProb = Math.min(fakeProb, 0.22);
    } else {
      const agreeingFake = activeScores.filter((s) => s >= 0.50).length;
      const maxScore = Math.max(...activeScores);
      if (agreeingFake >= 2 && fakeProb >= 0.42) {
        fakeProb = Math.max(fakeProb, Math.min(0.96, Math.max(fakeProb, maxScore * 0.88)));
      }
    }

    const realPct = Math.round((1 - fakeProb) * 100);
    const fakePct = 100 - realPct;

    // Accurate AI-GENERATED vs DEEPFAKE split:
    // - If SMOGY (AI-image specialist) strongly flags AI (>= 0.55), label AI-GENERATED even on portraits!
    // - If face-manipulation detectors flag high while SMOGY says human photo (< 0.50), label DEEPFAKE.
    const faceManipScore = Math.max(cfFake, df2Fake || 0, exp22Fake || 0);
    let aiShare = 0.5;
    if (smAI !== null && smAI >= 0.55 && smAI >= faceManipScore - 0.12) {
      aiShare = 0.80;
    } else if (smAI !== null && smAI < 0.50 && faceBoxes.length > 0 && faceManipScore >= 0.50) {
      aiShare = 0.20;
    } else if (smAI !== null && smAI > faceManipScore) {
      aiShare = 0.72;
    } else if (faceBoxes.length > 0) {
      aiShare = 0.28;
    } else {
      aiShare = 0.70;
    }

    const aiPct = Math.round(fakePct * aiShare);
    const deepPct = fakePct - aiPct;
    const probs = { real: realPct, deepfake: deepPct, ai: aiPct };

    const threshold = isVideoFrame ? 0.45 : 0.50;

    let key = 'real', label = 'REAL', confidence = realPct;
    let summary = `Analysis classifies this media as authentic Real (${realPct}% Real).`;

    if (fakeProb >= threshold) {
      if (deepPct >= aiPct) {
        key = 'deepfake'; label = 'DEEPFAKE'; confidence = fakePct;
        summary = `Detected facial manipulation (${fakePct}% fake on ${cropUsed}) consistent with a deepfake.`;
      } else {
        key = 'ai'; label = 'AI-GENERATED'; confidence = fakePct;
        summary = `Detected synthetic generation (${fakePct}% AI) consistent with AI-generated media.`;
      }
    }

    const details = [{
      model: `CommunityForensics v1.1 (${cropUsed})`,
      probs: { real: Math.round((1 - cfFake) * 100), deepfake: Math.round(cfFake * 100), ai: 0 },
      note: `87.4 MB CVPR 2025 ViT · logit ${cfLogit.toFixed(2)} · Fake ${(cfFake * 100).toFixed(1)}%`,
    }];
    if (smAI !== null) {
      details.push({
        model: 'SMOGY AI-Images Detector FP32',
        probs: { real: Math.round((1 - smAI) * 100), deepfake: 0, ai: Math.round(smAI * 100) },
        note: `352 MB AI-vs-Human Swin · AI ${(smAI * 100).toFixed(1)}% / Human ${((1 - smAI) * 100).toFixed(1)}%`,
      });
    }
    if (df2Fake !== null) {
      details.push({
        model: 'DeepFake-Detector-v2 FP32',
        probs: { real: Math.round((1 - df2Fake) * 100), deepfake: Math.round(df2Fake * 100), ai: 0 },
        note: `343 MB Face-Swap ViT-p16 · Deepfake ${(df2Fake * 100).toFixed(1)}% / Realism ${((1 - df2Fake) * 100).toFixed(1)}%`,
      });
    }
    if (exp22Fake !== null) {
      details.push({
        model: 'Deepfake-Exp-02-22 FP32',
        probs: { real: Math.round((1 - exp22Fake) * 100), deepfake: Math.round(exp22Fake * 100), ai: 0 },
        note: `350 MB Face-Swap ViT-p32 · Deepfake ${(exp22Fake * 100).toFixed(1)}% / Real ${((1 - exp22Fake) * 100).toFixed(1)}%`,
      });
    }

    return {
      key, label, confidence, summary, probs,
      engine: `${activeScores.length}-Model FP32 Ensemble (~1.13 GB)`,
      isNeural: true,
      details,
    };
  }

  DeepGuard.ai = { MODELS, loadModel, isLoaded, classifyCanvas };
})(window);
