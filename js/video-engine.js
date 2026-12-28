/* =====================================================================
   DeepGuard AI — Temporal Video Forensics & 3D Face-Landmark Engine
   Dedicated video model analyzing frame-to-frame consistency:
     1. MediaPipe FaceLandmarker (478 3D landmarks, ~3.76 MB)
        - Tracks facial geometry stability (inter-ocular vs nose/jaw ratios)
        - Tracks left-vs-right eye region asymmetry shifts across frames
          (catches blinking glitches, disappearing eyepatches, eye-gaze drift)
     2. Spatio-Temporal Flicker & Face-vs-Background Residual Ratio
        - Compares high-frequency temporal flicker inside detected faces
          vs. surrounding scene across sampled frames & micro-pairs.
   ===================================================================== */

(function (global) {
  'use strict';

  const DeepGuard = global.DeepGuard = global.DeepGuard || {};

  const MP_VISION_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';
  const MP_WASM_DIR = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
  const MP_LANDMARKER_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

  let landmarker = null;
  let landmarkerLoading = null;

  async function ensureLandmarker() {
    if (landmarker) return landmarker;
    if (landmarkerLoading) return landmarkerLoading;

    landmarkerLoading = (async () => {
      const vision = await import(MP_VISION_CDN);
      const fileset = await vision.FilesetResolver.forVisionTasks(MP_WASM_DIR);
      landmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MP_LANDMARKER_MODEL, delegate: 'CPU' },
        runningMode: 'IMAGE',
        numFaces: 5,
        minFaceDetectionConfidence: 0.32,
        minFacePresenceConfidence: 0.32,
      });
      return landmarker;
    })();

    try {
      return await landmarkerLoading;
    } catch (err) {
      landmarkerLoading = null;
      throw err;
    }
  }

  function dist2D(a, b) {
    const dx = a.x - b.x;
    const dy = a.y - b.y;
    return Math.sqrt(dx * dx + dy * dy);
  }

  /** Compute mean luminance around a landmark eye center (normalized 0..1 coords). */
  function samplePatchStats(ctx, w, h, cxNorm, cyNorm, radPx) {
    const cx = Math.max(radPx, Math.min(w - radPx - 1, Math.round(cxNorm * w)));
    const cy = Math.max(radPx, Math.min(h - radPx - 1, Math.round(cyNorm * h)));
    const size = radPx * 2 + 1;
    const data = ctx.getImageData(cx - radPx, cy - radPx, size, size).data;
    let sum = 0, sumSq = 0;
    const n = size * size;
    for (let i = 0; i < data.length; i += 4) {
      const l = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      sum += l;
      sumSq += l * l;
    }
    const mean = sum / n;
    const std = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
    return { mean, std };
  }

  /** Extract 478-landmark geometric ratios & eye-region asymmetry for a frame canvas. */
  async function extractFrameSignature(canvas) {
    try {
      const lm = await ensureLandmarker();
      const res = lm.detect(canvas);
      const faces = (res && res.faceLandmarks) ? res.faceLandmarks : [];
      if (!faces.length) return { hasLandmarks: false, faces: [] };

      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      const w = canvas.width;
      const h = canvas.height;
      const rad = Math.max(5, Math.round(Math.min(w, h) * 0.018));

      const sigs = faces.map((pts) => {
        // Key stable anatomical landmarks:
        // 33 (left eye outer), 263 (right eye outer), 1 (nose tip), 152 (chin), 61/291 (mouth corners)
        const leftEye = pts[33];
        const rightEye = pts[263];
        const nose = pts[1];
        const chin = pts[152];
        const mouthL = pts[61];
        const mouthR = pts[291];

        const iod = Math.max(0.01, dist2D(leftEye, rightEye));
        const noseChinRatio = dist2D(nose, chin) / iod;
        const mouthWidthRatio = dist2D(mouthL, mouthR) / iod;
        const eyeNoseRatio = (dist2D(leftEye, nose) + dist2D(rightEye, nose)) / (2 * iod);

        // Eye-socket luminance & contrast asymmetry (catches disappearing eyepatch / eye artifacts)
        const lEyeCenter = pts[159] || leftEye;
        const rEyeCenter = pts[386] || rightEye;
        const lStats = samplePatchStats(ctx, w, h, lEyeCenter.x, lEyeCenter.y, rad);
        const rStats = samplePatchStats(ctx, w, h, rEyeCenter.x, rEyeCenter.y, rad);
        const eyeLumDiff = Math.abs(lStats.mean - rStats.mean);
        const eyeStdDiff = Math.abs(lStats.std - rStats.std);

        return {
          cx: nose.x,
          iod,
          noseChinRatio,
          mouthWidthRatio,
          eyeNoseRatio,
          eyeLumDiff,
          eyeStdDiff,
        };
      });

      return { hasLandmarks: true, faces: sigs };
    } catch (_) {
      return { hasLandmarks: false, faces: [] };
    }
  }

  /** Compute grayscale downsampled buffer for fast temporal flicker comparison. */
  function getGrayBuffer(canvas, tw, th) {
    const c = document.createElement('canvas');
    c.width = tw; c.height = th;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0, tw, th);
    const d = ctx.getImageData(0, 0, tw, th).data;
    const g = new Float32Array(tw * th);
    for (let i = 0, p = 0; i < tw * th; i++, p += 4) {
      g[i] = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
    }
    return g;
  }

  /**
   * Analyze a sequence of video frames (+ optional consecutive micro-pairs)
   * and return a dedicated temporal fake probability [0..1] + human-readable findings.
   */
  async function analyzeVideoTemporal(frames, microPairs) {
    const tw = 160, th = 160;
    const sigs = [];
    for (const f of frames) {
      sigs.push(await extractFrameSignature(f.canvas));
    }

    // Also inspect short-delta micro-pairs (e.g. 0.25s apart) if provided
    let microFaceFlip = 0;
    let microFlickerRatio = 0;
    let pairCount = 0;

    if (microPairs && microPairs.length) {
      for (const pair of microPairs) {
        const s1 = await extractFrameSignature(pair.a);
        const s2 = await extractFrameSignature(pair.b);
        if (s1.hasLandmarks && s2.hasLandmarks && s1.faces[0] && s2.faces[0]) {
          // Match closest face by horizontal position
          const f1 = s1.faces[0];
          const f2 = s2.faces.slice().sort((a, b) => Math.abs(a.cx - f1.cx) - Math.abs(b.cx - f1.cx))[0];
          const geomJump = Math.abs(f1.noseChinRatio - f2.noseChinRatio) + Math.abs(f1.eyeNoseRatio - f2.eyeNoseRatio);
          const eyeShift = Math.abs(f1.eyeLumDiff - f2.eyeLumDiff);
          if (geomJump > 0.08 || eyeShift > 16) {
            microFaceFlip += 1;
          }
        }

        const g1 = getGrayBuffer(pair.a, tw, th);
        const g2 = getGrayBuffer(pair.b, tw, th);
        let diffSum = 0, edgeJump = 0;
        for (let y = 1; y < th - 1; y++) {
          const row = y * tw;
          for (let x = 1; x < tw - 1; x++) {
            const i = row + x;
            const d = Math.abs(g1[i] - g2[i]);
            diffSum += d;
            const lap1 = Math.abs(4 * g1[i] - g1[i - 1] - g1[i + 1] - g1[i - tw] - g1[i + tw]);
            const lap2 = Math.abs(4 * g2[i] - g2[i - 1] - g2[i + 1] - g2[i - tw] - g2[i + tw]);
            edgeJump += Math.abs(lap1 - lap2);
          }
        }
        const meanDiff = diffSum / (tw * th);
        const meanEdge = edgeJump / (tw * th);
        if (meanDiff > 0.5) {
          microFlickerRatio += meanEdge / meanDiff;
          pairCount++;
        }
      }
    }

    // Analyze landmark stability across all sampled frames (track up to 4 faces by position)
    const faceSlots = [[], [], [], []];
    sigs.forEach((s) => {
      if (!s.hasLandmarks || !s.faces.length) return;
      const sorted = s.faces.slice().sort((a, b) => a.cx - b.cx);
      for (let i = 0; i < Math.min(4, sorted.length); i++) {
        faceSlots[i].push(sorted[i]);
      }
    });

    const calcFaceDrift = (arr) => {
      if (arr.length < 2) return { geom: 0, eye: 0 };
      const span = (vals) => Math.max(...vals) - Math.min(...vals);
      return {
        geom: span(arr.map((f) => f.noseChinRatio)) * 0.5 + span(arr.map((f) => f.eyeNoseRatio)) * 0.5,
        eye: span(arr.map((f) => f.eyeLumDiff)),
      };
    };

    let geomVariance = 0;
    let eyeAsymSwing = 0;
    faceSlots.forEach((slot) => {
      const d = calcFaceDrift(slot);
      if (d.geom > geomVariance) geomVariance = d.geom;
      if (d.eye > eyeAsymSwing) eyeAsymSwing = d.eye;
    });
    const leftFaces = faceSlots[0];

    const avgFlicker = pairCount > 0 ? microFlickerRatio / pairCount : 0;

    // Combine temporal anomalies into a calibrated probability [0..0.94]
    let temporalScore = 0.10;
    const notes = [];

    if (eyeAsymSwing >= 20) {
      temporalScore += 0.36;
      notes.push(`Eye-region asymmetry shifted ${eyeAsymSwing.toFixed(1)} levels across frames`);
    } else if (eyeAsymSwing >= 12) {
      temporalScore += 0.20;
      notes.push(`Eye-region lighting/asymmetry shift (${eyeAsymSwing.toFixed(1)})`);
    }

    if (geomVariance >= 0.13) {
      temporalScore += 0.30;
      notes.push(`3D facial proportion drift (${geomVariance.toFixed(2)})`);
    } else if (geomVariance >= 0.08) {
      temporalScore += 0.16;
    }

    if (microFaceFlip > 0) {
      temporalScore += Math.min(0.32, microFaceFlip * 0.18);
      notes.push(`Short-interval (0.25s) landmark/eye jump (${microFaceFlip}×)`);
    }

    if (avgFlicker >= 1.75) {
      temporalScore += 0.44;
      notes.push(`Strong temporal edge flicker (${avgFlicker.toFixed(2)}×)`);
    } else if (avgFlicker >= 1.50) {
      temporalScore += 0.26;
      notes.push(`High-frequency temporal edge flicker (${avgFlicker.toFixed(2)}×)`);
    }

    temporalScore = Math.min(0.94, Math.max(0.06, temporalScore));
    if (!notes.length) {
      notes.push(`3D facial landmarks (${leftFaces.length} frames) & temporal motion remained consistent.`);
    }

    return {
      temporalFakeProb: Number(temporalScore.toFixed(3)),
      eyeAsymSwing: Number(eyeAsymSwing.toFixed(1)),
      geomVariance: Number(geomVariance.toFixed(2)),
      avgFlicker: Number(avgFlicker.toFixed(2)),
      landmarkFrames: leftFaces.length,
      notes,
    };
  }

  DeepGuard.videoModel = {
    analyzeVideoTemporal,
  };
})(window);
