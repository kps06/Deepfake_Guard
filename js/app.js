/* =====================================================================
   DeepGuard AI — Real Neural Detector Controller (Zero Config)
   Always runs Dual-Engine (CommunityForensics v1.1 FP32 + SMOGY AI)
   automatically in the browser, plus renders live visual examples.
   ===================================================================== */

(function () {
  'use strict';

  const F = window.DeepGuard.forensics;
  const AI = window.DeepGuard.ai;
  const Charts = window.DeepGuard.charts;

  const MODEL_MODE = 'cf_smogy';

  const state = {
    mode: 'idle',
    lastFile: null,
    sourceCanvas: null,
    activeCanvas: null,
    activeForensics: null,
    activeVerdict: null,
    meta: null,
    fileName: '',
    viewMode: 'split',
    showFaces: true,
    showGrid: false,
    elaQuality: 0.90,
    elaGain: 18,
    splitPct: 50,
    videoResult: null,
    selectedFrameIdx: 0,
    videoSortKey: 'index',
    videoSortAsc: true,
    maxVideoFrames: 6,
    paperChartMode: 'sharpness',
    busy: false,
  };

  const $ = (id) => document.getElementById(id);
  const dom = {};

  function cacheDom() {
    [
      'modelStatusPill', 'modelStatusDot', 'modelStatusText',
      'cloudConfigBtn', 'cloudBtnDot', 'cloudBtnText',
      'cloudModal', 'closeCloudModalBtn', 'cfgProxyUrl', 'cfgApiUser', 'cfgApiSecret', 'clearCloudBtn', 'saveCloudBtn',
      'dropzone', 'fileInput',
      'progressBox', 'progressText', 'progressFill', 'progressPct',
      'errorBanner', 'errorText', 'retryModelBtn',
      'resultsWorkspace', 'verdictCard', 'verdictIcon', 'verdictEyebrow',
      'verdictLabel', 'verdictConfidence', 'verdictSummary', 'verdictFile',
      'probRealVal', 'probRealBar', 'probDeepVal', 'probDeepBar', 'probAIVal', 'probAIBar',
      'verdictEngineFoot', 'fileDimsInfo',
      'downloadXrayBtn', 'exportCsvBtn', 'exportJsonBtn', 'printBtn', 'newFileBtn',
      'stageContainer', 'legendBar', 'elaQualitySlider', 'elaQualityVal', 'elaGainSlider', 'elaGainVal',
      'neuralDetailsList',
      'sigSharp', 'sigSharpSub', 'sigBlocks', 'sigBlocksSub', 'sigEla', 'sigElaSub', 'sigMeta', 'sigMetaSub',
      'videoPanel', 'videoSummary', 'videoFrameCount', 'videoChartBox', 'videoFilmstrip', 'videoTableBody',
      'paperChartBox', 'paperChartNote', 'refsToggle', 'refsList',
      'checklistProgressFill', 'checklistProgressText', 'resetChecklistBtn',
      'evPlatform', 'evAccount', 'evLink', 'evNotes', 'copyEvidenceBtn',
      'chartTooltip', 'toast',
    ].forEach((id) => { dom[id] = $(id); });
  }

  let toastTimer = null;
  function showToast(msg) {
    dom.toast.textContent = msg;
    dom.toast.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => dom.toast.classList.remove('show'), 2800);
  }

  function setStatus(kind, text) {
    dom.modelStatusPill.className = 'model-status-pill' + (kind === 'ready' ? ' ready' : kind === 'error' ? ' error' : '');
    dom.modelStatusDot.className = 'status-dot' + (kind === 'loading' ? ' loading' : '');
    dom.modelStatusText.textContent = text;
  }

  function setProgress(pct, text) {
    if (pct === null) {
      dom.progressBox.classList.remove('active');
      return;
    }
    const p = Math.max(0, Math.min(100, Math.round(pct * 100)));
    dom.progressBox.classList.add('active');
    dom.progressFill.style.width = Math.max(3, p) + '%';
    dom.progressText.textContent = text || 'Processing…';
    dom.progressPct.textContent = p + '%';
  }

  function showError(msg) {
    if (!msg) {
      dom.errorBanner.classList.remove('active');
      return;
    }
    dom.errorText.textContent = msg;
    dom.errorBanner.classList.add('active');
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
  }

  /* ----------------- Warm Up Dual Neural Engine ----------------- */
  async function warmupModel() {
    showError('');
    if (AI.isLoaded(MODEL_MODE)) {
      setStatus('ready', 'Neural Engine Ready');
      setProgress(null);
      return true;
    }
    setStatus('loading', 'Loading Neural Engine…');
    try {
      await AI.loadModel(MODEL_MODE, (info) => {
        if (info.phase === 'download' || info.phase === 'init') {
          setProgress(info.pct || 0.05, info.text);
        }
      });
      setStatus('ready', 'Neural Engine Ready');
      setProgress(null);
      return true;
    } catch (err) {
      setStatus('error', 'Engine Load Failed');
      setProgress(null);
      showError(`Could not load neural models (${err.message}). Check internet connection and click Retry.`);
      return false;
    }
  }

  /* ------------------- Verdict Banner ------------------- */
  const VERDICT_ICONS = {
    real: '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    deepfake: '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    ai: '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3L12 3Z"/></svg>',
  };

  function renderVerdict(verdict, eyebrowText, fileLine) {
    dom.verdictCard.className = 'verdict-card verdict-' + verdict.key;
    dom.verdictIcon.innerHTML = VERDICT_ICONS[verdict.key];
    dom.verdictEyebrow.textContent = eyebrowText || 'DIRECT VERDICT';
    dom.verdictLabel.textContent = verdict.label;
    dom.verdictConfidence.textContent = `${verdict.confidence}% Confidence`;
    dom.verdictSummary.textContent = verdict.summary;
    dom.verdictFile.textContent = fileLine || '';
    dom.verdictEngineFoot.textContent = `Engine: ${verdict.engine}`;

    dom.probRealVal.textContent = verdict.probs.real + '%';
    dom.probRealBar.style.width = verdict.probs.real + '%';
    dom.probDeepVal.textContent = verdict.probs.deepfake + '%';
    dom.probDeepBar.style.width = verdict.probs.deepfake + '%';
    dom.probAIVal.textContent = verdict.probs.ai + '%';
    dom.probAIBar.style.width = verdict.probs.ai + '%';

    const details = verdict.details || [];
    if (details.length) {
      dom.neuralDetailsList.innerHTML = details.map((d) => `
        <li class="reason-item" style="flex-direction:column;gap:5px">
          <div style="display:flex;justify-content:space-between;width:100%;align-items:center">
            <strong class="mono" style="font-size:0.78rem;color:var(--text)">${escapeHtml(d.model)}</strong>
            <span class="mono" style="font-size:0.72rem">
              <span style="color:var(--real)">R ${d.probs.real}%</span> ·
              <span style="color:var(--deepfake)">DF ${d.probs.deepfake}%</span> ·
              <span style="color:var(--ai)">AI ${d.probs.ai}%</span>
            </span>
          </div>
          <span style="font-size:0.74rem;color:var(--text-muted)">${escapeHtml(d.note)}</span>
        </li>
      `).join('');
    }
  }

  function renderForensics() {
    const f = state.activeForensics;
    const md = state.meta;
    if (!f) return;

    dom.sigSharp.textContent = f.sharpness.variance.toFixed(1);
    dom.sigSharpSub.textContent = f.sharpness.variance < 45 ? 'Soft / blurred' : (f.sharpness.variance >= 200 ? 'Crisp edges' : 'Moderate detail');

    dom.sigBlocks.textContent = f.blocks.ratio.toFixed(2) + '×';
    dom.sigBlocksSub.textContent = f.blocks.ratio >= 1.55 ? 'Heavy JPEG grid' : (f.blocks.ratio >= 1.22 ? 'Mild compression' : 'Clean grid');

    dom.sigEla.textContent = f.ela.anomalyRatio.toFixed(2) + '×';
    dom.sigElaSub.textContent = `Peak: ${f.ela.peakZone.label}`;

    if (md) {
      dom.sigMeta.textContent = md.foundAI.length ? `AI: ${md.foundAI[0]}` :
                                md.foundEdit.length ? `Edit: ${md.foundEdit[0]}` :
                                md.hasExif ? 'EXIF Present' : 'No EXIF';
      dom.sigMetaSub.textContent = `${md.dimensions} • ${md.sizeFormatted}`;
      dom.fileDimsInfo.textContent = `${md.name} • ${md.dimensions} • ${md.sizeFormatted}`;
    }
  }

  /* ------------------ X-ray Split Viewport ------------------ */
  function composeCanvas(baseCanvas, f, includeOverlays) {
    const out = document.createElement('canvas');
    out.width = baseCanvas.width; out.height = baseCanvas.height;
    const ctx = out.getContext('2d');
    ctx.drawImage(baseCanvas, 0, 0);
    if (!includeOverlays || !f) return out;
    const w = out.width, h = out.height;

    if (state.showGrid && f.ela) {
      ctx.save();
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.5)';
      ctx.lineWidth = Math.max(1, Math.round(w / 480));
      for (let i = 1; i < 4; i++) {
        ctx.beginPath(); ctx.moveTo((w * i) / 4, 0); ctx.lineTo((w * i) / 4, h); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, (h * i) / 4); ctx.lineTo(w, (h * i) / 4); ctx.stroke();
      }
      const pz = f.ela.peakZone;
      ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = Math.max(2, Math.round(w / 240));
      ctx.setLineDash([6, 4]);
      ctx.strokeRect((pz.col * w) / 4 + 2, (pz.row * h) / 4 + 2, w / 4 - 4, h / 4 - 4);
      ctx.restore();
    }

    if (state.showFaces && f.faces && f.faces.boxes.length) {
      ctx.save();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = Math.max(2, Math.round(w / 260));
      f.faces.boxes.forEach((b, i) => {
        ctx.strokeRect(b.x, b.y, b.width, b.height);
        const label = `Face ${i + 1}`;
        ctx.font = `600 ${Math.max(11, Math.round(w / 52))}px JetBrains Mono, monospace`;
        const tw = ctx.measureText(label).width;
        const lh = Math.max(16, Math.round(w / 38));
        ctx.fillStyle = 'rgba(7, 7, 9, 0.88)';
        ctx.fillRect(b.x, Math.max(0, b.y - lh), tw + 10, lh);
        ctx.fillStyle = '#f87171';
        ctx.fillText(label, b.x + 5, Math.max(lh - 4, b.y - 5));
      });
      ctx.restore();
    }
    return out;
  }

  function makeLabel(text, side) {
    const el = document.createElement('div');
    el.className = 'stage-label ' + side;
    el.textContent = text;
    return el;
  }

  function renderViewport() {
    const c = dom.stageContainer;
    c.innerHTML = '';
    if (!state.activeCanvas || !state.activeForensics) return;

    const orig = composeCanvas(state.activeCanvas, state.activeForensics, true);
    const heat = composeCanvas(state.activeForensics.ela.heatCanvas, state.activeForensics, state.showGrid);
    const raw = composeCanvas(state.activeForensics.ela.rawCanvas, state.activeForensics, state.showGrid);
    dom.legendBar.style.display = (state.viewMode === 'split' || state.viewMode === 'heat' || state.viewMode === 'sbs') ? 'flex' : 'none';

    if (state.viewMode === 'original' || state.viewMode === 'heat' || state.viewMode === 'raw') {
      const f = document.createElement('div');
      f.className = 'stage-frame';
      const target = state.viewMode === 'original' ? orig : state.viewMode === 'heat' ? heat : raw;
      const lbl = state.viewMode === 'original' ? 'Original' : state.viewMode === 'heat' ? 'X-ray Heatmap' : 'X-ray Raw';
      f.append(target, makeLabel(lbl, 'left'));
      c.appendChild(f);
      return;
    }

    if (state.viewMode === 'sbs') {
      const wrap = document.createElement('div');
      wrap.className = 'side-by-side-wrap';
      const p1 = document.createElement('div'); p1.className = 'sbs-pane'; p1.append(orig, makeLabel('Original', 'left'));
      const p2 = document.createElement('div'); p2.className = 'sbs-pane'; p2.append(heat, makeLabel('X-ray (ELA)', 'left'));
      wrap.append(p1, p2);
      c.appendChild(wrap);
      return;
    }

    const frame = document.createElement('div');
    frame.className = 'stage-frame split-container';
    frame.appendChild(heat);
    const overlay = document.createElement('div');
    overlay.className = 'split-overlay';
    overlay.style.width = state.splitPct + '%';
    overlay.appendChild(orig);
    const divider = document.createElement('div');
    divider.className = 'split-divider';
    divider.style.left = state.splitPct + '%';
    const handle = document.createElement('div');
    handle.className = 'split-handle';
    handle.innerHTML = '&#x21C4;';
    divider.appendChild(handle);
    frame.append(overlay, divider, makeLabel('Original', 'left'), makeLabel('X-ray (ELA)', 'right'));
    c.appendChild(frame);

    requestAnimationFrame(() => {
      const rect = heat.getBoundingClientRect();
      if (rect.width > 0) {
        orig.style.width = rect.width + 'px';
        orig.style.height = rect.height + 'px';
      }
    });

    let dragging = false;
    const move = (x) => {
      const r = frame.getBoundingClientRect();
      const pct = Math.max(2, Math.min(98, ((x - r.left) / r.width) * 100));
      state.splitPct = pct;
      overlay.style.width = pct + '%';
      divider.style.left = pct + '%';
    };
    frame.addEventListener('pointerdown', (e) => { dragging = true; frame.setPointerCapture(e.pointerId); move(e.clientX); });
    frame.addEventListener('pointermove', (e) => { if (dragging) move(e.clientX); });
    frame.addEventListener('pointerup', () => { dragging = false; });
    frame.addEventListener('pointercancel', () => { dragging = false; });
  }

  /* ------------------ Draw Paper Example Illustrations ------------------ */
  function renderExampleIllustrations() {
    // 1. Paper Fig. 1: Sharpness drop mini bar chart (860.6 -> 10.9)
    const c1 = $('exRealCanvas');
    if (c1) {
      const ctx = c1.getContext('2d');
      ctx.fillStyle = '#0c0e11'; ctx.fillRect(0, 0, 380, 160);
      const bars = [
        { lbl: 'Orig', val: 860.6, col: '#22c55e' },
        { lbl: 'JPG50', val: 754.7, col: '#4ade80' },
        { lbl: 'JPG10', val: 553.1, col: '#f59e0b' },
        { lbl: 'Resize', val: 113.9, col: '#fb923c' },
        { lbl: 'Blur', val: 10.9, col: '#ef4444' },
      ];
      bars.forEach((b, i) => {
        const x = 32 + i * 66;
        const h = Math.max(4, (b.val / 920) * 82);
        const y = 122 - h;
        ctx.fillStyle = b.col;
        ctx.fillRect(x, y, 42, h);
        ctx.fillStyle = '#e4e4e7'; ctx.font = '600 9.5px JetBrains Mono, monospace';
        ctx.fillText(String(b.val), x + 2, y - 4);
        ctx.fillStyle = '#a1a1aa';
        ctx.fillText(b.lbl, x + 5, 138);
      });
    }

    // 2. Paper Fig. 2: Mirrored Head Splice X-ray Boundary
    const c2 = $('exDeepfakeCanvas');
    if (c2) {
      const ctx = c2.getContext('2d');
      ctx.fillStyle = '#09090d'; ctx.fillRect(0, 0, 380, 160);
      const glow = ctx.createRadialGradient(190, 74, 12, 190, 74, 62);
      glow.addColorStop(0, 'rgba(239, 68, 68, 0.7)');
      glow.addColorStop(0.65, 'rgba(245, 158, 11, 0.25)');
      glow.addColorStop(1, 'rgba(9, 9, 13, 0)');
      ctx.fillStyle = glow; ctx.fillRect(0, 0, 380, 160);
      ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.ellipse(190, 74, 38, 46, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#fca5a5'; ctx.font = '600 10.5px JetBrains Mono, monospace';
      ctx.fillText('FIG. 2: MIRRORED HEAD X-RAY HIGHLIGHT', 24, 142);
    }

    // 3. Paper Sec. 2.1–2.4: GAN / Diffusion Synthetic Detection
    const c3 = $('exAICanvas');
    if (c3) {
      const ctx = c3.getContext('2d');
      const g = ctx.createLinearGradient(0, 0, 380, 160);
      g.addColorStop(0, '#181108'); g.addColorStop(1, '#26140a');
      ctx.fillStyle = g; ctx.fillRect(0, 0, 380, 160);
      [26, 46, 66].forEach((r, idx) => {
        ctx.strokeStyle = `rgba(245, 158, 11, ${0.65 - idx * 0.16})`;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(190, 72, r, 0, Math.PI * 2); ctx.stroke();
      });
      ctx.fillStyle = '#fcd34d'; ctx.font = '600 10.5px JetBrains Mono, monospace';
      ctx.fillText('GAN / DIFFUSION · DUAL-ViT + HUMAN CHECK', 24, 142);
    }
  }

  /* ------------------ Real Image & Video Handlers ------------------ */
  async function handleFile(file) {
    if (!file || state.busy) return;
    state.lastFile = file;
    showError('');
    if (file.type.startsWith('video/') || /\.(mp4|webm|mov|ogg|m4v)$/i.test(file.name)) {
      await analyzeVideoFile(file);
    } else if (file.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp|gif)$/i.test(file.name)) {
      await analyzeImageFile(file);
    } else {
      showToast('Unsupported format. Please upload an image or video.');
    }
  }

  async function analyzeImageFile(file) {
    state.busy = true;
    state.mode = 'image';
    state.videoResult = null;
    state.fileName = file.name;
    dom.videoPanel.classList.remove('active');
    dom.exportCsvBtn.style.display = 'none';

    const url = URL.createObjectURL(file);
    try {
      setProgress(0.05, 'Decoding image locally…');
      const img = await F.loadImageFromURL(url);
      if (typeof img.decode === 'function') {
        try { await img.decode(); } catch (_) { /* ignore decode fallback */ }
      }
      const work = F.createWorkingCanvas(img, img.naturalWidth, img.naturalHeight, 960);
      state.sourceCanvas = work.canvas;
      state.activeCanvas = work.canvas;

      const meta = await F.inspectMetadata(file, work.naturalWidth, work.naturalHeight);
      state.meta = meta;

      setProgress(0.84, AI.isCloudConfigured() ? 'Analyzing with Cloud AI & ELA X-ray…' : 'Running neural inference & ELA X-ray…');
      const forensics = await F.analyzeCanvas(work.canvas, { elaQuality: state.elaQuality, elaGain: state.elaGain }, meta);
      state.activeForensics = forensics;

      let verdict = null;
      if (AI.isCloudConfigured()) {
        try {
          verdict = await AI.classifyCloud(file, 'image');
        } catch (cloudErr) {
          showToast(`Cloud AI fallback (${cloudErr.message}) — using local Dual-FP32.`);
        }
      }
      if (!verdict) {
        const ready = await warmupModel();
        if (!ready) return;
        verdict = await AI.classifyCanvas(img, MODEL_MODE, (p) => setProgress(p.pct, p.text), forensics);
      }
      state.activeVerdict = verdict;

      dom.resultsWorkspace.classList.add('active');
      renderVerdict(verdict, 'DIRECT VERDICT', `${file.name} • ${work.naturalWidth}×${work.naturalHeight} px • ${F.formatBytes(file.size)}`);
      renderViewport();
      renderForensics();
      setProgress(null);
      showToast(`Verdict: ${verdict.label} (${verdict.confidence}%)`);
    } catch (err) {
      setProgress(null);
      showError(`Analysis failed: ${err.message}`);
    } finally {
      URL.revokeObjectURL(url);
      state.busy = false;
    }
  }

  async function analyzeVideoFile(file) {
    state.busy = true;
    state.mode = 'video';
    state.fileName = file.name;
    showError('');

    const useCloud = AI.isCloudConfigured();
    if (!useCloud) {
      const ready = await warmupModel();
      if (!ready) { state.busy = false; return; }
    }

    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.muted = true; video.playsInline = true; video.preload = 'auto'; video.src = url;

    try {
      await new Promise((resolve, reject) => {
        video.onloadedmetadata = resolve;
        video.onerror = () => reject(new Error('Could not decode video. Try MP4 (H.264) or WebM.'));
      });

      let cloudOverall = null;
      if (useCloud) {
        try {
          setProgress(0.25, 'Uploading video to Cloud AI (Sightengine)…');
          cloudOverall = await AI.classifyCloud(file, 'video');
        } catch (cloudErr) {
          showToast(`Cloud video fallback (${cloudErr.message}) — using local frames.`);
          const ready = await warmupModel();
          if (!ready) { state.busy = false; return; }
        }
      }

      const duration = isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
      const count = duration < 1 ? Math.min(4, state.maxVideoFrames) : state.maxVideoFrames;
      const meta = await F.inspectMetadata(file, video.videoWidth, video.videoHeight);
      state.meta = meta;

      const frames = [];
      for (let i = 0; i < count; i++) {
        const t = Math.min(Math.max(0, duration * ((i + 0.5) / count)), Math.max(0, duration - 0.05));
        setProgress(0.35 + (i / count) * 0.6, `Extracting frame ${i + 1} of ${count} (${t.toFixed(2)}s)…`);

        await new Promise((resolve) => {
          const onSeeked = () => { cleanup(); resolve(); };
          const timer = setTimeout(() => { cleanup(); resolve(); }, 4000);
          function cleanup() { clearTimeout(timer); video.removeEventListener('seeked', onSeeked); }
          video.addEventListener('seeked', onSeeked);
          video.currentTime = t;
        });

        const work = F.createWorkingCanvas(video, video.videoWidth, video.videoHeight, 768);
        const forensics = await F.analyzeCanvas(work.canvas, { elaQuality: state.elaQuality, elaGain: state.elaGain }, meta);
        forensics.isVideoFrame = true;
        const verdict = cloudOverall || await AI.classifyCanvas(work.canvas, MODEL_MODE, null, forensics);
        forensics.verdict = verdict;

        const thumb = document.createElement('canvas');
        thumb.width = 224; thumb.height = Math.round((224 * work.height) / work.width);
        thumb.getContext('2d').drawImage(work.canvas, 0, 0, thumb.width, thumb.height);

        frames.push({ index: i + 1, timestamp: Number(t.toFixed(2)), canvas: work.canvas, thumbUrl: thumb.toDataURL('image/jpeg', 0.72), metrics: forensics, verdict });
      }

      // Peak-aware video aggregation (or direct Cloud AI video verdict)
      const counts = { real: 0, deepfake: 0, ai: 0 };
      frames.forEach((f) => { counts[f.verdict.key]++; });
      const n = frames.length;

      let overallVerdict = cloudOverall;
      if (!overallVerdict) {
        const ranked = frames.slice().sort((a, b) => (b.verdict.probs.deepfake + b.verdict.probs.ai) - (a.verdict.probs.deepfake + a.verdict.probs.ai));
        const topK = ranked.slice(0, Math.max(1, Math.ceil(frames.length / 2)));

        let sumR = 0, sumD = 0, sumA = 0;
        topK.forEach((f) => {
          sumR += f.verdict.probs.real;
          sumD += f.verdict.probs.deepfake;
          sumA += f.verdict.probs.ai;
        });
        const kLen = topK.length;
        const pR = Math.round(sumR / kLen);
        const pD = Math.round(sumD / kLen);
        const pA = Math.max(0, 100 - pR - pD);

        let key = 'real', label = 'REAL', confidence = pR;
        let summary = `Across ${n} sampled frames, ${counts.real} scored Real with consistent facial & pixel signatures.`;

        const fakeFrames = counts.deepfake + counts.ai;
        if (fakeFrames >= Math.max(2, Math.ceil(n * 0.3)) || (pD + pA) >= 46) {
          if (counts.deepfake >= counts.ai && pD >= pA) {
            key = 'deepfake'; label = 'DEEPFAKE'; confidence = Math.max(pD, pD + pA);
            summary = `Flagged ${fakeFrames} of ${n} frames (${topK.length} peak frames avg ${pD + pA}% synthetic/manipulated) — consistent with a deepfake video.`;
          } else {
            key = 'ai'; label = 'AI-GENERATED'; confidence = Math.max(pA, pD + pA);
            summary = `Flagged ${fakeFrames} of ${n} frames (${topK.length} peak frames avg ${pD + pA}% synthetic) — consistent with an AI-generated video.`;
          }
        }

        overallVerdict = {
          key, label, confidence, summary, probs: { real: pR, deepfake: pD, ai: pA },
          engine: AI.MODELS[MODEL_MODE].name, isNeural: true,
          details: [{ model: `Video Avg (${n} frames)`, probs: { real: pR, deepfake: pD, ai: pA }, note: `Frame votes — ${counts.real} Real · ${counts.deepfake} Deepfake · ${counts.ai} AI-Generated` }],
        };
      }

      state.videoResult = { duration: Number(duration.toFixed(2)), width: video.videoWidth, height: video.videoHeight, frames, counts, overallVerdict };
      state.activeVerdict = overallVerdict;

      dom.videoPanel.classList.add('active');
      dom.exportCsvBtn.style.display = 'inline-flex';
      dom.resultsWorkspace.classList.add('active');
      renderVerdict(overallVerdict, `OVERALL VIDEO VERDICT (${n} FRAMES)`, `${file.name} • ${video.videoWidth}×${video.videoHeight} px • ${duration.toFixed(1)}s`);
      dom.videoSummary.textContent = `${counts.real} Real · ${counts.deepfake} Deepfake · ${counts.ai} AI-Generated — click any frame to inspect its X-ray.`;
      selectVideoFrame(0);
      setProgress(null);
      showToast(`Video verdict: ${label} (${confidence}%)`);
    } catch (err) {
      setProgress(null);
      showError(`Video analysis failed: ${err.message}`);
    } finally {
      URL.revokeObjectURL(url);
      state.busy = false;
    }
  }

  function selectVideoFrame(idx) {
    if (!state.videoResult || !state.videoResult.frames[idx]) return;
    state.selectedFrameIdx = idx;
    const f = state.videoResult.frames[idx];
    state.sourceCanvas = f.canvas;
    state.activeCanvas = f.canvas;
    state.activeForensics = f.metrics;
    renderViewport();
    renderForensics();
    renderVideoChart();
    renderVideoFilmstrip();
    renderVideoTable();
  }

  function renderVideoChart() {
    if (!state.videoResult) return;
    Charts.renderVideoChart(dom.videoChartBox, state.videoResult.frames, state.selectedFrameIdx, selectVideoFrame, dom.chartTooltip);
  }

  function renderVideoFilmstrip() {
    dom.videoFilmstrip.innerHTML = '';
    state.videoResult.frames.forEach((f, idx) => {
      const v = f.verdict;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'frame-thumb' + (idx === state.selectedFrameIdx ? ' active' : '');
      btn.innerHTML = `
        <img src="${f.thumbUrl}" alt="Frame ${f.index}" />
        <div class="frame-thumb-meta">
          <strong>F${f.index}</strong>
          <span class="v-pill ${v.key}">${v.key === 'ai' ? 'AI' : v.key}</span>
        </div>`;
      btn.addEventListener('click', () => selectVideoFrame(idx));
      dom.videoFilmstrip.appendChild(btn);
    });
  }

  function renderVideoTable() {
    const key = state.videoSortKey, dir = state.videoSortAsc ? 1 : -1;
    const rows = state.videoResult.frames.map((f, idx) => ({ f, idx }));
    rows.sort((a, b) => {
      const val = (x) => {
        if (key === 'index') return x.f.index;
        if (key === 'timestamp') return x.f.timestamp;
        if (key === 'conf') return x.f.verdict.confidence;
        if (key === 'real') return x.f.verdict.probs.real;
        if (key === 'deepfake') return x.f.verdict.probs.deepfake;
        if (key === 'ai') return x.f.verdict.probs.ai;
        if (key === 'sharpness') return x.f.metrics.sharpness.variance;
        if (key === 'verdict') return x.f.verdict.key.charCodeAt(0);
        return x.f.index;
      };
      return (val(a) - val(b)) * dir;
    });
    dom.videoTableBody.innerHTML = rows.map(({ f, idx }) => {
      const v = f.verdict;
      return `
        <tr class="${idx === state.selectedFrameIdx ? 'selected' : ''}" data-idx="${idx}">
          <td class="mono"><strong>#${f.index}</strong></td>
          <td class="mono">${f.timestamp.toFixed(2)}s</td>
          <td><span class="v-pill ${v.key}">${v.label}</span></td>
          <td class="mono">${v.confidence}%</td>
          <td class="mono">${v.probs.real}%</td>
          <td class="mono">${v.probs.deepfake}%</td>
          <td class="mono">${v.probs.ai}%</td>
          <td class="mono">${f.metrics.sharpness.variance.toFixed(1)}</td>
        </tr>`;
    }).join('');
    dom.videoTableBody.querySelectorAll('tr').forEach((tr) => tr.addEventListener('click', () => selectVideoFrame(Number(tr.dataset.idx))));
  }

  let elaTimer = null;
  function scheduleEla() {
    clearTimeout(elaTimer);
    elaTimer = setTimeout(async () => {
      if (!state.activeCanvas || !state.activeForensics) return;
      state.activeForensics.ela = await F.computeELA(state.activeCanvas, state.elaQuality, state.elaGain);
      renderViewport();
      renderForensics();
    }, 90);
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportXray() {
    if (!state.activeForensics) return;
    const c = state.viewMode === 'raw' ? state.activeForensics.ela.rawCanvas : state.activeForensics.ela.heatCanvas;
    c.toBlob((b) => { if (b) downloadBlob(b, `deepguard_xray_${(state.fileName || 'media').replace(/\.[^.]+$/, '')}.png`); }, 'image/png');
  }

  function exportJson() {
    if (!state.activeVerdict) return;
    const payload = {
      tool: 'DeepGuard AI',
      generatedAt: new Date().toISOString(),
      file: state.meta,
      verdict: state.activeVerdict,
      pixelForensics: state.activeForensics ? {
        sharpness: state.activeForensics.sharpness.variance,
        jpegBlockRatio: state.activeForensics.blocks.ratio,
        elaAnomalyRatio: state.activeForensics.ela.anomalyRatio,
        elaPeakZone: state.activeForensics.ela.peakZone.label,
      } : null,
      frames: state.videoResult ? state.videoResult.frames.map((f) => ({
        frame: f.index, timestamp: f.timestamp, verdict: f.verdict.label, confidence: f.verdict.confidence, probs: f.verdict.probs,
      })) : null,
    };
    downloadBlob(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }), `deepguard_verdict_${(state.fileName || 'media').replace(/\.[^.]+$/, '')}.json`);
    showToast('Exported JSON verdict report.');
  }

  function exportCsv() {
    if (!state.videoResult) return;
    const rows = [['Frame', 'Time_Sec', 'Verdict', 'Confidence_Pct', 'Real_Pct', 'Deepfake_Pct', 'AI_Pct', 'Sharpness'].join(',')];
    state.videoResult.frames.forEach((f) => {
      const v = f.verdict;
      rows.push([f.index, f.timestamp, v.label, v.confidence, v.probs.real, v.probs.deepfake, v.probs.ai, f.metrics.sharpness.variance].join(','));
    });
    downloadBlob(new Blob([rows.join('\n')], { type: 'text/csv' }), `deepguard_frames_${(state.fileName || 'video').replace(/\.[^.]+$/, '')}.csv`);
    showToast('Exported video CSV.');
  }

  function bindEvents() {
    dom.retryModelBtn.addEventListener('click', async () => {
      await warmupModel();
      if (state.lastFile) handleFile(state.lastFile);
    });

    dom.dropzone.addEventListener('click', () => dom.fileInput.click());
    dom.fileInput.addEventListener('change', (e) => { if (e.target.files[0]) handleFile(e.target.files[0]); e.target.value = ''; });
    ['dragenter', 'dragover'].forEach((ev) => dom.dropzone.addEventListener(ev, (e) => { e.preventDefault(); dom.dropzone.classList.add('drag-over'); }));
    ['dragleave', 'drop'].forEach((ev) => dom.dropzone.addEventListener(ev, (e) => { e.preventDefault(); dom.dropzone.classList.remove('drag-over'); }));
    dom.dropzone.addEventListener('drop', (e) => { if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });

    document.querySelectorAll('[data-view-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-view-mode]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.viewMode = btn.dataset.viewMode;
        renderViewport();
      });
    });

    document.querySelectorAll('[data-overlay-toggle]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const k = btn.dataset.overlayToggle;
        if (k === 'faces') { state.showFaces = !state.showFaces; btn.classList.toggle('active', state.showFaces); }
        if (k === 'grid') { state.showGrid = !state.showGrid; btn.classList.toggle('active', state.showGrid); }
        renderViewport();
      });
    });

    dom.elaQualitySlider.addEventListener('input', () => {
      state.elaQuality = Number(dom.elaQualitySlider.value) / 100;
      dom.elaQualityVal.textContent = dom.elaQualitySlider.value + '%';
      scheduleEla();
    });
    dom.elaGainSlider.addEventListener('input', () => {
      state.elaGain = Number(dom.elaGainSlider.value);
      dom.elaGainVal.textContent = dom.elaGain + '×';
      scheduleEla();
    });

    dom.videoFrameCount.addEventListener('change', () => {
      state.maxVideoFrames = Number(dom.videoFrameCount.value);
      if (state.lastFile && state.mode === 'video') handleFile(state.lastFile);
    });
    document.querySelectorAll('#videoTable th[data-sort]').forEach((th) => {
      th.addEventListener('click', () => {
        const k = th.dataset.sort;
        if (state.videoSortKey === k) state.videoSortAsc = !state.videoSortAsc;
        else { state.videoSortKey = k; state.videoSortAsc = true; }
        renderVideoTable();
      });
    });

    dom.downloadXrayBtn.addEventListener('click', exportXray);
    dom.exportJsonBtn.addEventListener('click', exportJson);
    dom.exportCsvBtn.addEventListener('click', exportCsv);
    dom.printBtn.addEventListener('click', () => window.print());
    dom.newFileBtn.addEventListener('click', () => dom.fileInput.click());

    // Cloud AI Settings Modal
    const refreshCloudBadge = () => {
      const on = AI.isCloudConfigured();
      dom.cloudBtnDot.style.background = on ? 'var(--real)' : 'var(--text-muted)';
      dom.cloudBtnText.textContent = on ? 'Cloud AI On' : 'Cloud AI';
    };
    refreshCloudBadge();

    dom.cloudConfigBtn.addEventListener('click', () => {
      const cfg = AI.getCloudConfig();
      dom.cfgProxyUrl.value = cfg.proxyUrl || '';
      dom.cfgApiUser.value = cfg.apiUser || '';
      dom.cfgApiSecret.value = cfg.apiSecret || '';
      dom.cloudModal.hidden = false;
    });
    dom.closeCloudModalBtn.addEventListener('click', () => { dom.cloudModal.hidden = true; });
    dom.cloudModal.addEventListener('click', (e) => { if (e.target === dom.cloudModal) dom.cloudModal.hidden = true; });
    dom.clearCloudBtn.addEventListener('click', () => {
      AI.setCloudConfig({ proxyUrl: '', apiUser: '', apiSecret: '' });
      dom.cloudModal.hidden = true;
      refreshCloudBadge();
      showToast('Switched to Local Dual-FP32 mode.');
    });
    dom.saveCloudBtn.addEventListener('click', () => {
      AI.setCloudConfig({
        proxyUrl: dom.cfgProxyUrl.value,
        apiUser: dom.cfgApiUser.value,
        apiSecret: dom.cfgApiSecret.value,
      });
      dom.cloudModal.hidden = true;
      refreshCloudBadge();
      if (AI.isCloudConfigured()) {
        showToast('Cloud AI enabled! Re-upload or drop a file to test.');
        if (state.lastFile) handleFile(state.lastFile);
      } else {
        showToast('Enter a Worker URL or Sightengine API keys.');
      }
    });

    // Restored Research Chart, References, Checklist & Evidence Log
    document.querySelectorAll('[data-paper-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-paper-tab]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.paperChartMode = btn.dataset.paperTab;
        renderPaperChart();
      });
    });

    if (dom.refsToggle) {
      dom.refsToggle.addEventListener('click', () => {
        const open = dom.refsList.classList.toggle('open');
        dom.refsToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
        dom.refsToggle.querySelector('.refs-arrow').textContent = open ? 'Hide' : 'Show all 9';
      });
    }

    const boxes = Array.from(document.querySelectorAll('.verify-check'));
    const updateChecklist = () => {
      const done = boxes.filter((b) => b.checked).length;
      const pct = Math.round((done / Math.max(1, boxes.length)) * 100);
      dom.checklistProgressFill.style.width = pct + '%';
      dom.checklistProgressText.textContent = `${done}/${boxes.length} checks completed`;
      boxes.forEach((b) => b.closest('.check-item').classList.toggle('checked', b.checked));
    };
    boxes.forEach((b) => b.addEventListener('change', updateChecklist));
    if (dom.resetChecklistBtn) {
      dom.resetChecklistBtn.addEventListener('click', () => {
        boxes.forEach((b) => { b.checked = false; });
        updateChecklist();
      });
    }
    updateChecklist();

    if (dom.copyEvidenceBtn) {
      dom.copyEvidenceBtn.addEventListener('click', async () => {
        const record = [
          'DEEPGUARD AI — SUSPECTED DEEPFAKE EVIDENCE LOG',
          `Recorded: ${new Date().toLocaleString()}`,
          `Platform: ${dom.evPlatform.value.trim() || '[Not specified]'}`,
          `Account / Sender: ${dom.evAccount.value.trim() || '[Not specified]'}`,
          `Original Link / URL: ${dom.evLink.value.trim() || '[Not specified]'}`,
          `Notes / Screenshots Saved: ${dom.evNotes.value.trim() || '[Add screenshot filenames & context]'}`,
        ].join('\n');
        try {
          await navigator.clipboard.writeText(record);
          showToast('Evidence log copied to clipboard.');
        } catch (_) {
          showToast('Copy failed — please copy manually.');
        }
      });
    }
  }

  function renderPaperChart() {
    if (!dom.paperChartBox) return;
    Charts.renderPaperChart(dom.paperChartBox, state.paperChartMode, dom.chartTooltip);
    dom.paperChartNote.textContent = state.paperChartMode === 'blocks'
      ? 'Exact paper finding (Sec. 4): block-pattern ratio rose from 1.00 on the original photo to 2.47 after very strong JPEG compression, with the face unchanged.'
      : 'Exact paper finding (Fig. 1): blurring an unchanged photo dropped sharpness from 860.6 to 10.9; resizing half-size & enlarging dropped it to 113.9. One face was detected in all five copies.';
  }

  document.addEventListener('DOMContentLoaded', () => {
    cacheDom();
    bindEvents();
    renderExampleIllustrations();
    renderPaperChart();
    warmupModel();
  });
})();
