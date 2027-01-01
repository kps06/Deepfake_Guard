/* =====================================================================
   DeepGuard AI — Main Application Controller (v18)
   Features:
     - Zero paper references, professional UI
     - Red & Black (dark) / Red & White (light) theme switcher
     - Image / Video mode buttons + Two-column Upload & Live Preview
     - Dedicated "Detect Deepfake / AI / Real" action button
     - Clean loading bar (no model names shown)
     - Multi-face detection & 10-frame uniform video sampling
     - Persistent Detection History (localStorage, per-user scoped)
     - Local Sign In / Create Account / Sign Out modal (SHA-256)
     - Smooth scroll-reveal animations (IntersectionObserver)
   ===================================================================== */

(function () {
  'use strict';

  const F = window.DeepGuard.forensics;
  const AI = window.DeepGuard.ai;
  const Charts = window.DeepGuard.charts;

  const MODEL_MODE = 'cf_smogy';
  const USERS_KEY = 'deepguard_users_v1';
  const SESSION_KEY = 'deepguard_session_v1';
  const HISTORY_PREFIX = 'deepguard_history_v1_';

  const state = {
    mediaMode: 'image',      // 'image' | 'video'
    pendingFile: null,
    pendingUrl: null,
    lastFile: null,
    mode: 'idle',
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
    maxVideoFrames: 16,
    authMode: 'signin',
    busy: false,
  };

  const $ = (id) => document.getElementById(id);
  const dom = {};

  function cacheDom() {
    [
      'mainNav', 'mobileMenuBtn', 'themeToggle',
      'modelStatusPill', 'modelStatusDot', 'modelStatusText',
      'authOpenBtn', 'userMenuBtn', 'userNameLabel',
      'loginModal', 'closeLoginModalBtn', 'authModalTitle', 'tabSignIn', 'tabSignUp',
      'authForm', 'authNameField', 'authName', 'authEmail', 'authPassword', 'authMsg', 'authSubmitBtn',
      'authSignedInBox', 'signedInEmail', 'signOutBtn',
      'modeImageBtn', 'modeVideoBtn',
      'uploadTitle', 'uploadTag', 'dropzone', 'fileInput', 'dropzoneHeading', 'formatChips',
      'selectedFileBar', 'selectedFileName', 'clearFileBtn',
      'previewTitle', 'previewDims', 'previewStage', 'previewEmpty', 'imagePreviewEl', 'videoPreviewEl',
      'detectBtn',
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
      'historyGrid', 'historySubtitle', 'clearHistoryBtn',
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

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[ch]));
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
    if (!msg) { dom.errorBanner.classList.remove('active'); return; }
    dom.errorText.textContent = msg;
    dom.errorBanner.classList.add('active');
  }

  /* ---------------------- Theme (Red/Black ↔ Red/White) ---------------------- */
  function initTheme() {
    const saved = localStorage.getItem('deepguard_theme_v2') || 'dark';
    document.documentElement.setAttribute('data-theme', saved);
    dom.themeToggle.addEventListener('click', () => {
      const cur = document.documentElement.getAttribute('data-theme');
      const next = cur === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      localStorage.setItem('deepguard_theme_v2', next);
      showToast(next === 'light' ? 'Switched to Red & White theme' : 'Switched to Red & Black theme');
      if (state.videoResult) renderVideoChart();
    });
  }

  /* ---------------------- Scroll Reveal Animations ---------------------- */
  function initScrollAnimations() {
    const items = document.querySelectorAll('.reveal');
    if (!('IntersectionObserver' in window)) {
      items.forEach((el) => el.classList.add('in-view'));
      return;
    }
    const obs = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add('in-view');
          obs.unobserve(e.target);
        }
      });
    }, { threshold: 0.12 });
    items.forEach((el) => obs.observe(el));
  }

  /* ---------------------- Local Auth (Sign In / Sign Up) ---------------------- */
  async function sha256(str) {
    const enc = new TextEncoder().encode(str);
    const buf = await crypto.subtle.digest('SHA-256', enc);
    return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, '0')).join('');
  }

  function getUsers() {
    try { return JSON.parse(localStorage.getItem(USERS_KEY) || '{}'); } catch (_) { return {}; }
  }
  function getSession() {
    try { return JSON.parse(localStorage.getItem(SESSION_KEY) || 'null'); } catch (_) { return null; }
  }

  function refreshAuthUI() {
    const sess = getSession();
    if (sess && sess.email) {
      dom.authOpenBtn.style.display = 'none';
      dom.userMenuBtn.style.display = 'inline-flex';
      dom.userNameLabel.textContent = sess.name || sess.email.split('@')[0];
      dom.historySubtitle.textContent = `Showing scan history for ${sess.email}.`;
    } else {
      dom.authOpenBtn.style.display = 'inline-flex';
      dom.userMenuBtn.style.display = 'none';
      dom.historySubtitle.textContent = 'Recent scanned images and videos saved locally in your browser.';
    }
    renderHistory();
  }

  function openAuthModal() {
    const sess = getSession();
    dom.authMsg.textContent = '';
    if (sess && sess.email) {
      dom.authForm.style.display = 'none';
      dom.authSignedInBox.style.display = 'block';
      dom.signedInEmail.textContent = sess.email;
      document.querySelector('.auth-tabs').style.display = 'none';
    } else {
      dom.authForm.style.display = 'block';
      dom.authSignedInBox.style.display = 'none';
      document.querySelector('.auth-tabs').style.display = 'grid';
      setAuthTab(state.authMode);
    }
    dom.loginModal.hidden = false;
  }

  function setAuthTab(mode) {
    state.authMode = mode;
    dom.tabSignIn.classList.toggle('active', mode === 'signin');
    dom.tabSignUp.classList.toggle('active', mode === 'signup');
    dom.authNameField.style.display = mode === 'signup' ? 'flex' : 'none';
    dom.authSubmitBtn.textContent = mode === 'signup' ? 'Create Account' : 'Sign In';
    dom.authMsg.textContent = '';
  }

  function initAuth() {
    dom.authOpenBtn.addEventListener('click', () => { state.authMode = 'signin'; openAuthModal(); });
    dom.userMenuBtn.addEventListener('click', openAuthModal);
    dom.closeLoginModalBtn.addEventListener('click', () => { dom.loginModal.hidden = true; });
    dom.loginModal.addEventListener('click', (e) => { if (e.target === dom.loginModal) dom.loginModal.hidden = true; });
    dom.tabSignIn.addEventListener('click', () => setAuthTab('signin'));
    dom.tabSignUp.addEventListener('click', () => setAuthTab('signup'));

    dom.authForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const email = dom.authEmail.value.trim().toLowerCase();
      const password = dom.authPassword.value;
      const name = dom.authName.value.trim();

      if (password.length < 6) {
        dom.authMsg.textContent = 'Password must be at least 6 characters.';
        return;
      }
      const users = getUsers();
      const hash = await sha256(password);

      if (state.authMode === 'signup') {
        if (users[email]) {
          dom.authMsg.textContent = 'An account with this email already exists.';
          return;
        }
        users[email] = { name: name || email.split('@')[0], hash };
        localStorage.setItem(USERS_KEY, JSON.stringify(users));
        localStorage.setItem(SESSION_KEY, JSON.stringify({ email, name: users[email].name }));
        dom.loginModal.hidden = true;
        refreshAuthUI();
        showToast('Account created and signed in!');
      } else {
        if (!users[email] || users[email].hash !== hash) {
          dom.authMsg.textContent = 'Invalid email or password.';
          return;
        }
        localStorage.setItem(SESSION_KEY, JSON.stringify({ email, name: users[email].name }));
        dom.loginModal.hidden = true;
        refreshAuthUI();
        showToast(`Welcome back, ${users[email].name}!`);
      }
      dom.authPassword.value = '';
    });

    dom.signOutBtn.addEventListener('click', () => {
      localStorage.removeItem(SESSION_KEY);
      dom.loginModal.hidden = true;
      refreshAuthUI();
      showToast('Signed out.');
    });

    refreshAuthUI();
  }

  /* ---------------------- Detection History (localStorage) ---------------------- */
  function historyKey() {
    const sess = getSession();
    return HISTORY_PREFIX + (sess && sess.email ? sess.email : 'guest');
  }

  function loadHistory() {
    try { return JSON.parse(localStorage.getItem(historyKey()) || '[]'); } catch (_) { return []; }
  }

  function makeThumbDataUrl(canvas) {
    try {
      const tw = 240;
      const th = Math.max(120, Math.round((tw * canvas.height) / Math.max(1, canvas.width)));
      const t = document.createElement('canvas');
      t.width = tw; t.height = th;
      t.getContext('2d').drawImage(canvas, 0, 0, tw, th);
      return t.toDataURL('image/jpeg', 0.65);
    } catch (_) {
      return '';
    }
  }

  function saveToHistory(entry) {
    const list = loadHistory();
    list.unshift(entry);
    const trimmed = list.slice(0, 18); // Keep latest 18 scans
    try {
      localStorage.setItem(historyKey(), JSON.stringify(trimmed));
    } catch (_) {
      // Storage full: drop oldest thumbnails
      localStorage.setItem(historyKey(), JSON.stringify(trimmed.slice(0, 8)));
    }
    renderHistory();
  }

  function renderHistory() {
    const list = loadHistory();
    if (!list.length) {
      dom.historyGrid.innerHTML = '<div class="history-empty">No scans yet. Upload an image or video above and click <strong>Detect</strong> to build your history.</div>';
      return;
    }
    dom.historyGrid.innerHTML = list.map((item) => `
      <div class="history-card">
        <div class="history-thumb">
          ${item.thumb ? `<img src="${item.thumb}" alt="${escapeHtml(item.name)}" />` : ''}
          <span class="history-type">${escapeHtml(item.type)}</span>
        </div>
        <div class="history-body">
          <div class="history-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
          <div class="history-meta">
            <span class="v-pill ${item.key}">${escapeHtml(item.label)} · ${item.confidence}%</span>
            <span class="mono">${escapeHtml(item.time)}</span>
          </div>
        </div>
      </div>
    `).join('');
  }

  /* ---------------------- Image / Video Mode Switcher ---------------------- */
  function setMediaMode(nextMode) {
    state.mediaMode = nextMode;
    const isImg = nextMode === 'image';
    dom.modeImageBtn.classList.toggle('active', isImg);
    dom.modeImageBtn.setAttribute('aria-selected', isImg ? 'true' : 'false');
    dom.modeVideoBtn.classList.toggle('active', !isImg);
    dom.modeVideoBtn.setAttribute('aria-selected', !isImg ? 'true' : 'false');

    dom.uploadTitle.textContent = isImg ? 'Upload Image' : 'Upload Video';
    dom.uploadTag.textContent = isImg ? 'IMAGE MODE' : 'VIDEO MODE';
    dom.dropzoneHeading.textContent = isImg
      ? 'Drop your image here, or click to browse'
      : 'Drop your video here, or click to browse';
    dom.fileInput.accept = isImg ? 'image/*' : 'video/*';
    dom.formatChips.innerHTML = isImg
      ? '<span class="chip">JPG</span><span class="chip">JPEG</span><span class="chip">PNG</span><span class="chip">WebP</span><span class="chip">BMP</span>'
      : '<span class="chip">MP4</span><span class="chip">WebM</span><span class="chip">MOV</span><span class="chip">M4V</span>';

    clearPendingFile();
  }

  function clearPendingFile() {
    if (state.pendingUrl) {
      URL.revokeObjectURL(state.pendingUrl);
      state.pendingUrl = null;
    }
    state.pendingFile = null;
    dom.selectedFileBar.classList.remove('active');
    dom.imagePreviewEl.style.display = 'none';
    dom.videoPreviewEl.style.display = 'none';
    dom.videoPreviewEl.pause();
    dom.videoPreviewEl.removeAttribute('src');
    dom.previewEmpty.style.display = 'block';
    dom.previewDims.textContent = 'WAITING';
    dom.detectBtn.disabled = true;
  }

  function stageSelectedFile(file) {
    if (!file) return;
    const isVideoFile = file.type.startsWith('video/') || /\.(mp4|webm|mov|ogg|m4v)$/i.test(file.name);
    const isImageFile = file.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp|gif)$/i.test(file.name);

    if (!isVideoFile && !isImageFile) {
      showToast('Please select a valid image or video file.');
      return;
    }

    // Auto-switch mode tab if user drops the opposite media type
    if (isVideoFile && state.mediaMode !== 'video') setMediaMode('video');
    if (isImageFile && state.mediaMode !== 'image') setMediaMode('image');

    clearPendingFile();
    dom.resultsWorkspace.classList.remove('active');
    state.pendingFile = file;
    const url = URL.createObjectURL(file);
    state.pendingUrl = url;

    dom.selectedFileName.textContent = `${file.name} (${F.formatBytes(file.size)})`;
    dom.selectedFileBar.classList.add('active');
    dom.previewEmpty.style.display = 'none';
    dom.detectBtn.disabled = false;
    showError('');

    if (isImageFile) {
      dom.imagePreviewEl.src = url;
      dom.imagePreviewEl.style.display = 'block';
      dom.imagePreviewEl.onload = () => {
        dom.previewDims.textContent = `${dom.imagePreviewEl.naturalWidth}×${dom.imagePreviewEl.naturalHeight} px`;
      };
    } else {
      dom.videoPreviewEl.src = url;
      dom.videoPreviewEl.style.display = 'block';
      dom.videoPreviewEl.onloadedmetadata = () => {
        const d = isFinite(dom.videoPreviewEl.duration) ? dom.videoPreviewEl.duration.toFixed(1) + 's' : '';
        dom.previewDims.textContent = `${dom.videoPreviewEl.videoWidth}×${dom.videoPreviewEl.videoHeight} ${d}`;
      };
    }
  }

  /* ---------------------- Engine Warm-Up ---------------------- */
  async function warmupModel() {
    showError('');
    if (AI.isLoaded(MODEL_MODE)) {
      setStatus('ready', 'Engine Ready');
      setProgress(null);
      return true;
    }
    setStatus('loading', 'Loading…');
    try {
      await AI.loadModel(MODEL_MODE, (info) => {
        if (info.phase === 'download' || info.phase === 'init') {
          setProgress(info.pct || 0.05, info.text);
        }
      });
      setStatus('ready', 'Engine Ready');
      setProgress(null);
      return true;
    } catch (err) {
      setStatus('error', 'Load Failed');
      setProgress(null);
      showError(`Could not load detection engine (${err.message}). Check internet connection and click Retry.`);
      return false;
    }
  }

  /* ---------------------- Verdict Banner & Forensics ---------------------- */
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

  /* ---------------------- X-ray Viewport ---------------------- */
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
      const f = document.createElement('div'); f.className = 'stage-frame';
      const target = state.viewMode === 'original' ? orig : state.viewMode === 'heat' ? heat : raw;
      const lbl = state.viewMode === 'original' ? 'Original' : state.viewMode === 'heat' ? 'X-ray Heatmap' : 'X-ray Raw';
      f.append(target, makeLabel(lbl, 'left'));
      c.appendChild(f);
      return;
    }

    if (state.viewMode === 'sbs') {
      const wrap = document.createElement('div'); wrap.className = 'side-by-side-wrap';
      const p1 = document.createElement('div'); p1.className = 'sbs-pane'; p1.append(orig, makeLabel('Original', 'left'));
      const p2 = document.createElement('div'); p2.className = 'sbs-pane'; p2.append(heat, makeLabel('X-ray (ELA)', 'left'));
      wrap.append(p1, p2);
      c.appendChild(wrap);
      return;
    }

    const frame = document.createElement('div'); frame.className = 'stage-frame split-container';
    frame.appendChild(heat);
    const overlay = document.createElement('div'); overlay.className = 'split-overlay'; overlay.style.width = state.splitPct + '%';
    overlay.appendChild(orig);
    const divider = document.createElement('div'); divider.className = 'split-divider'; divider.style.left = state.splitPct + '%';
    const handle = document.createElement('div'); handle.className = 'split-handle'; handle.innerHTML = '&#x21C4;';
    divider.appendChild(handle);
    frame.append(overlay, divider, makeLabel('Original', 'left'), makeLabel('X-ray (ELA)', 'right'));
    c.appendChild(frame);

    requestAnimationFrame(() => {
      const rect = heat.getBoundingClientRect();
      if (rect.width > 0) { orig.style.width = rect.width + 'px'; orig.style.height = rect.height + 'px'; }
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

  /* ---------------------- Run Detection (Image / Video) ---------------------- */
  async function runDetectionOnFile(file) {
    if (!file || state.busy) return;
    state.lastFile = file;
    showError('');
    if (file.type.startsWith('video/') || /\.(mp4|webm|mov|ogg|m4v)$/i.test(file.name)) {
      await analyzeVideoFile(file);
    } else {
      await analyzeImageFile(file);
    }
  }

  async function analyzeImageFile(file) {
    state.busy = true;
    state.mode = 'image';
    state.videoResult = null;
    state.fileName = file.name;
    dom.detectBtn.disabled = true;
    dom.videoPanel.classList.remove('active');
    dom.exportCsvBtn.style.display = 'none';

    const url = URL.createObjectURL(file);
    try {
      setProgress(0.05, 'Decoding image locally…');
      const img = await F.loadImageFromURL(url);
      if (typeof img.decode === 'function') { try { await img.decode(); } catch (_) {} }
      const work = F.createWorkingCanvas(img, img.naturalWidth, img.naturalHeight, 960);
      state.sourceCanvas = work.canvas;
      state.activeCanvas = work.canvas;

      const meta = await F.inspectMetadata(file, work.naturalWidth, work.naturalHeight);
      state.meta = meta;

      const ready = await warmupModel();
      if (!ready) return;

      setProgress(0.12, 'Scanning image & X-ray…');
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 16)));
      const forensics = await F.analyzeCanvas(work.canvas, { elaQuality: state.elaQuality, elaGain: state.elaGain }, meta);
      state.activeForensics = forensics;
      const verdict = await AI.classifyCanvas(img, MODEL_MODE, (p) => setProgress(p.pct, p.text), forensics);
      state.activeVerdict = verdict;

      dom.resultsWorkspace.classList.add('active');
      renderVerdict(verdict, 'DIRECT VERDICT', `${file.name} • ${work.naturalWidth}×${work.naturalHeight} px • ${F.formatBytes(file.size)}`);
      renderViewport();
      renderForensics();
      saveToHistory({
        name: file.name, type: 'IMAGE', key: verdict.key, label: verdict.label,
        confidence: verdict.confidence, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        thumb: makeThumbDataUrl(work.canvas),
      });
      setProgress(null);
      dom.resultsWorkspace.scrollIntoView({ behavior: 'smooth', block: 'start' });
      showToast(`Verdict: ${verdict.label} (${verdict.confidence}%)`);
    } catch (err) {
      setProgress(null);
      showError(`Analysis failed: ${err.message}`);
    } finally {
      URL.revokeObjectURL(url);
      state.busy = false;
      dom.detectBtn.disabled = !state.pendingFile;
    }
  }

  async function analyzeVideoFile(file) {
    state.busy = true;
    state.mode = 'video';
    state.fileName = file.name;
    dom.detectBtn.disabled = true;
    showError('');

    const ready = await warmupModel();
    if (!ready) { state.busy = false; dom.detectBtn.disabled = !state.pendingFile; return; }

    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.muted = true; video.playsInline = true; video.preload = 'auto'; video.src = url;

    try {
      await new Promise((resolve, reject) => {
        video.onloadedmetadata = resolve;
        video.onerror = () => reject(new Error('Could not decode video. Try MP4 (H.264) or WebM.'));
      });

      const duration = isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
      const count = duration < 1 ? Math.min(4, state.maxVideoFrames) : state.maxVideoFrames;
      const meta = await F.inspectMetadata(file, video.videoWidth, video.videoHeight);
      state.meta = meta;

      const frames = [];
      const microPairs = [];
      const seekTo = (sec) => new Promise((resolve) => {
        const onSeeked = () => { cleanup(); resolve(); };
        const timer = setTimeout(() => { cleanup(); resolve(); }, 4000);
        function cleanup() { clearTimeout(timer); video.removeEventListener('seeked', onSeeked); }
        video.addEventListener('seeked', onSeeked);
        video.currentTime = sec;
      });

      for (let i = 0; i < count; i++) {
        const t = Math.min(Math.max(0, duration * ((i + 0.5) / count)), Math.max(0, duration - 0.05));
        setProgress(i / (count + 1), `Analyzing video frame ${i + 1} of ${count}…`);

        await seekTo(t);
        const work = F.createWorkingCanvas(video, video.videoWidth, video.videoHeight, 768);
        const forensics = await F.analyzeCanvas(work.canvas, { elaQuality: state.elaQuality, elaGain: state.elaGain }, meta);
        forensics.isVideoFrame = true;
        const verdict = await AI.classifyCanvas(
          work.canvas,
          MODEL_MODE,
          (p) => setProgress((i + (p.pct || 0)) / (count + 1), `Analyzing video frame ${i + 1} of ${count}…`),
          forensics
        );
        forensics.verdict = verdict;

        if (i % 2 === 0 && t + 0.25 < duration - 0.05 && microPairs.length < 3) {
          await seekTo(t + 0.25);
          const pairWork = F.createWorkingCanvas(video, video.videoWidth, video.videoHeight, 640);
          microPairs.push({ a: work.canvas, b: pairWork.canvas });
        }

        const thumb = document.createElement('canvas');
        thumb.width = 224; thumb.height = Math.round((224 * work.height) / work.width);
        thumb.getContext('2d').drawImage(work.canvas, 0, 0, thumb.width, thumb.height);

        frames.push({ index: i + 1, timestamp: Number(t.toFixed(2)), canvas: work.canvas, thumbUrl: thumb.toDataURL('image/jpeg', 0.72), metrics: forensics, verdict });
      }

      let temporal = null;
      if (window.DeepGuard.videoModel) {
        setProgress(0.92, 'Checking multi-face temporal consistency…');
        temporal = await window.DeepGuard.videoModel.analyzeVideoTemporal(frames, microPairs);
      }

      const counts = { real: 0, deepfake: 0, ai: 0 };
      frames.forEach((f) => { counts[f.verdict.key]++; });
      const n = frames.length;

      const ranked = frames.slice().sort((a, b) => (b.verdict.probs.deepfake + b.verdict.probs.ai) - (a.verdict.probs.deepfake + a.verdict.probs.ai));
      const topK = ranked.slice(0, Math.max(1, Math.ceil(frames.length / 2)));

      let sumD = 0, sumA = 0;
      topK.forEach((f) => { sumD += f.verdict.probs.deepfake; sumA += f.verdict.probs.ai; });
      const kLen = topK.length;
      const frameFakeAvg = (sumD + sumA) / kLen / 100;
      const tFake = temporal ? temporal.temporalFakeProb : 0;

      const combinedFake = Math.min(0.99, temporal ? (tFake >= 0.52 ? Math.max(frameFakeAvg, tFake) : Math.max(frameFakeAvg, 0.55 * frameFakeAvg + 0.45 * tFake)) : frameFakeAvg);
      const pR = Math.round((1 - combinedFake) * 100);
      const totalFakePct = 100 - pR;

      // Keep overall DEEPFAKE vs AI-GENERATED consistent with the per-frame verdicts.
      // Only bias toward DEEPFAKE when frame votes aren't clearly AI-GENERATED.
      const hasAnyFace = frames.some((f) => f.metrics && f.metrics.faces && f.metrics.faces.count > 0);
      let deepShare = (sumD + sumA) > 0 ? sumD / (sumD + sumA) : 0.5;
      if (counts.ai > counts.deepfake && sumA > sumD) {
        // Frames clearly voted AI-GENERATED — preserve that verdict!
        deepShare = Math.min(deepShare, 0.32);
      } else if (hasAnyFace && counts.deepfake >= counts.ai && temporal && (temporal.eyeAsymSwing >= 12 || temporal.geomVariance >= 0.08)) {
        deepShare = Math.max(deepShare, 0.68);
      }
      const pD = Math.round(totalFakePct * deepShare);
      const pA = Math.max(0, totalFakePct - pD);

      let key = 'real', label = 'REAL', confidence = pR;
      let summary = `Across ${n} frames and multi-face landmark tracking, ${counts.real} scored Real.`;

      const fakeFrames = counts.deepfake + counts.ai;
      if (fakeFrames >= Math.max(2, Math.ceil(n * 0.3)) || totalFakePct >= 46 || tFake >= 0.54) {
        if (pD >= pA) {
          key = 'deepfake'; label = 'DEEPFAKE'; confidence = Math.max(pD, totalFakePct);
          summary = `Flagged manipulation across ${n} frames (${totalFakePct}% synthetic/manipulated) — consistent with a deepfake video.`;
        } else {
          key = 'ai'; label = 'AI-GENERATED'; confidence = Math.max(pA, totalFakePct);
          summary = `Flagged synthetic generation across ${n} frames (${totalFakePct}% synthetic) — consistent with an AI-generated video.`;
        }
      }

      const details = [
        { model: `Per-Frame Spatial Avg (${n} frames)`, probs: { real: Math.round((1 - frameFakeAvg) * 100), deepfake: Math.round(sumD / kLen), ai: Math.round(sumA / kLen) }, note: `Frame votes — ${counts.real} Real · ${counts.deepfake} Deepfake · ${counts.ai} AI-Generated` },
      ];
      if (temporal) {
        details.push({ model: 'Temporal Multi-Face Tracking', probs: { real: Math.round((1 - tFake) * 100), deepfake: Math.round(tFake * 50), ai: Math.round(tFake * 50) }, note: temporal.notes.join(' · ') });
      }

      const overallVerdict = { key, label, confidence, summary, probs: { real: pR, deepfake: pD, ai: pA }, engine: 'Local Multi-Face Video Engine', isNeural: true, details };

      state.videoResult = { duration: Number(duration.toFixed(2)), width: video.videoWidth, height: video.videoHeight, frames, counts, overallVerdict };
      state.activeVerdict = overallVerdict;

      dom.videoPanel.classList.add('active');
      dom.exportCsvBtn.style.display = 'inline-flex';
      dom.resultsWorkspace.classList.add('active');
      renderVerdict(overallVerdict, `OVERALL VIDEO VERDICT (${n} FRAMES)`, `${file.name} • ${video.videoWidth}×${video.videoHeight} px • ${duration.toFixed(1)}s`);
      dom.videoSummary.textContent = `${counts.real} Real · ${counts.deepfake} Deepfake · ${counts.ai} AI-Generated — click any frame to inspect its X-ray.`;
      selectVideoFrame(0);
      saveToHistory({
        name: file.name, type: 'VIDEO', key, label, confidence,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        thumb: frames[0] ? frames[0].thumbUrl : '',
      });
      setProgress(null);
      dom.resultsWorkspace.scrollIntoView({ behavior: 'smooth', block: 'start' });
      showToast(`Video verdict: ${label} (${confidence}%)`);
    } catch (err) {
      setProgress(null);
      showError(`Video analysis failed: ${err.message}`);
    } finally {
      URL.revokeObjectURL(url);
      state.busy = false;
      dom.detectBtn.disabled = !state.pendingFile;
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
      btn.innerHTML = `<img src="${f.thumbUrl}" alt="Frame ${f.index}" /><div class="frame-thumb-meta"><strong>F${f.index}</strong><span class="v-pill ${v.key}">${v.key === 'ai' ? 'AI' : v.key}</span></div>`;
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

  function bindEvents() {
    dom.mobileMenuBtn.addEventListener('click', () => dom.mainNav.classList.toggle('open'));
    document.querySelectorAll('.nav-link').forEach((l) => l.addEventListener('click', () => dom.mainNav.classList.remove('open')));

    dom.modeImageBtn.addEventListener('click', () => setMediaMode('image'));
    dom.modeVideoBtn.addEventListener('click', () => setMediaMode('video'));

    dom.dropzone.addEventListener('click', () => dom.fileInput.click());
    dom.fileInput.addEventListener('change', (e) => { if (e.target.files[0]) stageSelectedFile(e.target.files[0]); e.target.value = ''; });
    ['dragenter', 'dragover'].forEach((ev) => dom.dropzone.addEventListener(ev, (e) => { e.preventDefault(); dom.dropzone.classList.add('drag-over'); }));
    ['dragleave', 'drop'].forEach((ev) => dom.dropzone.addEventListener(ev, (e) => { e.preventDefault(); dom.dropzone.classList.remove('drag-over'); }));
    dom.dropzone.addEventListener('drop', (e) => { if (e.dataTransfer.files[0]) stageSelectedFile(e.dataTransfer.files[0]); });

    dom.clearFileBtn.addEventListener('click', clearPendingFile);
    dom.detectBtn.addEventListener('click', () => {
      if (state.pendingFile) runDetectionOnFile(state.pendingFile);
    });
    dom.retryModelBtn.addEventListener('click', async () => {
      await warmupModel();
      if (state.pendingFile) runDetectionOnFile(state.pendingFile);
    });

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
      if (state.lastFile && state.mode === 'video') runDetectionOnFile(state.lastFile);
    });
    document.querySelectorAll('#videoTable th[data-sort]').forEach((th) => {
      th.addEventListener('click', () => {
        const k = th.dataset.sort;
        if (state.videoSortKey === k) state.videoSortAsc = !state.videoSortAsc;
        else { state.videoSortKey = k; state.videoSortAsc = true; }
        renderVideoTable();
      });
    });

    dom.downloadXrayBtn.addEventListener('click', () => {
      if (!state.activeForensics) return;
      const c = state.viewMode === 'raw' ? state.activeForensics.ela.rawCanvas : state.activeForensics.ela.heatCanvas;
      c.toBlob((b) => { if (b) downloadBlob(b, `deepguard_xray_${(state.fileName || 'media').replace(/\.[^.]+$/, '')}.png`); }, 'image/png');
    });
    dom.exportJsonBtn.addEventListener('click', () => {
      if (!state.activeVerdict) return;
      const payload = { tool: 'DeepGuard AI', generatedAt: new Date().toISOString(), file: state.meta, verdict: state.activeVerdict };
      downloadBlob(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }), `deepguard_report_${(state.fileName || 'media').replace(/\.[^.]+$/, '')}.json`);
      showToast('Exported JSON report.');
    });
    dom.exportCsvBtn.addEventListener('click', () => {
      if (!state.videoResult) return;
      const rows = [['Frame', 'Time_Sec', 'Verdict', 'Confidence_Pct', 'Real_Pct', 'Deepfake_Pct', 'AI_Pct', 'Sharpness'].join(',')];
      state.videoResult.frames.forEach((f) => {
        const v = f.verdict;
        rows.push([f.index, f.timestamp, v.label, v.confidence, v.probs.real, v.probs.deepfake, v.probs.ai, f.metrics.sharpness.variance].join(','));
      });
      downloadBlob(new Blob([rows.join('\n')], { type: 'text/csv' }), `deepguard_frames_${(state.fileName || 'video').replace(/\.[^.]+$/, '')}.csv`);
      showToast('Exported video CSV.');
    });
    dom.printBtn.addEventListener('click', () => window.print());
    dom.newFileBtn.addEventListener('click', () => {
      clearPendingFile();
      dom.resultsWorkspace.classList.remove('active');
      document.getElementById('detector').scrollIntoView({ behavior: 'smooth' });
    });

    dom.clearHistoryBtn.addEventListener('click', () => {
      localStorage.removeItem(historyKey());
      renderHistory();
      showToast('Detection history cleared.');
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    cacheDom();
    initTheme();
    initScrollAnimations();
    initAuth();
    bindEvents();
    warmupModel();
  });
})();
