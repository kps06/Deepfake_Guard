/* =====================================================================
   DeepGuard AI — Interactive SVG Chart Library (Zero External Deps)
   Renders:
     1. Paper Benchmark Bar Chart (Figure 1 sharpness & block-pattern ratio)
     2. Video Frame-by-Frame Multi-Metric Line Chart (up to 12 frames)
   ===================================================================== */

(function (global) {
  'use strict';

  const DeepGuard = global.DeepGuard = global.DeepGuard || {};

  // Exact values extracted from Figure 1 & Section 4 of the research paper
  const PAPER_SHARPNESS = [
    { label: 'Original', value: 860.6, note: 'Unmodified baseline photo — 1 face found', color: '#0d9488' },
    { label: 'JPEG 50', value: 754.7, note: 'Moderate compression — 1 face found', color: '#0284c7' },
    { label: 'JPEG 10', value: 553.1, note: 'Very strong compression — block ratio jumped to 2.47', color: '#f59e0b' },
    { label: 'Resized', value: 113.9, note: 'Halved & enlarged back — sharp drop in score', color: '#ea580c' },
    { label: 'Blurred', value: 10.9, note: 'Same unchanged face, blurred — triggers warning', color: '#dc2626' },
  ];

  const PAPER_BLOCKS = [
    { label: 'Original Photo', value: 1.00, note: 'Baseline 8×8 grid boundary ratio', color: '#0d9488' },
    { label: 'Strong JPEG Compression', value: 2.47, note: 'Unchanged face after very strong JPEG compression', color: '#f59e0b' },
  ];

  function createSVGEl(tag, attrs) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.keys(attrs || {}).forEach((k) => el.setAttribute(k, attrs[k]));
    return el;
  }

  function showTooltip(tooltip, html, evt) {
    if (!tooltip) return;
    tooltip.innerHTML = html;
    tooltip.style.display = 'block';
    const x = Math.min(window.innerWidth - 220, evt.clientX + 14);
    const y = Math.max(12, evt.clientY - 46);
    tooltip.style.left = x + 'px';
    tooltip.style.top = y + 'px';
  }

  function hideTooltip(tooltip) {
    if (tooltip) tooltip.style.display = 'none';
  }

  /** Render interactive bar chart for the Paper Benchmark (Figure 1 / Blocks). */
  function renderPaperChart(container, mode, tooltip) {
    if (!container) return;
    container.innerHTML = '';

    const data = mode === 'blocks' ? PAPER_BLOCKS : PAPER_SHARPNESS;
    const maxVal = mode === 'blocks' ? 3.0 : 1000;
    const unit = mode === 'blocks' ? '×' : '';
    const yTitle = mode === 'blocks' ? 'Block-Pattern Ratio' : 'Sharpness (Laplacian var.)';

    const W = 560;
    const H = 260;
    const pad = { top: 28, right: 24, bottom: 48, left: 58 };
    const cw = W - pad.left - pad.right;
    const ch = H - pad.top - pad.bottom;

    const svg = createSVGEl('svg', {
      viewBox: `0 0 ${W} ${H}`,
      width: '100%',
      height: '100%',
      role: 'img',
      'aria-label': yTitle + ' comparison chart',
    });

    // Horizontal grid lines
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const val = (maxVal / ticks) * i;
      const y = pad.top + ch - (val / maxVal) * ch;
      svg.appendChild(createSVGEl('line', {
        x1: pad.left, y1: y, x2: W - pad.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': '0.12', 'stroke-dasharray': i === 0 ? '' : '3 3',
      }));
      const txt = createSVGEl('text', {
        x: pad.left - 8, y: y + 4,
        'text-anchor': 'end',
        fill: 'currentColor', 'fill-opacity': '0.6',
        'font-size': '11', 'font-family': 'JetBrains Mono, monospace',
      });
      txt.textContent = mode === 'blocks' ? val.toFixed(1) : Math.round(val);
      svg.appendChild(txt);
    }

    // Y-axis caption
    const yLab = createSVGEl('text', {
      x: 15, y: pad.top + ch / 2,
      transform: `rotate(-90 15 ${pad.top + ch / 2})`,
      'text-anchor': 'middle',
      fill: 'currentColor', 'fill-opacity': '0.58',
      'font-size': '10.5', 'font-family': 'Inter, sans-serif',
    });
    yLab.textContent = yTitle;
    svg.appendChild(yLab);

    const slotW = cw / data.length;
    const barW = Math.min(82, slotW * 0.56);

    data.forEach((d, idx) => {
      const bh = (d.value / maxVal) * ch;
      const x = pad.left + idx * slotW + (slotW - barW) / 2;
      const y = pad.top + ch - bh;

      const rect = createSVGEl('rect', {
        x, y, width: barW, height: Math.max(2, bh),
        rx: 6, ry: 6,
        fill: d.color,
        style: 'cursor:pointer; transition:opacity 0.16s ease;',
      });

      rect.addEventListener('mouseenter', (e) => {
        rect.setAttribute('opacity', '0.84');
        showTooltip(tooltip, `<strong>${d.label}</strong>: ${d.value.toFixed(mode === 'blocks' ? 2 : 1)}${unit}<br><span style="color:#94a3b8">${d.note}</span>`, e);
      });
      rect.addEventListener('mousemove', (e) => {
        showTooltip(tooltip, `<strong>${d.label}</strong>: ${d.value.toFixed(mode === 'blocks' ? 2 : 1)}${unit}<br><span style="color:#94a3b8">${d.note}</span>`, e);
      });
      rect.addEventListener('mouseleave', () => {
        rect.setAttribute('opacity', '1');
        hideTooltip(tooltip);
      });
      svg.appendChild(rect);

      // Value label above bar
      const valTxt = createSVGEl('text', {
        x: x + barW / 2, y: y - 7,
        'text-anchor': 'middle',
        fill: 'currentColor',
        'font-size': '11.5', 'font-weight': '700',
        'font-family': 'JetBrains Mono, monospace',
      });
      valTxt.textContent = d.value.toFixed(mode === 'blocks' ? 2 : 1) + unit;
      svg.appendChild(valTxt);

      // Category label
      const catTxt = createSVGEl('text', {
        x: x + barW / 2, y: pad.top + ch + 22,
        'text-anchor': 'middle',
        fill: 'currentColor', 'fill-opacity': '0.78',
        'font-size': '11.5', 'font-family': 'Inter, sans-serif', 'font-weight': '500',
      });
      catTxt.textContent = d.label;
      svg.appendChild(catTxt);
    });

    container.appendChild(svg);
  }

  /** Render interactive multi-frame line chart for Video Analysis. */
  function renderVideoChart(container, frames, selectedIndex, onSelectFrame, tooltip) {
    if (!container || !frames || !frames.length) return;
    container.innerHTML = '';

    const W = 760;
    const H = 220;
    const pad = { top: 26, right: 56, bottom: 38, left: 54 };
    const cw = W - pad.left - pad.right;
    const ch = H - pad.top - pad.bottom;

    const maxSharp = Math.max(50, ...frames.map((f) => f.metrics.sharpness.variance)) * 1.15;
    const maxBlock = Math.max(1.8, ...frames.map((f) => f.metrics.blocks.ratio)) * 1.15;

    const xFor = (i) => frames.length === 1 ? pad.left + cw / 2 : pad.left + (i / (frames.length - 1)) * cw;
    const ySharp = (v) => pad.top + ch - (v / maxSharp) * ch;
    const yBlock = (v) => pad.top + ch - (v / maxBlock) * ch;

    const svg = createSVGEl('svg', {
      viewBox: `0 0 ${W} ${H}`,
      width: '100%',
      height: '100%',
      role: 'img',
      'aria-label': 'Video per-frame sharpness and compression trend chart',
    });

    // Grid
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ch / 4) * i;
      svg.appendChild(createSVGEl('line', {
        x1: pad.left, y1: y, x2: W - pad.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': '0.1', 'stroke-dasharray': i === 4 ? '' : '3 3',
      }));
      const lTxt = createSVGEl('text', {
        x: pad.left - 8, y: y + 4, 'text-anchor': 'end',
        fill: '#0d9488', 'font-size': '10', 'font-family': 'JetBrains Mono, monospace',
      });
      lTxt.textContent = Math.round(maxSharp * (1 - i / 4));
      svg.appendChild(lTxt);

      const rTxt = createSVGEl('text', {
        x: W - pad.right + 8, y: y + 4, 'text-anchor': 'start',
        fill: '#f59e0b', 'font-size': '10', 'font-family': 'JetBrains Mono, monospace',
      });
      rTxt.textContent = (maxBlock * (1 - i / 4)).toFixed(2) + '×';
      svg.appendChild(rTxt);
    }

    // Legend top
    const leg = createSVGEl('g', { transform: `translate(${pad.left}, 12)` });
    const l1 = createSVGEl('circle', { cx: 0, cy: 0, r: 4, fill: '#0d9488' });
    const t1 = createSVGEl('text', { x: 8, y: 4, fill: 'currentColor', 'font-size': '10.5', 'font-family': 'Inter, sans-serif' });
    t1.textContent = 'Sharpness (left axis)';
    const l2 = createSVGEl('circle', { cx: 148, cy: 0, r: 4, fill: '#f59e0b' });
    const t2 = createSVGEl('text', { x: 156, y: 4, fill: 'currentColor', 'font-size': '10.5', 'font-family': 'Inter, sans-serif' });
    t2.textContent = 'Block-Pattern Ratio (right axis)';
    leg.append(l1, t1, l2, t2);
    svg.appendChild(leg);

    // Polylines
    const sharpPts = frames.map((f, i) => `${xFor(i)},${ySharp(f.metrics.sharpness.variance)}`).join(' ');
    const blockPts = frames.map((f, i) => `${xFor(i)},${yBlock(f.metrics.blocks.ratio)}`).join(' ');

    svg.appendChild(createSVGEl('polyline', {
      points: sharpPts, fill: 'none', stroke: '#0d9488', 'stroke-width': '2.4', 'stroke-linejoin': 'round',
    }));
    svg.appendChild(createSVGEl('polyline', {
      points: blockPts, fill: 'none', stroke: '#f59e0b', 'stroke-width': '2', 'stroke-dasharray': '5 3', 'stroke-linejoin': 'round',
    }));

    // Points & X-axis labels
    frames.forEach((f, i) => {
      const x = xFor(i);
      const isSelected = i === selectedIndex;

      if (isSelected) {
        svg.appendChild(createSVGEl('line', {
          x1: x, y1: pad.top, x2: x, y2: pad.top + ch,
          stroke: '#0d9488', 'stroke-opacity': '0.35', 'stroke-width': '2',
        }));
      }

      const c1 = createSVGEl('circle', {
        cx: x, cy: ySharp(f.metrics.sharpness.variance), r: isSelected ? 6 : 4,
        fill: isSelected ? '#fff' : '#0d9488', stroke: '#0d9488', 'stroke-width': '2',
        style: 'cursor:pointer',
      });
      const c2 = createSVGEl('circle', {
        cx: x, cy: yBlock(f.metrics.blocks.ratio), r: isSelected ? 5 : 3.5,
        fill: '#f59e0b', stroke: '#fff', 'stroke-width': '1.2',
        style: 'cursor:pointer',
      });

      const tipHtml = `<strong>Frame #${f.index} (${f.timestamp}s)</strong><br>Sharpness: ${f.metrics.sharpness.variance}<br>Blocks: ${f.metrics.blocks.ratio}×<br>ELA Mean: ${f.metrics.ela.meanDiff}`;
      [c1, c2].forEach((node) => {
        node.addEventListener('mouseenter', (e) => showTooltip(tooltip, tipHtml, e));
        node.addEventListener('mousemove', (e) => showTooltip(tooltip, tipHtml, e));
        node.addEventListener('mouseleave', () => hideTooltip(tooltip));
        node.addEventListener('click', () => { if (onSelectFrame) onSelectFrame(i); });
      });

      svg.appendChild(c1);
      svg.appendChild(c2);

      const xLab = createSVGEl('text', {
        x, y: pad.top + ch + 18, 'text-anchor': 'middle',
        fill: isSelected ? '#0d9488' : 'currentColor',
        'fill-opacity': isSelected ? '1' : '0.62',
        'font-weight': isSelected ? '700' : '400',
        'font-size': '10.5', 'font-family': 'JetBrains Mono, monospace',
      });
      xLab.textContent = `F${f.index}`;
      svg.appendChild(xLab);
    });

    container.appendChild(svg);
  }

  DeepGuard.charts = {
    renderPaperChart,
    renderVideoChart,
    PAPER_SHARPNESS,
    PAPER_BLOCKS,
  };
})(window);
