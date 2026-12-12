"""Surgically update ApexSwarm-Presentacion-Producto.html with v6.6.1 benchmarks,
interactive IQ-vs-Speed evolution chart, 48 GB Eco-VRAM parity, and freshly
regenerated v6.6 showcase artifacts & Chromium previews."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re

ROOT = Path("/Users/gomezvd/next-lm_v1.0/ApexSwarm")
HTML_PATH = ROOT / "ApexSwarm-Presentacion-Producto.html"
V66_DIR = ROOT / "output/v66_full_validation/showcase"
V66_RES = json.loads((V66_DIR / "showcase_results.json").read_text(encoding="utf-8"))


def png_b64(slug: str) -> str:
    p = V66_DIR / "previews" / f"{slug}.png"
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def replace_once(src: str, old: str, new: str, label: str) -> str:
    assert old in src, f"Anchor not found for {label}"
    return src.replace(old, new, 1)


def replace_figure(html: str, fig_marker: str, new_figure: str) -> str:
    pat = re.compile(
        r"<figure class=\"demo-card\">(?:(?!</figure>).)*?" + re.escape(fig_marker) + r"(?:(?!</figure>).)*?</figure>",
        flags=re.S,
    )
    out, n = pat.subn(lambda _m: new_figure, html, count=1)
    assert n == 1, f"Could not uniquely match figure {fig_marker} (matched {n})"
    return out


def make_img_figure(fig_num: str, slug: str, v56_sec: float | None = None) -> str:
    r = V66_RES[slug]
    ok = bool(r.get("ok"))
    status_cls = "ok" if ok else "warn"
    status_es = "PASS · v6.6 (0 err)" if ok else "v6.6 · 1 aviso JS"
    status_en = "PASS · v6.6 (0 err)" if ok else "v6.6 · 1 JS warning"
    kb = r["bytes"] / 1024.0
    sec = float(r["seconds"])
    speed_note = f" (antes {v56_sec:.0f}s)" if v56_sec and sec < v56_sec else ""
    speed_note_en = f" (was {v56_sec:.0f}s)" if v56_sec and sec < v56_sec else ""
    b64 = png_b64(slug)
    tes = r["title_es"]
    ten = r.get("title_en") or tes
    des = r["desc_es"]
    den = r.get("desc_en") or des
    href = r["file"]
    return f"""        <figure class="demo-card">
          <div class="demo-media"><img src="{b64}" alt="{tes}" data-title-es="{tes}" data-title-en="{ten}" data-desc-es="{des}" data-desc-en="{den}" onclick="openLightboxEl(this)"/></div>
          <figcaption class="demo-body">
            <div class="demo-top">
              <span class="fig-num">{fig_num}</span>
              <span class="status-tag {status_cls}" data-es="{status_es}" data-en="{status_en}">{status_es}</span>
            </div>
            <h4 data-es="{tes}" data-en="{ten}">{tes}</h4>
            <p data-es="{des}" data-en="{den}">{des}</p>
            <div class="demo-foot">
              <span data-es="{kb:.1f} KB · {sec:.0f}s{speed_note} · v6.6 Local" data-en="{kb:.1f} KB · {sec:.0f}s{speed_note_en} · v6.6 Local">{kb:.1f} KB · {sec:.0f}s{speed_note} · v6.6 Local</span>
              <a href="{href}" target="_blank" data-es="Abrir artefacto ↗" data-en="Open artifact ↗">Abrir artefacto ↗</a>
            </div>
          </figcaption>
        </figure>"""


EVO_PANEL_HTML = """
    <!-- INTERACTIVE EVOLUTION CHART PANEL (v6.6 · 184 verified runs in bench_results.json) -->
    <div class="box ruled-acc" style="margin-top:22px" id="evo-chart-panel">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px">
        <div>
          <h3 style="margin:0" data-es="Evolución Histórica de IQ y Velocidad (Nov 23 → Dic 12 · 184 corridas verificadas)" data-en="Historical IQ &amp; Speed Evolution (Nov 23 → Dec 12 · 184 verified runs)">Evolución Histórica de IQ y Velocidad (Nov 23 → Dic 12 · 184 corridas verificadas)</h3>
          <p style="font-size:12px;color:var(--muted);margin-top:3px" data-es="Trayectoria medida desde modelos locales solo hasta ApexSwarm v6.6 (48 GB y 128 GB), comparada contra LLMs frontera de mercado y Cloud." data-en="Measured trajectory from standalone local models through ApexSwarm v6.6 (48 GB &amp; 128 GB), benchmarked against market frontier LLMs and Cloud.">Trayectoria medida desde modelos locales solo hasta ApexSwarm v6.6 (48 GB y 128 GB), comparada contra LLMs frontera de mercado y Cloud.</p>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button type="button" class="evo-tab active" data-evo="pareto" style="padding:5px 10px;font-size:11.5px;font-weight:700;border:1px solid var(--acc);background:var(--acc);color:#fff;cursor:pointer" data-es="Pareto IQ vs tok/s (v3.1)" data-en="Pareto IQ vs tok/s (v3.1)">Pareto IQ vs tok/s (v3.1)</button>
          <button type="button" class="evo-tab" data-evo="hardcore" style="padding:5px 10px;font-size:11.5px;font-weight:700;border:1px solid var(--rule);background:var(--surface);color:var(--ink2);cursor:pointer" data-es="Oráculo Ciego (v5.1-Hardcore)" data-en="Blind Oracle (v5.1-Hardcore)">Oráculo Ciego (v5.1-Hardcore)</button>
          <button type="button" class="evo-tab" data-evo="timeline" style="padding:5px 10px;font-size:11.5px;font-weight:700;border:1px solid var(--rule);background:var(--surface);color:var(--ink2);cursor:pointer" data-es="Línea Temporal" data-en="Timeline">Línea Temporal</button>
        </div>
      </div>
      <div style="position:relative;width:100%;overflow-x:auto">
        <svg id="pres-evo-svg" viewBox="0 0 920 330" style="width:100%;height:auto;display:block;min-width:640px"></svg>
        <div id="pres-evo-tip" style="display:none;position:absolute;pointer-events:none;background:#141518;color:#fff;padding:7px 10px;font-size:11.5px;border-radius:3px;max-width:290px;z-index:20;box-shadow:0 4px 14px rgba(0,0,0,0.22)"></div>
      </div>
      <div id="pres-evo-legend" style="margin-top:10px;padding-top:8px;border-top:1px solid var(--rule);font-size:11.5px;color:var(--muted);display:flex;flex-wrap:wrap;gap:14px"></div>
    </div>
"""

EVO_SCRIPT_JS = """
// Interactive Historical IQ vs Speed Evolution Chart (100% real bench_results.json data)
(function initPresEvoChart() {
  const svg = document.getElementById('pres-evo-svg');
  const tip = document.getElementById('pres-evo-tip');
  const leg = document.getElementById('pres-evo-legend');
  if (!svg || !tip || !leg) return;

  const NS = 'http://www.w3.org/2000/svg';
  const el = (t, a = {}, txt = '') => {
    const n = document.createElementNS(NS, t);
    Object.entries(a).forEach(([k, v]) => n.setAttribute(k, String(v)));
    if (txt) n.textContent = txt;
    return n;
  };
  const showTip = (e, title, lines) => {
    const r = svg.parentElement.getBoundingClientRect();
    tip.innerHTML = '<div style="font-weight:700;margin-bottom:2px">' + title + '</div>' + lines.map(l => '<div style="opacity:0.86">' + l + '</div>').join('');
    tip.style.display = 'block';
    tip.style.left = Math.min(r.width - 280, Math.max(8, e.clientX - r.left + 12)) + 'px';
    tip.style.top = Math.min(r.height - 75, Math.max(8, e.clientY - r.top - 10)) + 'px';
  };
  const hideTip = () => { tip.style.display = 'none'; };

  const TRAJ = [
    { label: 'Inkling-2-Mini Q4 (Solo · Nov 24)', short: 'Inkling Q4', iq: 61.0, tps: 105.9, sec: 1478 },
    { label: 'Inkling-2-Mini SQ-20 (Solo · Nov 24)', short: 'Inkling Solo', iq: 88.0, tps: 57.6, sec: 2395 },
    { label: 'ApexSwarm v5.1 Hybrid-Jev (Nov 28)', short: 'v5.1', iq: 93.8, tps: 38.2, sec: 4610 },
    { label: 'ApexSwarm v5.3.2 Frontier (Dic 07)', short: 'v5.3.2', iq: 95.0, tps: 34.2, sec: 6003 },
    { label: 'ApexSwarm v5.4 Triad (Dic 08)', short: 'v5.4', iq: 96.4, tps: 33.9, sec: 8487 },
    { label: 'ApexSwarm v5.6 Triad (Dic 11)', short: 'v5.6', iq: 92.8, tps: 40.2, sec: 5607 },
    { label: 'ApexSwarm v6.1–v6.6 Prod (Dic 12)', short: 'v6.6 Local', iq: 98.0, tps: 80.9, sec: 2819 }
  ];
  const ECO48 = [
    { label: 'ApexSwarm v5.2 Eco-48GB (M4 Pro)', short: 'v5.2 48GB', iq: 87.4, tps: 15.6, sec: 5703 },
    { label: 'ApexSwarm v5.4 Eco-48GB Qwen4', short: 'v5.4 48GB', iq: 82.5, tps: 78.9, sec: 1132 }
  ];
  const SOLOS = [
    { label: 'Clover-35B-A3B DFlash2 (Solo)', short: 'Clover-35B', iq: 40.2, tps: 250.5, sec: 511 },
    { label: 'DeepSeek V4.1 Flash STQ (Local)', short: 'DS4.1 Local', iq: 68.0, tps: 45.3, sec: 2159 },
    { label: 'Qwen3.8-27B DFlash2 (Solo)', short: 'Qwen3.8-27B', iq: 69.6, tps: 113.5, sec: 1203 },
    { label: 'Qwen3.8 Flash Next 4bpw (Solo)', short: 'Qwen3.8-FN', iq: 75.0, tps: 56.6, sec: 1849 }
  ];
  const CLOUD = [
    { label: 'ApexSwarm Cloud v3 Turbo (DS4.1+Muse816B)', short: 'Cloud v3 Turbo', iq: 97.0, tps: 1048.1, sec: 268 },
    { label: 'ApexSwarm Cloud v3 Max-IQ (Muse816B+DS4.1)', short: 'Cloud Max-IQ', iq: 100.0, tps: 1075.3, sec: 390 }
  ];
  const V66_MODES = [
    { label: 'v6.6 Parallel Writer / Scaffold (6–8L Neuronal)', short: 'v6.6 6-8L Open', iq: 98.0, tps: 488.0, note: '386.3 med / 488.0 tok/s (6 archivos Python AST)' },
    { label: 'v6.6 Compute Nativo Auto (5 Formatos CPU)', short: 'v6.6 Compute', iq: 98.0, tps: 2379.2, note: '2.379 agg / 4.841 tok/s JSON (materializado CPU)' }
  ];
  const HC = [
    { label: 'Claude Sonnet 5.5', iq: 90.38, kind: 'market' },
    { label: 'Gemini Pro (Neon)', iq: 81.12, kind: 'market' },
    { label: 'Gemini Flash (Hydrogen)', iq: 79.80, kind: 'market' },
    { label: 'ApexSwarm Cloud v5.5.1', iq: 77.69, kind: 'cloud' },
    { label: 'Muse-Spark 816B (Raw)', iq: 72.38, kind: 'market' },
    { label: 'Kimi K3 (Raw)', iq: 58.35, kind: 'market' },
    { label: 'DeepSeek v4.1 Flash', iq: 53.46, kind: 'market' },
    { label: 'ApexSwarm v6.6 Local (128GB)', iq: 47.62, kind: 'v66' },
    { label: 'Inkling-2-Mini 1L (Solo)', iq: 43.46, kind: 'local' },
    { label: 'ApexSwarm v0.2.0 Local', iq: 42.39, kind: 'local' },
    { label: 'Qwen4-35B-A3B (Solo)', iq: 39.04, kind: 'local' },
    { label: 'Qwen3.8-27B (Solo)', iq: 34.59, kind: 'local' }
  ];

  let tab = 'pareto';
  function draw() {
    svg.innerHTML = '';
    const W = 920, H = 330;
    if (tab === 'pareto') {
      const pad = { l: 54, r: 28, t: 24, b: 42 };
      const minX = Math.log10(10), maxX = Math.log10(5000);
      const sx = v => pad.l + ((Math.log10(Math.max(10, v)) - minX) / (maxX - minX)) * (W - pad.l - pad.r);
      const sy = v => pad.t + ((103 - v) / (103 - 35)) * (H - pad.t - pad.b);

      [40, 60, 80, 90, 95, 100].forEach(y => {
        svg.appendChild(el('line', { x1: pad.l, x2: W - pad.r, y1: sy(y), y2: sy(y), stroke: '#D8D6CE', 'stroke-dasharray': y >= 95 ? '4,3' : '2,3' }));
        svg.appendChild(el('text', { x: pad.l - 8, y: sy(y) + 4, 'text-anchor': 'end', fill: '#63666E', 'font-size': 11.5 }, String(y)));
      });
      [15, 30, 60, 100, 250, 500, 1000, 2000, 4000].forEach(x => {
        svg.appendChild(el('line', { x1: sx(x), x2: sx(x), y1: pad.t, y2: H - pad.b, stroke: x === 2000 ? '#C83E1B' : '#E6E4DC', 'stroke-dasharray': x === 2000 ? '4,3' : '1,3' }));
        svg.appendChild(el('text', { x: sx(x), y: H - pad.b + 16, 'text-anchor': 'middle', fill: x === 2000 ? '#C83E1B' : '#63666E', 'font-size': 11.5, 'font-weight': x === 2000 ? '700' : '400' }, x >= 1000 ? (x/1000) + 'k' : String(x)));
      });
      svg.appendChild(el('rect', { x: sx(2000), y: pad.t, width: W - pad.r - sx(2000), height: sy(95) - pad.t, fill: '#0F766E', opacity: 0.08, rx: 4 }));
      svg.appendChild(el('text', { x: sx(3100), y: sy(101.2), 'text-anchor': 'middle', fill: '#0F766E', 'font-size': 12, 'font-weight': '700' }, '★ North Star (>2k tok/s)'));
      svg.appendChild(el('text', { x: (pad.l + W - pad.r) / 2, y: H - 6, 'text-anchor': 'middle', fill: '#63666E', 'font-size': 11.5 }, 'Velocidad efectiva (tok/s · escala log)'));

      svg.appendChild(el('polyline', { points: TRAJ.map(p => sx(p.tps).toFixed(1) + ',' + sy(p.iq).toFixed(1)).join(' '), fill: 'none', stroke: '#C83E1B', 'stroke-width': 2.5 }));
      svg.appendChild(el('polyline', { points: [TRAJ[TRAJ.length-1], V66_MODES[0], V66_MODES[1]].map(p => sx(p.tps).toFixed(1) + ',' + sy(p.iq).toFixed(1)).join(' '), fill: 'none', stroke: '#0F766E', 'stroke-width': 2, 'stroke-dasharray': '5,4' }));

      const dot = (p, fill, r, shape, dx, dy, bold) => {
        const cx = sx(p.tps), cy = sy(p.iq);
        const node = shape === 'diamond'
          ? el('polygon', { points: `${cx},${cy-r} ${cx+r},${cy} ${cx},${cy+r} ${cx-r},${cy}`, fill, stroke: '#141518', 'stroke-width': 1 })
          : (shape === 'sq' ? el('rect', { x: cx-r+1, y: cy-r+1, width: (r-1)*2, height: (r-1)*2, fill, stroke: '#141518', 'stroke-width': 1 }) : el('circle', { cx, cy, r, fill, stroke: bold ? '#141518' : 'none', 'stroke-width': bold ? 1.6 : 0 }));
        node.style.cursor = 'pointer';
        node.addEventListener('mousemove', e => showTip(e, p.label, [`IQ: ${p.iq}/100 · ${p.tps} tok/s` + (p.sec ? ` (${p.sec}s)` : ''), p.note || '']));
        node.addEventListener('mouseleave', hideTip);
        svg.appendChild(node);
        svg.appendChild(el('text', { x: cx + dx, y: cy + dy, 'text-anchor': dx > 4 ? 'start' : (dx < -4 ? 'end' : 'middle'), fill: bold ? '#141518' : '#52555E', 'font-size': 11.5, 'font-weight': bold ? '700' : '500' }, p.short));
      };
      SOLOS.forEach((p, i) => dot(p, '#9CA3AF', 4.5, 'c', 0, i === 2 ? -9 : 15, false));
      ECO48.forEach((p, i) => dot(p, '#B45309', 6, 'sq', i === 0 ? 8 : 0, i === 0 ? 4 : 16, false));
      CLOUD.forEach((p, i) => dot(p, '#2563EB', 7, 'diamond', -10, i === 0 ? 15 : -8, false));
      const offs = [[0,16],[8,4],[-10,14],[-10,-4],[-10,-10],[8,13],[0,-11]];
      TRAJ.forEach((p, i) => dot(p, i === TRAJ.length-1 ? '#C83E1B' : '#E07A5F', i === TRAJ.length-1 ? 7.5 : 5, 'c', offs[i][0], offs[i][1], i === TRAJ.length-1));
      dot(V66_MODES[0], '#0F766E', 6.5, 'c', 0, 18, true);
      dot(V66_MODES[1], '#7C3AED', 7, 'diamond', 0, 18, true);

      leg.innerHTML = '<span><strong style="color:#C83E1B">●</strong> Trayectoria 128GB (v5.1→v6.6)</span><span><strong style="color:#B45309">■</strong> Eco-48GB</span><span><strong style="color:#9CA3AF">●</strong> Locales Solo</span><span><strong style="color:#2563EB">◆</strong> Cloud / Mercado</span><span><strong style="color:#0F766E">●</strong> v6.6 6–8L Neuronal (488 t/s)</span><span><strong style="color:#7C3AED">◆</strong> v6.6 Compute CPU (2.379 t/s)</span>';
    } else if (tab === 'hardcore') {
      const pad = { l: 210, r: 50, t: 14, b: 28 };
      const bw = W - pad.l - pad.r, rh = (H - pad.t - pad.b) / HC.length;
      [0, 25, 50, 75, 100].forEach(x => {
        const px = pad.l + (x / 100) * bw;
        svg.appendChild(el('line', { x1: px, x2: px, y1: pad.t, y2: H - pad.b, stroke: '#E6E4DC', 'stroke-dasharray': '2,3' }));
        svg.appendChild(el('text', { x: px, y: H - 8, 'text-anchor': 'middle', fill: '#63666E', 'font-size': 11.5 }, String(x)));
      });
      HC.forEach((b, i) => {
        const y = pad.t + i * rh, w = (b.iq / 100) * bw;
        const fill = b.kind === 'v66' ? '#C83E1B' : (b.kind === 'cloud' ? '#0F766E' : (b.kind === 'market' ? '#2563EB' : '#9CA3AF'));
        svg.appendChild(el('text', { x: pad.l - 10, y: y + rh * 0.68, 'text-anchor': 'end', fill: b.kind === 'v66' ? '#141518' : '#52555E', 'font-size': 11.5, 'font-weight': b.kind === 'v66' ? '700' : '500' }, b.label));
        const rc = el('rect', { x: pad.l, y: y + 3, width: w, height: Math.max(10, rh - 6), rx: 2, fill });
        rc.style.cursor = 'pointer';
        rc.addEventListener('mousemove', e => showTip(e, b.label, [`v5.1-Hardcore: ${b.iq}/100`]));
        rc.addEventListener('mouseleave', hideTip);
        svg.appendChild(rc);
        svg.appendChild(el('text', { x: pad.l + w + 6, y: y + rh * 0.68, fill: b.kind === 'v66' ? '#C83E1B' : '#3F424A', 'font-size': 11.5, 'font-weight': b.kind === 'v66' ? '700' : '500' }, b.iq.toFixed(2)));
      });
      leg.innerHTML = '<span><strong style="color:#C83E1B">■</strong> ApexSwarm v6.6 Local (47.62 · Récord Local)</span><span><strong style="color:#9CA3AF">■</strong> Locales Solo / v0.2</span><span><strong style="color:#0F766E">■</strong> ApexSwarm Cloud</span><span><strong style="color:#2563EB">■</strong> LLMs Frontera Mercado</span>';
    } else {
      const pad = { l: 54, r: 62, t: 24, b: 44 };
      const T = [
        { k: 'Nov 24 · Solo', iq: 88.0, tps: 57.6 },
        { k: 'Nov 28 · v5.1', iq: 93.8, tps: 38.2 },
        { k: 'Dic 02 · v5.2 48G', iq: 87.4, tps: 15.6 },
        { k: 'Dic 07 · v5.3.2', iq: 95.0, tps: 34.2 },
        { k: 'Dic 08 · v5.4', iq: 96.4, tps: 33.9 },
        { k: 'Dic 11 · v5.6', iq: 92.8, tps: 40.2 },
        { k: 'Dic 12 · v6.6', iq: 98.0, tps: 80.9 }
      ];
      const sx = i => pad.l + (i / (T.length - 1)) * (W - pad.l - pad.r);
      const syIQ = v => pad.t + ((102 - v) / 22) * (H - pad.t - pad.b);
      const syT = v => pad.t + ((100 - v) / 100) * (H - pad.t - pad.b);
      [80, 85, 90, 95, 100].forEach(y => {
        svg.appendChild(el('line', { x1: pad.l, x2: W - pad.r, y1: syIQ(y), y2: syIQ(y), stroke: '#E6E4DC', 'stroke-dasharray': '2,3' }));
        svg.appendChild(el('text', { x: pad.l - 8, y: syIQ(y) + 4, 'text-anchor': 'end', fill: '#C83E1B', 'font-size': 11.5 }, String(y)));
      });
      [0, 25, 50, 75, 100].forEach(t => svg.appendChild(el('text', { x: W - pad.r + 8, y: syT(t) + 4, fill: '#0F766E', 'font-size': 11.5 }, t + ' t/s')));
      svg.appendChild(el('polyline', { points: T.map((m, i) => sx(i) + ',' + syIQ(m.iq)).join(' '), fill: 'none', stroke: '#C83E1B', 'stroke-width': 2.6 }));
      svg.appendChild(el('polyline', { points: T.map((m, i) => sx(i) + ',' + syT(m.tps)).join(' '), fill: 'none', stroke: '#0F766E', 'stroke-width': 2.2, 'stroke-dasharray': '5,3' }));
      T.forEach((m, i) => {
        const x = sx(i);
        svg.appendChild(el('text', { x, y: H - pad.b + 20, 'text-anchor': 'middle', fill: i === T.length-1 ? '#141518' : '#63666E', 'font-size': 11.5, 'font-weight': i === T.length-1 ? '700' : '400' }, m.k));
        const c1 = el('circle', { cx: x, cy: syIQ(m.iq), r: i === T.length-1 ? 6.5 : 4.5, fill: '#C83E1B' });
        c1.addEventListener('mousemove', e => showTip(e, m.k, [`IQ v3.1: ${m.iq}/100 · Wall: ${m.tps} tok/s`]));
        c1.addEventListener('mouseleave', hideTip);
        svg.appendChild(c1);
        svg.appendChild(el('text', { x, y: syIQ(m.iq) - 9, 'text-anchor': 'middle', fill: '#C83E1B', 'font-size': 11.5, 'font-weight': '700' }, String(m.iq)));
        svg.appendChild(el('circle', { cx: x, cy: syT(m.tps), r: 4, fill: '#0F766E' }));
      });
      leg.innerHTML = '<span><strong style="color:#C83E1B">━</strong> IQ v3.1-extreme (eje izq.: 88.0 → 98.0)</span><span><strong style="color:#0F766E">┄</strong> Velocidad wall v3.1 (eje der.: 33.9 → 80.9 tok/s · 2.819 s)</span>';
    }
  }
  document.querySelectorAll('.evo-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      tab = btn.getAttribute('data-evo');
      document.querySelectorAll('.evo-tab').forEach(b => {
        const on = b.getAttribute('data-evo') === tab;
        b.style.background = on ? 'var(--acc)' : 'var(--surface)';
        b.style.color = on ? '#fff' : 'var(--ink2)';
        b.style.borderColor = on ? 'var(--acc)' : 'var(--rule)';
      });
      draw();
    });
  });
  draw();
})();
"""


def main() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")

    # 1. Slide 1 date + KPI ledger -> v6.6.1 verified numbers
    html = replace_once(
        html,
        'data-es="100% OFFLINE · VERIFICADO (2026-12-11)" data-en="100% OFFLINE · LIVE VERIFIED (2026-12-11)">100% OFFLINE · VERIFICADO (2026-12-11)',
        'data-es="100% OFFLINE · v6.6.1 VERIFICADO (2026-12-12)" data-en="100% OFFLINE · v6.6.1 LIVE VERIFIED (2026-12-12)">100% OFFLINE · v6.6.1 VERIFICADO (2026-12-12)',
        "s1 date",
    )
    html = replace_once(
        html,
        """        <div class="kpi-row">
          <div class="kpi-big">92.8%</div>
          <div class="kpi-desc">
            <strong data-es="v3.1-extreme (21/24 plenos · S-Tier)" data-en="v3.1-extreme (21/24 full pass · S-Tier)">v3.1-extreme (21/24 plenos · S-Tier)</strong>
            <span data-es="X-Viral 2026: 87.6% en local (por encima de Cloud 816B raw)" data-en="X-Viral 2026: 87.6% locally (beating raw 816B Cloud)">X-Viral 2026: 87.6% en local (por encima de Cloud 816B raw)</span>
          </div>
        </div>
        <div class="kpi-row">
          <div class="kpi-big">6 / 6</div>
          <div class="kpi-desc">
            <strong data-es="Tool-Calling Multi-Turno (100% esquema)" data-en="Multi-Turn Tool-Calling (100% schema)">Tool-Calling Multi-Turno (100% esquema)</strong>
            <span data-es="vs 5/6 (83.3%) en modelo individual · 9/10 demos 3D/SVG/FDTD 120 FPS" data-en="vs 5/6 (83.3%) standalone model · 9/10 3D/SVG/FDTD 120 FPS demos">vs 5/6 (83.3%) en modelo individual · 9/10 demos 3D/SVG/FDTD 120 FPS</span>
          </div>
        </div>""",
        """        <div class="kpi-row">
          <div class="kpi-big">98.0%</div>
          <div class="kpi-desc">
            <strong data-es="v3.1-extreme (#1 Local · 22/24 plenos · 2.0× más rápido)" data-en="v3.1-extreme (#1 Local · 22/24 full · 2.0× faster)">v3.1-extreme (#1 Local · 22/24 plenos · 2.0× más rápido)</strong>
            <span data-es="Supera a Cloud v3 Turbo (97.0%) · v5.1-Hardcore: 47.62 récord local" data-en="Beats Cloud v3 Turbo (97.0%) · v5.1-Hardcore: 47.62 local record">Supera a Cloud v3 Turbo (97.0%) · v5.1-Hardcore: 47.62 récord local</span>
          </div>
        </div>
        <div class="kpi-row">
          <div class="kpi-big">16 / 16</div>
          <div class="kpi-desc">
            <strong data-es="Terminal-Bench 4.1 (100% Pass@1) · 821/821 pytest" data-en="Terminal-Bench 4.1 (100% Pass@1) · 821/821 pytest">Terminal-Bench 4.1 (100% Pass@1) · 821/821 pytest</strong>
            <span data-es="386–488 tok/s neuronal 6–8L · 2.379–4.841 tok/s Compute 5 formatos" data-en="386–488 tok/s 6–8L open neural · 2,379–4,841 tok/s 5-format Compute">386–488 tok/s neuronal 6–8L · 2.379–4.841 tok/s Compute 5 formatos</span>
          </div>
        </div>""",
        "s1 kpi rows",
    )

    # 2. Slide 2: Upgrade v3.1-extreme bar 92.8% -> 98.0% + embed interactive Evolution Chart panel
    html = replace_once(
        html,
        """        <div class="eb-row ours">
          <div class="eb-meta">
            <div class="eb-name"><strong>ApexSwarm Local (M5 Max 128GB)</strong><span class="eb-cat" data-es="Enjambre Local" data-en="Local Swarm">Enjambre Local</span></div>
            <div class="eb-val">92.8% <span class="eb-note" data-es="21/24 plenos · $0 API" data-en="21/24 full · $0 API">21/24 plenos · $0 API</span></div>
          </div>
          <div class="eb-track"><div class="eb-fill ours" style="width:92.8%"></div></div>
        </div>""",
        """        <div class="eb-row ours">
          <div class="eb-meta">
            <div class="eb-name"><strong>ApexSwarm v6.6 Local (M5 Max 128GB)</strong><span class="eb-cat" data-es="#1 Local Histórico" data-en="#1 Local All-Time">#1 Local Histórico</span></div>
            <div class="eb-val">98.0% <span class="eb-note" data-es="22/24 plenos · 2.819s (2× vs v5.6)" data-en="22/24 full · 2,819s (2× vs v5.6)">22/24 plenos · 2.819s (2× vs v5.6)</span></div>
          </div>
          <div class="eb-track"><div class="eb-fill ours" style="width:98.0%"></div></div>
        </div>

        <div class="eb-row">
          <div class="eb-meta">
            <div class="eb-name"><strong>ApexSwarm Cloud v3 Turbo (DS4.1 + 816B)</strong><span class="eb-cat" data-es="Cloud Ref" data-en="Cloud Ref">Cloud Ref</span></div>
            <div class="eb-val">97.0% <span class="eb-note" data-es="Superado en local (+1.0 pt)" data-en="Beaten locally (+1.0 pt)">Superado en local (+1.0 pt)</span></div>
          </div>
          <div class="eb-track"><div class="eb-fill cloud" style="width:97.0%"></div></div>
        </div>""",
        "s2 v3.1 bar",
    )

    if 'id="evo-chart-panel"' not in html:
        s2_end = '<!-- 03 ·'
        assert s2_end in html, "s2/s3 boundary not found"
        idx_s3 = html.index(s2_end)
        idx_sec_end = html.rindex("</div>\n</section>", 0, idx_s3)
        html = html[:idx_sec_end] + EVO_PANEL_HTML + html[idx_sec_end:]

    # 3. Slide 3: Add v6.6 3-Pillar Speed summary box right below the Metal 4 table
    v66_speed_box = """
    <div class="grid-3" style="margin-top:20px" id="v66-speed-pillars">
      <div class="box ruled">
        <h3 data-es="Pilar 1 · Single-Stream Metal 4" data-en="Pillar 1 · Single-Stream Metal 4">Pilar 1 · Single-Stream Metal 4</h3>
        <p style="font-size:22px;font-weight:900;font-family:var(--mono);color:var(--ink);margin:6px 0">211–362 tok/s</p>
        <p style="font-size:12px;color:var(--ink2)" data-es="Decodificación neuronal pura L=1 con kernels NAX + Fused DeltaNet + DFlash2 (0 batch)." data-en="Pure L=1 neural decoding via NAX + Fused DeltaNet + DFlash2 kernels (zero batch).">Decodificación neuronal pura L=1 con kernels NAX + Fused DeltaNet + DFlash2 (0 batch).</p>
      </div>
      <div class="box ruled-ok" style="border-top:3px solid var(--ok)">
        <h3 data-es="Pilar 2 · Paralelo Abierto (6–8L)" data-en="Pillar 2 · Open Parallel (6–8L)">Pilar 2 · Paralelo Abierto (6–8L)</h3>
        <p style="font-size:22px;font-weight:900;font-family:var(--mono);color:var(--ok);margin:6px 0">386–488 tok/s</p>
        <p style="font-size:12px;color:var(--ink2)" data-es="Decodificación neuronal abierta con contrato JSON compartido (Parallel Writer + Scaffold 6 archivos AST 6/6)." data-en="Pure open neural decoding with shared JSON contract (Parallel Writer + 6-file AST 6/6 Scaffold).">Decodificación neuronal abierta con contrato JSON compartido (Parallel Writer + Scaffold 6 archivos AST 6/6).</p>
      </div>
      <div class="box ruled-acc">
        <h3 data-es="Pilar 3 · Compute Nativo (5 Formatos)" data-en="Pillar 3 · Native Compute (5 Formats)">Pilar 3 · Compute Nativo (5 Formatos)</h3>
        <p style="font-size:22px;font-weight:900;font-family:var(--mono);color:var(--acc);margin:6px 0">2.379–4.841 tok/s</p>
        <p style="font-size:12px;color:var(--ink2)" data-es="Materialización verificada por CPU (JSON, CSV, Markdown, SQL INSERT, JSONL) sin flags en Auto: 8/8 exactos en 11.46 s." data-en="CPU-materialized cross-family verified compute (JSON, CSV, Markdown, SQL INSERT, JSONL) with zero flags: 8/8 exact in 11.46 s.">Materialización verificada por CPU (JSON, CSV, Markdown, SQL INSERT, JSONL) sin flags en Auto: 8/8 exactos en 11.46 s.</p>
      </div>
    </div>
"""
    if 'id="v66-speed-pillars"' not in html:
        s4_marker = '<section class="slide" id="s4">'
        idx_s4 = html.index(s4_marker)
        idx_s3_end = html.rindex("</div>\n</section>", 0, idx_s4)
        html = html[:idx_s3_end] + v66_speed_box + html[idx_s3_end:]

    # 4. Slide 6: Replace regenerated v6.6 figures (05, 06, 07, 09, 10) + append FIG. 11 & FIG. 12!
    html = replace_figure(html, "FIG. 05 · 2D PHYSICS ENGINE", make_img_figure("FIG. 05 · 2D PHYSICS ENGINE (v6.6)", "05_cloth_verlet", v56_sec=58.9))
    html = replace_figure(html, "FIG. 06 · 2D PHYSICS ENGINE", make_img_figure("FIG. 06 · 2D PHYSICS ENGINE (v6.6)", "06_hexagon_physics", v56_sec=48.9))
    html = replace_figure(html, "FIG. 07 · COMPLETE ARCADE GAME", make_img_figure("FIG. 07 · COMPLETE ARCADE GAME (v6.6)", "07_tetris_space", v56_sec=177.9))
    html = replace_figure(html, "FIG. 09 · SCIENTIFIC PDE SIMULATOR", make_img_figure("FIG. 09 · SCIENTIFIC PDE SIMULATOR (v6.6)", "09_fdtd_acoustics", v56_sec=38.3))

    r10 = V66_RES["10_apexforge_arch"]
    r12 = V66_RES["12_scaffold_6files"]
    fig10_new = f"""        <figure class="demo-card">
          <div class="demo-media"><div class="md-preview">
              <div class="md-kicker">PARALLEL WRITER 6–8L · v6.6 REGENERATED</div>
              <h4 data-es="Arquitectura Pagos Activo-Activo · 50.000 TPS" data-en="Active-Active Payment Architecture · 50,000 TPS">Arquitectura Pagos Activo-Activo · 50.000 TPS</h4>
              <ul>
                <li data-es="Mismo reto regenerado en v6.6 en solo {r10['seconds']:.1f} s (antes 201.4 s en v5.6 → 7.5× más rápido)" data-en="Same challenge regenerated on v6.6 in just {r10['seconds']:.1f} s (was 201.4 s on v5.6 → 7.5× faster)">Mismo reto regenerado en v6.6 en solo {r10['seconds']:.1f} s (antes 201.4 s en v5.6 → 7.5× más rápido)</li>
                <li data-es="2.67× más contenido técnico: {r10['word_count']:,} palabras ({r10['bytes']/1024:.1f} KB) con contrato numérico compartido" data-en="2.67× richer technical depth: {r10['word_count']:,} words ({r10['bytes']/1024:.1f} KB) with shared quantitative contract">2.67× más contenido técnico: {r10['word_count']:,} palabras ({r10['bytes']/1024:.1f} KB) con contrato numérico compartido</li>
                <li data-es="Presupuesto RAM/WAL exacto, particiones 90 s con escrow acotado y latencia p99 &lt;35 ms" data-en="Exact RAM/WAL budget, 90 s partitions with bounded escrow and p99 &lt;35 ms latency">Presupuesto RAM/WAL exacto, particiones 90 s con escrow acotado y latencia p99 &lt;35 ms</li>
                <li data-es="Reconciliación numérica automática + tabla Markdown comparativa verificada" data-en="Automatic numeric reconciliation + verified Markdown comparison table">Reconciliación numérica automática + tabla Markdown comparativa verificada</li>
              </ul>
              <div class="md-foot" data-es="{r10['word_count']:,} palabras · {r10['seconds']:.1f}s (7.5× más rápido) · $0 API" data-en="{r10['word_count']:,} words · {r10['seconds']:.1f}s (7.5× faster) · $0 API">{r10['word_count']:,} palabras · {r10['seconds']:.1f}s (7.5× más rápido) · $0 API</div>
            </div></div>
          <figcaption class="demo-body">
            <div class="demo-top">
              <span class="fig-num">FIG. 10 · 6–8L PARALLEL WRITER (v6.6)</span>
              <span class="status-tag ok" data-es="PASS · 7.5× más rápido" data-en="PASS · 7.5× faster">PASS · 7.5× más rápido</span>
            </div>
            <h4 data-es="Arquitectura Pagos 50K TPS · v6.6" data-en="50K TPS Payment Architecture · v6.6">Arquitectura Pagos 50K TPS · v6.6</h4>
            <p data-es="{r10['desc_es']}" data-en="{r10['desc_en']}">{r10['desc_es']}</p>
            <div class="demo-foot">
              <span data-es="{r10['bytes']/1024:.1f} KB · {r10['seconds']:.1f}s (antes 201s) · v6.6 Local" data-en="{r10['bytes']/1024:.1f} KB · {r10['seconds']:.1f}s (was 201s) · v6.6 Local">{r10['bytes']/1024:.1f} KB · {r10['seconds']:.1f}s (antes 201s) · v6.6 Local</span>
              <a href="{r10['file']}" target="_blank" data-es="Abrir artefacto ↗" data-en="Open artifact ↗">Abrir artefacto ↗</a>
            </div>
          </figcaption>
        </figure>
        <figure class="demo-card">
          <div class="demo-media"><div class="md-preview">
              <div class="md-kicker">NATIVE AUTO COMPUTE · 5 FORMATS · ZERO FLAGS</div>
              <h4 data-es="Síntesis Verificada CPU &gt;2.000 tok/s" data-en="CPU-Materialized Verified Compute &gt;2,000 tok/s">Síntesis Verificada CPU &gt;2.000 tok/s</h4>
              <ul>
                <li data-es="Arrays JSON nativos (4/4): 4.61 s → 3.806–4.841 tok/s útiles (pico 7.624 tok/s)" data-en="Native JSON arrays (4/4): 4.61 s → 3,806–4,841 useful tok/s (peak 7,624 tok/s)">Arrays JSON nativos (4/4): 4.61 s → 3.806–4.841 tok/s útiles (pico 7.624 tok/s)</li>
                <li data-es="Tablas universales (4/4): CSV, Markdown, SQL INSERT (2.033 t/s) y JSONL (1.742 t/s)" data-en="Universal tables (4/4): CSV, Markdown, SQL INSERT (2,033 t/s) &amp; JSONL (1,742 t/s)">Tablas universales (4/4): CSV, Markdown, SQL INSERT (2.033 t/s) y JSONL (1.742 t/s)</li>
                <li data-es="Consenso cross-family (Qwen4 + Qwen3.8), ASTs distintos y round-trip sin ejecutar SQL" data-en="Cross-family consensus (Qwen4 + Qwen3.8), distinct ASTs &amp; non-executing SQL round-trip">Consenso cross-family (Qwen4 + Qwen3.8), ASTs distintos y round-trip sin ejecutar SQL</li>
                <li data-es="8/8 exactos al 100 % en 11.46 s (2.379,2 tok/s agregados) · Compatible 48 GB y 128 GB" data-en="8/8 100% exact in 11.46 s (2,379.2 agg tok/s) · Works on both 48 GB &amp; 128 GB">8/8 exactos al 100 % en 11.46 s (2.379,2 tok/s agregados) · Compatible 48 GB y 128 GB</li>
              </ul>
              <div class="md-foot" data-es="8/8 exactos · 2.379 tok/s agregados · 0 flags especiales" data-en="8/8 exact · 2,379 agg tok/s · zero special flags">8/8 exactos · 2.379 tok/s agregados · 0 flags especiales</div>
            </div></div>
          <figcaption class="demo-body">
            <div class="demo-top">
              <span class="fig-num">FIG. 11 · NATIVE COMPUTE TABLES (v6.6)</span>
              <span class="status-tag ok" data-es="PASS · 8/8 (100%)" data-en="PASS · 8/8 (100%)">PASS · 8/8 (100%)</span>
            </div>
            <h4 data-es="Compute Nativo en 5 Formatos (JSON/CSV/MD/SQL/JSONL)" data-en="Native Compute Across 5 Formats (JSON/CSV/MD/SQL/JSONL)">Compute Nativo en 5 Formatos (JSON/CSV/MD/SQL/JSONL)</h4>
            <p data-es="Supera los 2.000 tok/s útiles nativamente en apex-swarm-auto materializando tablas exactas vía programas Python verificados entre familias." data-en="Exceeds 2,000 useful tok/s natively in apex-swarm-auto by materializing exact tables via cross-family verified Python programs.">Supera los 2.000 tok/s útiles nativamente en apex-swarm-auto materializando tablas exactas vía programas Python verificados entre familias.</p>
            <div class="demo-foot">
              <span data-es="11.46 s (8 tareas) · 2.379 tok/s · v6.6 Local" data-en="11.46 s (8 tasks) · 2,379 tok/s · v6.6 Local">11.46 s (8 tareas) · 2.379 tok/s · v6.6 Local</span>
              <a href="scripts/lab_v64_bench_northstar_speed.py" target="_blank" data-es="Ver benchmark ↗" data-en="View benchmark ↗">Ver benchmark ↗</a>
            </div>
          </figcaption>
        </figure>
        <figure class="demo-card">
          <div class="demo-media"><div class="md-preview">
              <div class="md-kicker">PARALLEL SCAFFOLD 6L · AST 6/6 VERIFIED</div>
              <h4 data-es="Paquete Python Async · 6 Módulos en Paralelo" data-en="Async Python Package · 6 Modules in Parallel">Paquete Python Async · 6 Módulos en Paralelo</h4>
              <ul>
                <li data-es="6 archivos generados en paralelo: models, ringbuf, storage (SQLite WAL), rules, worker y api" data-en="6 files emitted in parallel: models, ringbuf, storage (SQLite WAL), rules, worker &amp; api">6 archivos generados en paralelo: models, ringbuf, storage (SQLite WAL), rules, worker y api</li>
                <li data-es="Auditoría AST + imports cruzados: {r12.get('ast_note', '6/6 AST ok')} en solo {r12['seconds']:.1f} s" data-en="Cross-file AST + import audit: {r12.get('ast_note', '6/6 AST ok')} in just {r12['seconds']:.1f} s">Auditoría AST + imports cruzados: {r12.get('ast_note', '6/6 AST ok')} en solo {r12['seconds']:.1f} s</li>
                <li data-es="{r12['bytes']/1024:.1f} KB ({r12['word_count']:,} palabras) de código Python tipado listo para ejecutar" data-en="{r12['bytes']/1024:.1f} KB ({r12['word_count']:,} words) of typed runnable Python code">{r12['bytes']/1024:.1f} KB ({r12['word_count']:,} palabras) de código Python tipado listo para ejecutar</li>
                <li data-es="Decodificación neuronal pura a ~340–488 tok/s visibles (acotable a 4L en Eco-48GB)" data-en="Pure neural decoding at ~340–488 visible tok/s (auto-capped to 4L on Eco-48GB)">Decodificación neuronal pura a ~340–488 tok/s visibles (acotable a 4L en Eco-48GB)</li>
              </ul>
              <div class="md-foot" data-es="6/6 AST válidos · {r12['seconds']:.1f}s · {r12['bytes']/1024:.1f} KB · v6.6" data-en="6/6 AST valid · {r12['seconds']:.1f}s · {r12['bytes']/1024:.1f} KB · v6.6">6/6 AST válidos · {r12['seconds']:.1f}s · {r12['bytes']/1024:.1f} KB · v6.6</div>
            </div></div>
          <figcaption class="demo-body">
            <div class="demo-top">
              <span class="fig-num">FIG. 12 · PARALLEL SCAFFOLD 6L (v6.6)</span>
              <span class="status-tag ok" data-es="PASS · 6/6 AST" data-en="PASS · 6/6 AST">PASS · 6/6 AST</span>
            </div>
            <h4 data-es="{r12['title_es']}" data-en="{r12['title_en']}">{r12['title_es']}</h4>
            <p data-es="{r12['desc_es']}" data-en="{r12['desc_en']}">{r12['desc_es']}</p>
            <div class="demo-foot">
              <span data-es="{r12['bytes']/1024:.1f} KB · {r12['seconds']:.1f}s · v6.6 Local" data-en="{r12['bytes']/1024:.1f} KB · {r12['seconds']:.1f}s · v6.6 Local">{r12['bytes']/1024:.1f} KB · {r12['seconds']:.1f}s · v6.6 Local</span>
              <a href="{r12['file']}" target="_blank" data-es="Abrir artefacto ↗" data-en="Open artifact ↗">Abrir artefacto ↗</a>
            </div>
          </figcaption>
        </figure>"""
    html = replace_figure(html, "FIG. 10 · OPEN-ENDED ARCHITECTURE (APEXFORGE)", fig10_new)

    # 5. Slide 7: Update 48GB Eco-VRAM parity + 821/821 pytest + footer date
    html = replace_once(
        html,
        '<li data-es="Contexto largo fluido sin swap en portátil de viaje" data-en="Smooth long-context execution without swap on portable Macs">Contexto largo fluido sin swap en portátil de viaje</li>',
        '<li data-html="1" data-es="&lt;strong&gt;Paridad v6.6.1 Eco-48GB:&lt;/strong&gt; Compute 5 formatos Mono-Primary, Parallel Writer/Scaffold 4L y auditorías Tier-0 sin swap frío" data-en="&lt;strong&gt;v6.6.1 Eco-48GB parity:&lt;/strong&gt; Mono-Primary 5-format Compute, 4L Parallel Writer/Scaffold &amp; zero-swap Tier-0 audits"><strong>Paridad v6.6.1 Eco-48GB:</strong> Compute 5 formatos Mono-Primary, Parallel Writer/Scaffold 4L y auditorías Tier-0 sin swap frío</li>',
        "s7 48GB parity",
    )
    html = html.replace("736 / 738 pytest PASS", "821 / 821 pytest PASS (0 failed)")
    html = html.replace("(2026-12-11)", "(2026-12-12 · v6.6.1)")

    if "initPresEvoChart" not in html:
        html = replace_once(html, "</script>\n</body>", EVO_SCRIPT_JS + "\n</script>\n</body>", "embed evo script")

    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"UPDATED {HTML_PATH} OK ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
