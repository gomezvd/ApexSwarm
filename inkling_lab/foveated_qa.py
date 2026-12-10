"""Foveated Visual QA Pyramid for StudioBrowserLab & 3D/Web QA.

Inspired by Foveated Optical Memory (Foveated-HyperPixel-300M): instead of
feeding 4 full-resolution screenshots (e.g., 4x 1280x800 = 4.1M px / ~4,000-5,336
VLM visual tokens) uniformly into the Vision Critic, this module builds a
zero-training, deterministic two-level optical pyramid in <50 ms on CPU:

  Level 0 (Coarse Global Context):
    Compact 2x2 contact sheet (default 768x528 JPEG with non-overlapping camera
    header strips FRONT / SIDE / BACK / ISO or stage labels) giving full global
    structure at ~8x-10x fewer pixels/tokens than 4 full-res frames.

  Deterministic Defect Saliency Engine (PIL + NumPy + optional DOM/WebGL hints):
    Scores localized bounding boxes across all full-res views without any LLM
    call:
      (a) frustum_clip    — hero silhouette sliced off at viewport borders
      (b) backface_hole   — enclosed dark interior cavities / inverted normals /
                            see-through background breakthroughs inside a lit shell
      (c) seam_anomaly    — localized self-intersection / sheet clipping / sharp
                            cross-edge cluster inside foreground silhouette
      (d) empty_framing   — blank, collapsed, tiny, or severely off-center framing
      (e) ui_overlap / ui_clipped / ui_low_contrast / ui_broken_media — Web UI
                            text/control overlap, truncation, broken <img>, and
                            low-contrast illegible regions (DOM-fused + pure-pixel)

  Level 1 (Foveal Top-K High-Res Zoom):
    Crops ONLY K=0..2 native full-resolution patches (default 384x384 JPEG)
    centered on the highest-scoring diverse defect ROIs (K=0 on clean scenes!),
    producing a compact multimodal VLM payload with exact normalized & pixel
    coordinates.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import io
import math
import os
import re
import time
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]


def is_foveated_qa_enabled() -> bool:
    """Return True when Foveated Visual QA is enabled (default ON; disable with APEX_FOVEATED_QA=0)."""
    val = os.environ.get("APEX_FOVEATED_QA", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def estimate_visual_tokens(width: int, height: int, *, patch_size: int = 28) -> int:
    """Estimate VLM visual tokens for an image (28px Qwen2.5-VL, 32px Qwen3/3.5-VL)."""
    if width <= 0 or height <= 0:
        return 0
    ps = max(1, int(patch_size))
    return math.ceil(width / ps) * math.ceil(height / ps)


@dataclass
class FoveatedConfig:
    """Configuration for the two-level Foveated Visual QA pyramid."""

    coarse_tile_size: tuple[int, int] = (384, 240)
    coarse_header_h: int = 24
    coarse_jpeg_quality: int = 82
    crop_size: int = 384
    crop_jpeg_quality: int = 88
    max_crops: int = 2
    min_crops: int = 0
    min_crop_score: float = 0.48
    annotate_coarse: bool = True
    nms_iou_threshold: float = 0.28
    profile: str = "auto"


@dataclass
class DefectCandidate:
    """A deterministically localized suspect region in one full-res view."""

    view_index: int
    view_label: str
    defect_type: str
    score: float
    bbox_norm: tuple[float, float, float, float]  # x0, y0, x1, y1 in [0, 1]
    bbox_px: tuple[int, int, int, int]
    source: str  # "pixel" | "dom" | "webgl" | "fused"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_index": self.view_index,
            "view_label": self.view_label,
            "defect_type": self.defect_type,
            "score": round(float(self.score), 3),
            "bbox_norm": [round(float(v), 4) for v in self.bbox_norm],
            "bbox_px": [int(v) for v in self.bbox_px],
            "source": self.source,
            "reason": self.reason[:180],
        }


@dataclass
class FovealCrop:
    """High-resolution Level-1 foveal zoom crop extracted from a source frame."""

    crop_id: str
    view_index: int
    view_label: str
    defect_type: str
    score: float
    bbox_norm: tuple[float, float, float, float]
    crop_bbox_norm: tuple[float, float, float, float]
    crop_bbox_px: tuple[int, int, int, int]
    crop_size: tuple[int, int]
    source: str
    reason: str
    image_bytes: bytes = b""
    image_b64: str = ""

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "crop_id": self.crop_id,
            "view_index": self.view_index,
            "view_label": self.view_label,
            "defect_type": self.defect_type,
            "score": round(float(self.score), 3),
            "bbox_norm": [round(float(v), 4) for v in self.bbox_norm],
            "crop_bbox_norm": [round(float(v), 4) for v in self.crop_bbox_norm],
            "crop_bbox_px": [int(v) for v in self.crop_bbox_px],
            "crop_size": [int(self.crop_size[0]), int(self.crop_size[1])],
            "bytes": len(self.image_bytes),
            "b64_bytes": len(self.image_b64),
            "source": self.source,
            "reason": self.reason[:180],
        }


@dataclass
class FoveatedQAResult:
    """Complete two-level Foveated Visual QA output + telemetry."""

    coarse_sheet_bytes: bytes
    coarse_sheet_b64: str
    coarse_size: tuple[int, int]
    view_labels: list[str]
    view_sizes: list[tuple[int, int]]
    crops: list[FovealCrop] = field(default_factory=list)
    candidates: list[DefectCandidate] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def defects_summary(self) -> list[dict[str, Any]]:
        return [c.to_meta_dict() for c in self.crops]

    def to_compact_dict(self) -> dict[str, Any]:
        """JSON-safe summary without large base64 blobs."""
        return {
            "coarse_size": [int(self.coarse_size[0]), int(self.coarse_size[1])],
            "coarse_bytes": len(self.coarse_sheet_bytes),
            "coarse_b64_bytes": len(self.coarse_sheet_b64),
            "view_labels": list(self.view_labels),
            "crop_count": len(self.crops),
            "crops": [c.to_meta_dict() for c in self.crops],
            "top_candidates": [c.to_dict() for c in self.candidates[:6]],
            "stats": dict(self.stats),
        }

    def build_foveal_legend(self) -> str:
        """Build concise coordinate legend describing Level 0 + Level 1 crops for VLM prompts."""
        lines = [
            f"Foveated Visual QA Input: Image 1 is the Level-0 Coarse 2x2 Contact Sheet ({self.coarse_size[0]}x{self.coarse_size[1]}) covering views: "
            + ", ".join(f"{i + 1}={lbl}" for i, lbl in enumerate(self.view_labels))
            + "."
        ]
        if self.crops:
            lines.append(
                f"Attached Level-1 Foveal High-Res Zoom Crops ({len(self.crops)} native-resolution detail crop(s) on deterministically flagged regions):"
            )
            for idx, crop in enumerate(self.crops, start=2):
                x0, y0, x1, y1 = crop.bbox_norm
                lines.append(
                    f"- Image {idx} [{crop.crop_id}] from View {crop.view_index + 1} ({crop.view_label}) "
                    f"bbox=[{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}] type={crop.defect_type} "
                    f"score={crop.score:.2f} ({crop.source}): {crop.reason}"
                )
            lines.append(
                "Inspect BOTH the global 2x2 contact sheet AND each high-res foveal crop carefully to confirm or refute defects."
            )
        else:
            lines.append(
                "Deterministic defect saliency found NO high-severity localized anomalies (K=0 foveal crops needed); verify global composition on the 2x2 sheet."
            )
        return "\n".join(lines)

    def to_vlm_content(self, user_text: str) -> list[dict[str, Any]]:
        """Build OpenAI-compatible multimodal content array (text + coarse sheet + Top-K crops)."""
        legend = self.build_foveal_legend()
        combined_text = f"{user_text.rstrip()}\n\n{legend}" if user_text else legend
        parts: list[dict[str, Any]] = [{"type": "text", "text": combined_text}]
        if self.coarse_sheet_b64:
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self.coarse_sheet_b64}"},
            })
        for crop in self.crops:
            if crop.image_b64:
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{crop.image_b64}"},
                })
        return parts


# ---------------------------------------------------------------------------
# Fast Playwright JS Probes (optional DOM & WebGL defect bounding-box extractors)
# ---------------------------------------------------------------------------

FOVEATED_DOM_DEFECT_BOXES_JS = r"""
() => {
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  const boxes = [];
  const add = (defect_type, score, x0, y0, x1, y1, reason) => {
    if (boxes.length >= 20) return;
    const cx0 = Math.max(0, Math.min(vw, x0));
    const cy0 = Math.max(0, Math.min(vh, y0));
    const cx1 = Math.max(cx0 + 4, Math.min(vw, x1));
    const cy1 = Math.max(cy0 + 4, Math.min(vh, y1));
    boxes.push({
      defect_type,
      score,
      bbox_px: [Math.round(cx0), Math.round(cy0), Math.round(cx1), Math.round(cy1)],
      bbox_norm: [cx0 / vw, cy0 / vh, cx1 / vw, cy1 / vh],
      source: 'dom',
      reason: String(reason || '').slice(0, 160),
    });
  };

  const isVis = (el) => {
    if (!el || typeof el.getBoundingClientRect !== 'function') return false;
    const cs = getComputedStyle(el);
    if (!cs || cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) return false;
    const r = el.getBoundingClientRect();
    return r.width > 1 && r.height > 1 && r.bottom > -40 && r.top < vh + 40 && r.right > -40 && r.left < vw + 40;
  };

  // 1. Broken images
  for (const img of Array.from(document.images || []).slice(0, 40)) {
    if (!img.complete || img.naturalWidth === 0) {
      const r = img.getBoundingClientRect();
      if (r.width >= 6 && r.height >= 6 && r.top < vh && r.bottom > 0) {
        add('ui_broken_media', 0.92, r.left, r.top, r.right, r.bottom,
            `Broken <img> "${(img.alt || img.src || 'img').slice(0, 40)}"`);
      }
    }
  }

  // 2. Clipped / truncated controls & headings
  const ctrlEls = Array.from(document.querySelectorAll('button, a, input, select, h1, h2, h3, .hud-title, .hud-btn, [role="button"]')).filter(isVis).slice(0, 80);
  for (const el of ctrlEls) {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    const lbl = (el.innerText || el.value || el.getAttribute('aria-label') || el.tagName).replace(/\s+/g, ' ').trim().slice(0, 28);
    if (r.right > vw + 4 || r.left < -4 || (r.bottom > vh + 4 && cs.position === 'fixed')) {
      add('ui_clipped', 0.86, Math.max(0, r.left - 8), Math.max(0, r.top - 8), Math.min(vw, r.right + 8), Math.min(vh, r.bottom + 8),
          `Control "${lbl}" clipped outside viewport`);
    } else if (el.scrollWidth > el.clientWidth + 6 && cs.overflow !== 'visible' && r.width >= 24) {
      add('ui_clipped', 0.78, r.left, r.top, r.right, r.bottom,
          `Text truncated in "${lbl}" (${el.scrollWidth}px > ${el.clientWidth}px)`);
    }
  }

  // 3. Overlapping interactive controls or sibling headings
  const interEls = Array.from(document.querySelectorAll('button, input, select, a[href], [role="button"], h1, h2, h3')).filter(isVis).slice(0, 50);
  for (let i = 0; i < interEls.length; i++) {
    const a = interEls[i], ra = a.getBoundingClientRect();
    for (let j = i + 1; j < interEls.length; j++) {
      const b = interEls[j];
      if (a.contains(b) || b.contains(a)) continue;
      const rb = b.getBoundingClientRect();
      const ix = Math.max(0, Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left));
      const iy = Math.max(0, Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top));
      const inter = ix * iy;
      const minArea = Math.min(ra.width * ra.height, rb.width * rb.height);
      if (minArea > 0 && inter / minArea > 0.22) {
        const la = (a.innerText || a.id || a.tagName).replace(/\s+/g, ' ').trim().slice(0, 20);
        const lb = (b.innerText || b.id || b.tagName).replace(/\s+/g, ' ').trim().slice(0, 20);
        add('ui_overlap', 0.90,
            Math.min(ra.left, rb.left), Math.min(ra.top, rb.top),
            Math.max(ra.right, rb.right), Math.max(ra.bottom, rb.bottom),
            `"${la}" overlaps "${lb}" (${Math.round((inter / minArea) * 100)}%)`);
      }
    }
  }

  // 4. Low-contrast visible text (WCAG luminance contrast < 2.6)
  const parseRgba = (s) => {
    const m = String(s || '').match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
    if (!m) return null;
    return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), m[4] !== undefined ? parseFloat(m[4]) : 1.0];
  };
  const relLum = ([r, g, b]) => {
    const f = (c) => { const v = c / 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  const effBg = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const c = parseRgba(getComputedStyle(cur).backgroundColor);
      if (c && c[3] >= 0.75) return c;
      cur = cur.parentElement;
    }
    return [255, 255, 255, 1.0];
  };
  let lowContrastHits = 0;
  for (const el of Array.from(document.querySelectorAll('h1, h2, h3, p, button, a, label, span')).filter(isVis).slice(0, 100)) {
    if (lowContrastHits >= 3) break;
    if (el.children.length > 1) continue;
    const txt = (el.innerText || '').trim();
    if (txt.length < 3 || txt.length > 120) continue;
    const fg = parseRgba(getComputedStyle(el).color);
    const bg = effBg(el);
    if (!fg || fg[3] < 0.5) continue;
    const l1 = relLum(fg), l2 = relLum(bg);
    const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    if (ratio < 2.6) {
      const r = el.getBoundingClientRect();
      if (r.width >= 20 && r.height >= 10) {
        lowContrastHits++;
        add('ui_low_contrast', 0.74, r.left, r.top, r.right, r.bottom,
            `Low contrast (${ratio.toFixed(2)}:1) on "${txt.slice(0, 28)}"`);
      }
    }
  }

  // 5. Blocking modal/HUD overlay over primary canvas
  const primaryCanvas = document.querySelector('canvas');
  if (primaryCanvas) {
    const cr = primaryCanvas.getBoundingClientRect();
    if (cr.width >= 60 && cr.height >= 60) {
      for (const el of Array.from(document.querySelectorAll('.overlay, #overlay, [class*="overlay"], [id*="overlay"], [class*="modal"], [role="dialog"]')).filter(isVis)) {
        if (el.tagName === 'CANVAS') continue;
        const r = el.getBoundingClientRect();
        const ix = Math.max(0, Math.min(cr.right, r.right) - Math.max(cr.left, r.left));
        const iy = Math.max(0, Math.min(cr.bottom, r.bottom) - Math.max(cr.top, r.top));
        const cov = (ix * iy) / Math.max(1, cr.width * cr.height);
        if (cov >= 0.30) {
          add('empty_framing', 0.84, r.left, r.top, r.right, r.bottom,
              `Overlay occludes ${Math.round(cov * 100)}% of canvas`);
          break;
        }
      }
    }
  }

  return { viewport: [vw, vh], boxes };
}
"""


FOVEATED_WEBGL_DEFECT_BOXES_JS = r"""
(includeFrustum = true) => {
  const ctx = window.__APEX_3D__;
  if (!ctx || !ctx.scene || !ctx.camera) return { ok: false, boxes: [] };
  const { scene, camera } = ctx;
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  scene.updateMatrixWorld(true);
  camera.updateMatrixWorld(true);
  if (!camera.projectionMatrix) return { ok: false, boxes: [] };
  const mvp = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse);
  const e = mvp.elements;

  const projectBox = (minP, maxP) => {
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9, valid = 0;
    const xs = [minP[0], maxP[0]], ys = [minP[1], maxP[1]], zs = [minP[2], maxP[2]];
    for (const vx of xs) for (const vy of ys) for (const vz of zs) {
      const w = e[3]*vx + e[7]*vy + e[11]*vz + e[15];
      if (w > 1e-4) {
        const nx = (e[0]*vx + e[4]*vy + e[8]*vz + e[12]) / w;
        const ny = (e[1]*vx + e[5]*vy + e[9]*vz + e[13]) / w;
        const sx = (nx * 0.5 + 0.5);
        const sy = (0.5 - ny * 0.5);
        if (sx < x0) x0 = sx;
        if (sx > x1) x1 = sx;
        if (sy < y0) y0 = sy;
        if (sy > y1) y1 = sy;
        valid++;
      }
    }
    if (valid < 2) return null;
    const clipped = (x0 < -0.02 || x1 > 1.02 || y0 < -0.02 || y1 > 1.02);
    const cx0 = Math.max(0, Math.min(1, x0));
    const cy0 = Math.max(0, Math.min(1, y0));
    const cx1 = Math.max(cx0 + 0.02, Math.min(1, x1));
    const cy1 = Math.max(cy0 + 0.02, Math.min(1, y1));
    if (cx1 <= 0.02 || cx0 >= 0.98 || cy1 <= 0.02 || cy0 >= 0.98) return null;
    return { norm: [cx0, cy0, cx1, cy1], raw: [x0, y0, x1, y1], clipped };
  };

  const boxes = [];
  const sheets = [];
  const heroMeshes = [];

  scene.traverse((obj) => {
    if (!obj || !obj.isMesh || !obj.visible || !obj.geometry) return;
    const geo = obj.geometry;
    if (!geo.boundingBox) geo.computeBoundingBox();
    if (!geo.boundingBox) return;
    const wb = geo.boundingBox.clone().applyMatrix4(obj.matrixWorld);
    const sz = [wb.max.x - wb.min.x, wb.max.y - wb.min.y, wb.max.z - wb.min.z];
    const maxDim = Math.max(sz[0], sz[1], sz[2]);
    if (!isFinite(maxDim) || maxDim <= 0.01 || maxDim > 55) return;
    const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    const matSide = mat && typeof mat.side === 'number' ? mat.side : 0;
    const transparent = !!(mat && mat.transparent);
    if (!transparent && !(maxDim > 18 && sz[1] < 3.0) && maxDim < 20 && (wb.min.y + wb.max.y) * 0.5 > -3.5) {
      heroMeshes.push({ min: [wb.min.x, wb.min.y, wb.min.z], max: [wb.max.x, wb.max.y, wb.max.z] });
    }
    const gtype = geo.type || 'BufferGeometry';
    if (gtype === 'BufferGeometry' && geo.attributes && geo.attributes.position) {
      const pos = geo.attributes.position;
      const idx = geo.index;
      const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
      if (triCount >= 4 && triCount <= 40000) {
        let lx = 0, ly = 0, lz = 0;
        for (let i = 0; i < pos.count; i++) { lx += pos.getX(i); ly += pos.getY(i); lz += pos.getZ(i); }
        lx /= pos.count; ly /= pos.count; lz /= pos.count;
        let inward = 0, frontIn = 0, frontTot = 0;
        const maxZ = geo.boundingBox.max.z, zSpan = Math.max(1e-4, maxZ - geo.boundingBox.min.z);
        for (let t = 0; t < triCount; t++) {
          const i0 = idx ? idx.getX(t*3) : t*3, i1 = idx ? idx.getX(t*3+1) : t*3+1, i2 = idx ? idx.getX(t*3+2) : t*3+2;
          const x0 = pos.getX(i0), y0 = pos.getY(i0), z0 = pos.getZ(i0);
          const x1 = pos.getX(i1), y1 = pos.getY(i1), z1 = pos.getZ(i1);
          const x2 = pos.getX(i2), y2 = pos.getY(i2), z2 = pos.getZ(i2);
          const nx = (y1-y0)*(z2-z0) - (z1-z0)*(y2-y0);
          const ny = (z1-z0)*(x2-x0) - (x1-x0)*(z2-z0);
          const nz = (x1-x0)*(y2-y0) - (y1-y0)*(x2-x0);
          const dot = nx*((x0+x1+x2)/3 - lx) + ny*((y0+y1+y2)/3 - ly) + nz*((z0+z1+z2)/3 - lz);
          if (dot < -1e-5) inward++;
          if ((z0+z1+z2)/3 > maxZ - zSpan*0.08) { frontTot++; if (nz < -1e-5) frontIn++; }
        }
        const inwardRatio = inward / triCount;
        if (matSide === 0 && (inwardRatio > 0.22 || (frontTot >= 3 && frontIn / frontTot > 0.45))) {
          const proj = projectBox([wb.min.x, wb.min.y, wb.min.z], [wb.max.x, wb.max.y, wb.max.z]);
          if (proj) {
            boxes.push({
              defect_type: 'backface_hole',
              score: 0.94,
              bbox_norm: proj.norm,
              bbox_px: [Math.round(proj.norm[0]*vw), Math.round(proj.norm[1]*vh), Math.round(proj.norm[2]*vw), Math.round(proj.norm[3]*vh)],
              source: 'webgl',
              reason: `BACKFACE_CULLED_HULL (${Math.round(inwardRatio*100)}% inward, ${frontIn}/${frontTot} front-cap inverted)`,
            });
          }
        }
      }
    }
    if ((gtype === 'ShapeGeometry' || gtype === 'PlaneGeometry') && !transparent && maxDim > 0.8 && maxDim < 18 && sz[1] > 0.6) {
      sheets.push({ type: gtype, min: [wb.min.x, wb.min.y, wb.min.z], max: [wb.max.x, wb.max.y, wb.max.z] });
    }
  });

  // Intersecting sheet/sail planes
  let sheetHits = 0;
  for (let i = 0; i < sheets.length && sheetHits < 3; i++) {
    for (let j = i + 1; j < sheets.length && sheetHits < 3; j++) {
      const a = sheets[i], b = sheets[j];
      const ox = Math.min(a.max[0], b.max[0]) - Math.max(a.min[0], b.min[0]);
      const oy = Math.min(a.max[1], b.max[1]) - Math.max(a.min[1], b.min[1]);
      const oz = Math.min(a.max[2], b.max[2]) - Math.max(a.min[2], b.min[2]);
      if (ox > 0.15 && oy > 0.15 && oz > 0.15 && (a.type === 'ShapeGeometry' || b.type === 'ShapeGeometry' || ox*oy*oz > 0.35)) {
        const iMin = [Math.max(a.min[0], b.min[0]), Math.max(a.min[1], b.min[1]), Math.max(a.min[2], b.min[2])];
        const iMax = [Math.min(a.max[0], b.max[0]), Math.min(a.max[1], b.max[1]), Math.min(a.max[2], b.max[2])];
        const proj = projectBox(iMin, iMax);
        if (proj) {
          sheetHits++;
          boxes.push({
            defect_type: 'seam_anomaly',
            score: 0.86,
            bbox_norm: proj.norm,
            bbox_px: [Math.round(proj.norm[0]*vw), Math.round(proj.norm[1]*vh), Math.round(proj.norm[2]*vw), Math.round(proj.norm[3]*vh)],
            source: 'webgl',
            reason: `SHEET_CLIPPING (${a.type} x ${b.type}, overlap=${ox.toFixed(1)}x${oy.toFixed(1)}x${oz.toFixed(1)})`,
          });
        }
      }
    }
  }

  // Hero frustum clip box (only for the artifact's default camera view)
  if (includeFrustum !== false && heroMeshes.length > 0) {
    let minX = 1e9, minY = 1e9, minZ = 1e9, maxX = -1e9, maxY = -1e9, maxZ = -1e9;
    for (const h of heroMeshes) {
      minX = Math.min(minX, h.min[0]); minY = Math.min(minY, h.min[1]); minZ = Math.min(minZ, h.min[2]);
      maxX = Math.max(maxX, h.max[0]); maxY = Math.max(maxY, h.max[1]); maxZ = Math.max(maxZ, h.max[2]);
    }
    const proj = projectBox([minX, minY, minZ], [maxX, maxY, maxZ]);
    if (proj && proj.clipped) {
      const [rx0, ry0, rx1, ry1] = proj.raw;
      const [cx0, cy0, cx1, cy1] = proj.norm;
      let bx0 = cx0, by0 = cy0, bx1 = cx1, by1 = cy1;
      const sides = [];
      if (ry0 < -0.02) { sides.push('top'); by0 = 0.0; by1 = Math.min(0.45, cy1); }
      else if (ry1 > 1.02) { sides.push('bottom'); by0 = Math.max(0.55, cy0); by1 = 1.0; }
      if (rx0 < -0.02) { sides.push('left'); bx0 = 0.0; bx1 = Math.min(0.45, cx1); }
      else if (rx1 > 1.02) { sides.push('right'); bx0 = Math.max(0.55, cx0); bx1 = 1.0; }
      boxes.push({
        defect_type: 'frustum_clip',
        score: 0.82,
        bbox_norm: [bx0, by0, Math.max(bx0 + 0.06, bx1), Math.max(by0 + 0.06, by1)],
        bbox_px: [Math.round(bx0*vw), Math.round(by0*vh), Math.round(bx1*vw), Math.round(by1*vh)],
        source: 'webgl',
        reason: `HERO_FRUSTUM_CLIPPED on ${sides.join('+') || 'edge'}`,
      });
    }
  }

  return { ok: true, viewport: [vw, vh], boxes: boxes.slice(0, 12) };
}
"""


# ---------------------------------------------------------------------------
# Ultra-Fast Contiguous-Slice Integral-Image & Morphology Primitives (NumPy)
# ---------------------------------------------------------------------------

def _box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast O(1)-per-pixel box average using contiguous-slice float32 SAT (zero fancy indexing)."""
    r = int(radius)
    if r <= 0:
        return arr.astype(np.float32, copy=False)
    h, w = arr.shape
    padded = np.pad(arr.astype(np.float32, copy=False), ((r, r), (r, r)), mode="edge")
    sat = np.zeros((h + 2 * r + 1, w + 2 * r + 1), dtype=np.float32)
    np.cumsum(padded, axis=0, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, out=sat[1:, 1:])
    d = 2 * r + 1
    inv_area = np.float32(1.0 / (d * d))
    return (sat[d:, d:] - sat[:-d, d:] - sat[d:, :-d] + sat[:-d, :-d]) * inv_area


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return _box_mean(mask.astype(np.float32), radius) > 0.001


def _binary_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return _box_mean(mask.astype(np.float32), radius) >= 0.995


def _find_mask_components(
    mask: np.ndarray,
    weight_map: np.ndarray,
    *,
    grid_h: int = 24,
    grid_w: int = 32,
    min_cell_frac: float = 0.14,
) -> list[tuple[tuple[int, int, int, int], float, float]]:
    """Find connected blobs on a boolean mask via coarse cell BFS + exact pixel bbox."""
    h, w = mask.shape
    gh = min(grid_h, h)
    gw = min(grid_w, w)
    ch = max(1, h // gh)
    cw = max(1, w // gw)
    mh = ch * gh
    mw = cw * gw
    cell_frac = mask[:mh, :mw].reshape(gh, ch, gw, cw).mean(axis=(1, 3))
    active = cell_frac >= min_cell_frac
    if not np.any(active):
        return []

    visited = np.zeros((gh, gw), dtype=bool)
    results: list[tuple[tuple[int, int, int, int], float, float]] = []
    ys_idx, xs_idx = np.nonzero(active)
    for sy, sx in zip(ys_idx.tolist(), xs_idx.tolist()):
        if visited[sy, sx]:
            continue
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        r0 = r1 = sy
        c0 = c1 = sx
        while q:
            cy, cx = q.popleft()
            if cy < r0:
                r0 = cy
            if cy > r1:
                r1 = cy
            if cx < c0:
                c0 = cx
            if cx > c1:
                c1 = cx
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < gh and 0 <= nx < gw and active[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

        py0 = r0 * ch
        py1 = min(h, (r1 + 1) * ch)
        px0 = c0 * cw
        px1 = min(w, (c1 + 1) * cw)
        sub_m = mask[py0:py1, px0:px1]
        if not np.any(sub_m):
            continue
        ys_p, xs_p = np.nonzero(sub_m)
        bx0 = px0 + int(xs_p.min())
        bx1 = px0 + int(xs_p.max()) + 1
        by0 = py0 + int(ys_p.min())
        by1 = py0 + int(ys_p.max()) + 1
        sub_w = weight_map[py0:py1, px0:px1][sub_m]
        area_frac = float(sub_m.sum()) / float(h * w)
        mean_w = float(sub_w.mean()) if sub_w.size else 0.0
        results.append(((bx0, by0, bx1, by1), mean_w, area_frac))
    return results


# ---------------------------------------------------------------------------
# Row-Wise Background Model & Per-View Pure-Pixel Defect Saliency Detectors
# ---------------------------------------------------------------------------

def _estimate_row_background(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate smooth per-row background RGB model handling sky->ocean gradients.

    Uses fast L1 RGB distance (`|dR|+|dG|+|dB|`), returning `(bg_img, fg_l1_dist, border_lum_median)`.
    """
    h, w, _ = arr.shape
    strip = max(3, min(8, w // 28))
    bg_l = np.median(arr[:, :strip, :], axis=1)  # (H, 3)
    bg_r = np.median(arr[:, -strip:, :], axis=1)  # (H, 3)

    dl = np.abs(np.diff(bg_l, axis=0, prepend=bg_l[:1])).mean(axis=1)
    dr = np.abs(np.diff(bg_r, axis=0, prepend=bg_r[:1])).mean(axis=1)
    k = 5
    ker = np.full(k, 1.0 / k, dtype=np.float32)
    dl_s = np.convolve(dl, ker, mode="same")
    dr_s = np.convolve(dr, ker, mode="same")

    lr_l1 = np.abs(bg_l - bg_r).sum(axis=1)  # (H,)
    agree = (lr_l1 < 50.0)[:, None]
    picked = np.where((dl_s <= dr_s)[:, None], bg_l, bg_r)

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    interp = bg_l[:, None, :] * (1.0 - xs) + bg_r[:, None, :] * xs
    bg_img = np.where(agree[:, :, None], interp, picked[:, None, :]).astype(np.float32)

    fg_l1 = np.abs(arr - bg_img).sum(axis=2).astype(np.float32)

    border_rgb = np.concatenate(
        [arr[:2, :, :].reshape(-1, 3), arr[-2:, :, :].reshape(-1, 3), arr[:, :2, :].reshape(-1, 3), arr[:, -2:, :].reshape(-1, 3)],
        axis=0,
    )
    border_lum = 0.299 * border_rgb[:, 0] + 0.587 * border_rgb[:, 1] + 0.114 * border_rgb[:, 2]
    return bg_img, fg_l1, float(np.median(border_lum))


def _infer_profile_from_pixels(arr: np.ndarray, border_lum: float) -> str:
    """Heuristically distinguish web UI page vs 3D/visual scene when profile=='auto'."""
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    sharp = float((gy > 25).mean() + (gx > 25).mean())
    top_std = float(arr[:6, :, :].std())
    if top_std < 10.0 and border_lum > 225.0 and sharp > 0.03:
        return "web_app"
    return "3d_scene"


def _detect_frustum_clipping(
    arr: np.ndarray,
    lum: np.ndarray,
    fg_mask: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    view_index: int,
    view_label: str,
    full_w: int,
    full_h: int,
) -> list[DefectCandidate]:
    """Detect hero foreground silhouette sliced off abruptly against viewport borders.

    Distinguishes real clipped 3D geometry from smooth sky/sun glows and uniform
    ocean/ground horizons via boundary step contrast + local edge sharpness +
    inward silhouette connectivity.
    """
    h, w, _ = arr.shape
    cands: list[DefectCandidate] = []
    grad = np.zeros((h, w), dtype=np.float32)
    grad[:, :-1] += gx
    grad[:-1, :] += gy

    def _contiguous_runs(vec: np.ndarray) -> list[tuple[int, int]]:
        runs: list[tuple[int, int]] = []
        in_run = False
        start = 0
        for i, v in enumerate(vec.tolist()):
            if v and not in_run:
                start = i
                in_run = True
            elif not v and in_run:
                runs.append((start, i))
                in_run = False
        if in_run:
            runs.append((start, len(vec)))
        return runs

    depth_in = max(10, h // 8)
    edge_px = max(2, h // 48)
    corner_w = max(6, w // 10)

    for side in ("top", "bottom"):
        if side == "top":
            edge_rgb = arr[:edge_px, :, :]
            inward_fg = fg_mask[:depth_in, :]
            edge_grad = grad[: edge_px + 3, :].mean(axis=0)
            edge_gx = gx[: edge_px + 2, :].max(axis=0)
        else:
            edge_rgb = arr[-edge_px:, :, :]
            inward_fg = fg_mask[-depth_in:, :]
            edge_grad = grad[-(edge_px + 3) :, :].mean(axis=0)
            edge_gx = gx[-(edge_px + 2) :, :].max(axis=0)

        bg_ref = np.median(
            np.concatenate([edge_rgb[:, :corner_w, :], edge_rgb[:, -corner_w:, :]], axis=1).reshape(-1, 3),
            axis=0,
        )
        col_l1 = np.abs(edge_rgb.mean(axis=0) - bg_ref[None, :]).sum(axis=1)
        inward_depth = inward_fg.mean(axis=0)

        # Require crisp departure from border background (L1 > 44 ~ Euclidean > 28) AND inward continuity
        hit = (col_l1 > 44.0) & (inward_depth >= 0.45)

        # Ignore floating corner HUD pills on View 0 (Hero) that do not connect into central scene
        if view_index == 0:
            deep_band = fg_mask[depth_in : min(h, depth_in * 3), :] if side == "top" else fg_mask[max(0, h - depth_in * 3) : h - depth_in, :]
            deep_conn = deep_band.mean(axis=0) >= 0.22
            corner_mask = np.zeros(w, dtype=bool)
            corner_mask[: int(w * 0.24)] = True
            corner_mask[int(w * 0.76) :] = True
            hit = hit & (~(corner_mask & (~deep_conn)))

        for s, e in _contiguous_runs(hit):
            span_w = (e - s) / float(w)
            # Bottom-edge water reflections/waves often span >60% width smoothly; reject broad smooth bands
            max_span = 0.65 if side == "top" else 0.58
            if span_w < 0.025 or span_w > max_span:
                continue
            mean_d = float(col_l1[s:e].mean())
            mean_g = float(edge_grad[s:e].mean())
            # Sharp silhouette step at run boundaries distinguishes solid clipped object from smooth sun glow / ocean wake
            b_lo = max(0, s - 3)
            b_hi = min(w - 2, e + 2)
            step_peak = float(max(edge_gx[b_lo : min(w - 1, s + 3)].max(initial=0.0), edge_gx[max(0, e - 3) : b_hi + 1].max(initial=0.0)))
            if mean_g < 6.0 or step_peak < 16.0:
                continue
            mean_in = float(inward_depth[s:e].mean())
            score = min(
                0.88,
                0.38
                + 0.18 * min(1.0, span_w / 0.18)
                + 0.14 * min(1.0, (mean_d - 42.0) / 110.0)
                + 0.14 * min(1.0, mean_g / 22.0)
                + 0.06 * mean_in,
            )
            nx0 = max(0.0, s / float(w) - 0.03)
            nx1 = min(1.0, e / float(w) + 0.03)
            ny0, ny1 = (0.0, 0.26) if side == "top" else (0.74, 1.0)
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type="frustum_clip",
                    score=score,
                    bbox_norm=(nx0, ny0, nx1, ny1),
                    bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                    source="pixel",
                    reason=f"Silhouette clipped at {side} border (span={int(span_w * 100)}%, grad={mean_g:.1f}, step={step_peak:.0f})",
                )
            )

    # Check LEFT and RIGHT borders
    depth_lr = max(12, w // 12)
    edge_lr = max(2, w // 64)
    for side in ("left", "right"):
        if side == "left":
            edge_fg = fg_mask[:, :edge_lr].mean(axis=1)
            inward_fg = fg_mask[:, :depth_lr].mean(axis=1)
            edge_grad = grad[:, : edge_lr + 3].mean(axis=1)
        else:
            edge_fg = fg_mask[:, -edge_lr:].mean(axis=1)
            inward_fg = fg_mask[:, -depth_lr:].mean(axis=1)
            edge_grad = grad[:, -(edge_lr + 3) :].mean(axis=1)

        hit = (edge_fg >= 0.60) & (inward_fg >= 0.50) & (edge_grad >= 7.0)
        for s, e in _contiguous_runs(hit):
            span_h = (e - s) / float(h)
            if span_h < 0.05 or span_h > 0.68:
                continue
            mean_g = float(edge_grad[s:e].mean())
            score = min(0.86, 0.42 + 0.22 * min(1.0, span_h / 0.22) + 0.16 * min(1.0, mean_g / 22.0))
            ny0 = max(0.0, s / float(h) - 0.04)
            ny1 = min(1.0, e / float(h) + 0.04)
            nx0, nx1 = (0.0, 0.24) if side == "left" else (0.76, 1.0)
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type="frustum_clip",
                    score=score,
                    bbox_norm=(nx0, ny0, nx1, ny1),
                    bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                    source="pixel",
                    reason=f"Silhouette clipped at {side} border (span={int(span_h * 100)}%, grad={mean_g:.1f})",
                )
            )
    return cands


def _detect_backface_cavities(
    lum: np.ndarray,
    fg_l1: np.ndarray,
    fg_mask: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    border_lum: float,
    *,
    view_index: int,
    view_label: str,
    full_w: int,
    full_h: int,
) -> list[DefectCandidate]:
    """Detect enclosed dark interior cavities (backface culling / inverted normals) and see-through holes."""
    h, w = lum.shape
    cands: list[DefectCandidate] = []

    # Scale radii proportionally to analysis height (e.g., h=120 -> r_close=4, r_ring=11)
    r_close = max(3, h // 30)
    r_erode = max(2, h // 50)
    r_ring = max(9, h // 11)
    r_core = max(2, h // 55)

    fg_closed = _binary_erode(_binary_dilate(fg_mask, r_close), max(2, r_close - 1))
    fg_inner = _binary_erode(fg_closed, r_erode)
    if float(fg_inner.mean()) < 0.015:
        return cands

    # Multi-scale surround luminance catches both narrow seams and wide hollow cavities
    lum_ring_s = _box_mean(lum, r_ring)
    lum_ring_l = _box_mean(lum, min(max(r_ring + 6, r_ring * 2), h // 4))
    lum_ring = np.maximum(lum_ring_s, lum_ring_l)
    lum_core = _box_mean(lum, r_core)
    fg_ring_cov = np.maximum(
        _box_mean(fg_closed.astype(np.float32), max(6, r_ring - 2)),
        _box_mean(fg_closed.astype(np.float32), min(r_ring * 2, h // 4)),
    )

    grad = np.zeros((h, w), dtype=np.float32)
    grad[:, :-1] += gx
    grad[:-1, :] += gy

    dark_scene = border_lum < 28.0
    if dark_scene:
        lit_fg = (lum > 72.0) & fg_mask
        lit_ring = _box_mean(lit_fg.astype(np.float32), max(6, r_ring - 2))
        cavity_mask = (
            fg_inner
            & (lum < 26.0)
            & (lum_ring > 95.0)
            & (lit_ring >= 0.45)
            & (fg_ring_cov >= 0.85)
        )
    else:
        lum_drop = lum_ring - lum_core
        cavity_mask = (
            fg_inner
            & (lum < 42.0)
            & (lum_drop > 50.0)
            & (lum_ring > 82.0)
            & (fg_ring_cov >= 0.60)
        )

    if np.any(cavity_mask):
        weight = np.clip((lum_ring - lum) / 140.0, 0.0, 1.0) * np.clip((50.0 - lum) / 46.0, 0.1, 1.0)
        for (x0, y0, x1, y1), mean_w, area_frac in _find_mask_components(cavity_mask, weight, min_cell_frac=0.14):
            if area_frac < 0.0022 or area_frac > 0.22:
                continue
            bw = (x1 - x0) / float(w)
            bh = (y1 - y0) / float(h)
            if max(bw / max(1e-4, bh), bh / max(1e-4, bw)) > 8.5:
                continue
            # Require sharp discontinuity on the cavity bounding rim (rejects soft smooth shading)
            py0, py1 = max(0, y0 - 2), min(h, y1 + 2)
            px0, px1 = max(0, x0 - 2), min(w, x1 + 2)
            rim_grad = float(np.percentile(grad[py0:py1, px0:px1], 92))
            if rim_grad < 22.0:
                continue
            sub_m = cavity_mask[y0:y1, x0:x1]
            patch_lum = float(lum[y0:y1, x0:x1][sub_m].mean())
            patch_ring = float(lum_ring[y0:y1, x0:x1][sub_m].mean())
            score = min(
                0.93,
                0.46
                + 0.26 * min(1.0, mean_w / 0.52)
                + 0.14 * min(1.0, area_frac / 0.015)
                + 0.10 * min(1.0, (patch_ring - patch_lum) / 95.0),
            )
            nx0, ny0, nx1, ny1 = x0 / float(w), y0 / float(h), x1 / float(w), y1 / float(h)
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type="backface_hole",
                    score=score,
                    bbox_norm=(nx0, ny0, nx1, ny1),
                    bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                    source="pixel",
                    reason=f"Dark interior cavity/backface patch (lum={patch_lum:.0f} vs surround={patch_ring:.0f}, area={area_frac * 100:.2f}%)",
                )
            )

    if not dark_scene:
        fg_orig_ring = _box_mean(fg_mask.astype(np.float32), max(5, r_ring - 4))
        hole_mask = fg_inner & (~fg_mask) & (fg_l1 < 28.0) & (fg_orig_ring >= 0.66)
        if np.any(hole_mask):
            h_weight = np.clip((30.0 - fg_l1) / 30.0, 0.0, 1.0) * fg_orig_ring
            for (x0, y0, x1, y1), mean_w, area_frac in _find_mask_components(hole_mask, h_weight, min_cell_frac=0.15):
                if area_frac < 0.0024 or area_frac > 0.10:
                    continue
                score = min(0.88, 0.46 + 0.24 * mean_w + 0.16 * min(1.0, area_frac / 0.015))
                nx0, ny0, nx1, ny1 = x0 / float(w), y0 / float(h), x1 / float(w), y1 / float(h)
                cands.append(
                    DefectCandidate(
                        view_index=view_index,
                        view_label=view_label,
                        defect_type="backface_hole",
                        score=score,
                        bbox_norm=(nx0, ny0, nx1, ny1),
                        bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                        source="pixel",
                        reason=f"See-through background hole enclosed in foreground silhouette (area={area_frac * 100:.2f}%)",
                    )
                )

    return cands


def _detect_empty_or_misaligned(
    arr: np.ndarray,
    fg_mask: np.ndarray,
    profile: str,
    *,
    view_index: int,
    view_label: str,
    full_w: int,
    full_h: int,
) -> list[DefectCandidate]:
    """Detect blank frames, collapsed/tiny subjects, or severely off-center framing."""
    h, w, _ = arr.shape
    cands: list[DefectCandidate] = []
    cstd = float(arr.std(axis=(0, 1)).max())
    span = float(arr.max() - arr.min())
    if cstd < 2.2 or (cstd < 4.5 and span < 80.0):
        cands.append(
            DefectCandidate(
                view_index=view_index,
                view_label=view_label,
                defect_type="empty_framing",
                score=0.95,
                bbox_norm=(0.20, 0.20, 0.80, 0.80),
                bbox_px=(int(0.20 * full_w), int(0.20 * full_h), int(0.80 * full_w), int(0.80 * full_h)),
                source="pixel",
                reason=f"Blank or near-uniform frame (color_std={cstd:.2f}, span={span:.0f})",
            )
        )
        return cands

    if profile == "web_app":
        return cands

    fg_frac = float(fg_mask.mean())
    if fg_frac < 0.012:
        if np.any(fg_mask):
            ys, xs = np.nonzero(fg_mask)
            nx0 = max(0.0, float(xs.min()) / w - 0.08)
            ny0 = max(0.0, float(ys.min()) / h - 0.08)
            nx1 = min(1.0, float(xs.max()) / w + 0.08)
            ny1 = min(1.0, float(ys.max()) / h + 0.08)
        else:
            nx0, ny0, nx1, ny1 = 0.25, 0.25, 0.75, 0.75
        cands.append(
            DefectCandidate(
                view_index=view_index,
                view_label=view_label,
                defect_type="empty_framing",
                score=0.80,
                bbox_norm=(nx0, ny0, nx1, ny1),
                bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                source="pixel",
                reason=f"Near-empty viewport: foreground covers only {fg_frac * 100:.2f}%",
            )
        )
    elif fg_frac < 0.35 and profile in ("3d_scene", "svg"):
        ys, xs = np.nonzero(fg_mask)
        cx = float(xs.mean()) / w
        cy = float(ys.mean()) / h
        off_x = abs(cx - 0.5)
        off_y = abs(cy - 0.5)
        if off_x > 0.31 or off_y > 0.31:
            nx0 = max(0.0, float(xs.min()) / w - 0.04)
            ny0 = max(0.0, float(ys.min()) / h - 0.04)
            nx1 = min(1.0, float(xs.max()) / w + 0.04)
            ny1 = min(1.0, float(ys.max()) / h + 0.04)
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type="empty_framing",
                    score=min(0.76, 0.48 + max(off_x, off_y) * 0.65),
                    bbox_norm=(nx0, ny0, nx1, ny1),
                    bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                    source="pixel",
                    reason=f"Subject severely off-center (centroid=({cx:.2f},{cy:.2f}), fg={fg_frac * 100:.1f}%)",
                )
            )
    return cands


def _detect_ui_pixel_anomalies(
    arr_tile: np.ndarray,
    *,
    view_index: int,
    view_label: str,
    full_w: int,
    full_h: int,
) -> list[DefectCandidate]:
    """Pure-pixel Web UI detector for overlapping/colliding text strokes and low-contrast text bands.

    Uses bidirectional stroke density (`min(faint_gx, faint_gy)`) to reject 1D card borders/dividers
    while reliably localizing both overlapping text collisions and low-contrast illegible text blocks.
    """
    h, w, _ = arr_tile.shape
    lum = (0.299 * arr_tile[:, :, 0] + 0.587 * arr_tile[:, :, 1] + 0.114 * arr_tile[:, :, 2]).astype(np.float32)
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))

    cands: list[DefectCandidate] = []

    r_win = max(6, h // 44)
    cross_edge = ((gx > 18.0) & (gy > 18.0)).astype(np.float32)
    strong_edge = ((gx > 20.0) | (gy > 20.0)).astype(np.float32)
    cross_dens = _box_mean(cross_edge, r_win)
    strong_dens = _box_mean(strong_edge, r_win)

    lum_mean = _box_mean(lum, r_win + 2)
    lum_sq = _box_mean(lum * lum, r_win + 2)
    lum_std = np.sqrt(np.maximum(0.0, lum_sq - lum_mean * lum_mean))

    # 1. Colliding / overlapping text or controls (dense simultaneous H+V strokes + collapsed whitespace)
    collision_mask = (cross_dens > 0.14) & (strong_dens > 0.70) & (lum_std > 24.0)
    if np.any(collision_mask):
        for (x0, y0, x1, y1), mean_w, area_frac in _find_mask_components(collision_mask, strong_dens, grid_h=28, grid_w=40, min_cell_frac=0.03):
            if area_frac < 0.00008 or area_frac > 0.22:
                continue
            peak_c = float(cross_dens[y0:y1, x0:x1].max())
            peak_s = float(strong_dens[y0:y1, x0:x1].max())
            score = min(0.88, 0.52 + 0.80 * (peak_c - 0.14) + 0.35 * (peak_s - 0.46))
            nx0, ny0, nx1, ny1 = x0 / float(w), y0 / float(h), x1 / float(w), y1 / float(h)
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type="ui_overlap",
                    score=score,
                    bbox_norm=(nx0, ny0, nx1, ny1),
                    bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                    source="pixel",
                    reason=f"Dense overlapping text/control strokes (cross={peak_c:.2f}, stroke={peak_s:.2f})",
                )
            )

    # 2. Low-contrast illegible text band (bidirectional faint H+V glyph strokes, zero crisp edges, narrow span)
    faint_gx = _box_mean(((gx > 2.5) & (gx < 24.0)).astype(np.float32), r_win)
    faint_gy = _box_mean(((gy > 2.5) & (gy < 24.0)).astype(np.float32), r_win)
    crisp = _box_mean(((gx > 26.0) | (gy > 26.0)).astype(np.float32), r_win)
    faint_xy = np.minimum(faint_gx, faint_gy)
    low_c_mask = (faint_xy > 0.22) & (crisp < 0.006) & (lum_std > 1.8) & (lum_std < 12.5)
    if np.any(low_c_mask):
        for (x0, y0, x1, y1), mean_w, area_frac in _find_mask_components(low_c_mask, faint_xy, grid_h=28, grid_w=40, min_cell_frac=0.16):
            if area_frac < 0.0014 or area_frac > 0.18:
                continue
            bw = (x1 - x0) / float(w)
            bh = (y1 - y0) / float(h)
            if bw < 0.04 or bh < 0.015:
                continue
            sub_lum = lum[y0:y1, x0:x1]
            span = float(np.percentile(sub_lum, 98) - np.percentile(sub_lum, 2))
            if span < 6.0 or span > 40.0:
                continue
            peak_f = float(faint_xy[y0:y1, x0:x1].max())
            score = min(0.78, 0.50 + 0.50 * min(0.5, peak_f - 0.20))
            nx0, ny0, nx1, ny1 = x0 / float(w), y0 / float(h), x1 / float(w), y1 / float(h)
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type="ui_low_contrast",
                    score=score,
                    bbox_norm=(nx0, ny0, nx1, ny1),
                    bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                    source="pixel",
                    reason=f"Low-contrast text/UI band (faint_xy={peak_f:.2f}, span={span:.0f} lum)",
                )
            )
    return cands

# ---------------------------------------------------------------------------
# Metadata Ingestion (Playwright layout_summary, DOM boxes, WebGL 3D boxes)
# ---------------------------------------------------------------------------

_CLIP_COORD_RE = re.compile(r"outside viewport \(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def _parse_metadata_candidates(
    *,
    view_index: int,
    view_label: str,
    full_w: int,
    full_h: int,
    dom_boxes: list[dict[str, Any]] | None = None,
    webgl_boxes: list[dict[str, Any]] | None = None,
    layout_summary: dict[str, Any] | None = None,
) -> list[DefectCandidate]:
    """Convert structured Playwright DOM/WebGL audit boxes & layout_summary into DefectCandidates."""
    cands: list[DefectCandidate] = []

    for src_list, default_src in ((dom_boxes, "dom"), (webgl_boxes, "webgl")):
        if not src_list:
            continue
        for item in src_list:
            if not isinstance(item, dict):
                continue
            b_norm = item.get("bbox_norm")
            b_px = item.get("bbox_px")
            if isinstance(b_norm, (list, tuple)) and len(b_norm) == 4:
                nx0, ny0, nx1, ny1 = [max(0.0, min(1.0, float(v))) for v in b_norm]
                px_box = (int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h))
            elif isinstance(b_px, (list, tuple)) and len(b_px) == 4:
                x0, y0, x1, y1 = [int(v) for v in b_px]
                x0 = max(0, min(full_w - 1, x0))
                y0 = max(0, min(full_h - 1, y0))
                x1 = max(x0 + 4, min(full_w, x1))
                y1 = max(y0 + 4, min(full_h, y1))
                px_box = (x0, y0, x1, y1)
                nx0, ny0, nx1, ny1 = x0 / float(full_w), y0 / float(full_h), x1 / float(full_w), y1 / float(full_h)
            else:
                continue
            if nx1 <= nx0 or ny1 <= ny0:
                continue
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type=str(item.get("defect_type") or "ui_defect"),
                    score=max(0.0, min(1.0, float(item.get("score") or 0.80))),
                    bbox_norm=(nx0, ny0, nx1, ny1),
                    bbox_px=px_box,
                    source=str(item.get("source") or default_src),
                    reason=str(item.get("reason") or "Playwright metadata defect")[:180],
                )
            )

    if isinstance(layout_summary, dict) and not dom_boxes:
        vp = layout_summary.get("viewport") or [full_w, full_h]
        vw = max(1.0, float(vp[0]))
        vh = max(1.0, float(vp[1]))
        for entry in (layout_summary.get("clipped_controls") or [])[:4]:
            m = _CLIP_COORD_RE.search(str(entry))
            if m:
                rx0, ry0, rx1, ry1 = [float(m.group(i)) for i in range(1, 5)]
                nx0 = max(0.0, min(0.95, rx0 / vw))
                ny0 = max(0.0, min(0.95, ry0 / vh))
                nx1 = max(nx0 + 0.04, min(1.0, rx1 / vw))
                ny1 = max(ny0 + 0.04, min(1.0, ry1 / vh))
                cands.append(
                    DefectCandidate(
                        view_index=view_index,
                        view_label=view_label,
                        defect_type="ui_clipped",
                        score=0.84,
                        bbox_norm=(nx0, ny0, nx1, ny1),
                        bbox_px=(int(nx0 * full_w), int(ny0 * full_h), int(nx1 * full_w), int(ny1 * full_h)),
                        source="dom",
                        reason=str(entry)[:160],
                    )
                )
        hud_occ = float(layout_summary.get("hud_overlap_ratio") or 0.0)
        if hud_occ > 0.35:
            cands.append(
                DefectCandidate(
                    view_index=view_index,
                    view_label=view_label,
                    defect_type="empty_framing",
                    score=min(0.88, 0.55 + hud_occ * 0.35),
                    bbox_norm=(0.15, 0.15, 0.85, 0.85),
                    bbox_px=(int(0.15 * full_w), int(0.15 * full_h), int(0.85 * full_w), int(0.85 * full_h)),
                    source="dom",
                    reason=f"HUD/overlay occludes {int(hud_occ * 100)}% of central canvas",
                )
            )
    return cands


# ---------------------------------------------------------------------------
# NMS, Candidate Fusion, Diversity Selection, Native Crop & Coarse 2x2 Sheet
# ---------------------------------------------------------------------------

def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def _fuse_and_nms(candidates: list[DefectCandidate], iou_thresh: float = 0.28) -> list[DefectCandidate]:
    """Boost co-located pixel+DOM/WebGL detections and suppress overlapping duplicates per view."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    kept: list[DefectCandidate] = []
    for cand in ordered:
        merged = False
        for k in kept:
            if k.view_index != cand.view_index:
                continue
            iou = _bbox_iou(k.bbox_norm, cand.bbox_norm)
            if iou >= iou_thresh:
                if k.source != cand.source and k.source != "fused":
                    k.score = min(0.99, max(k.score, cand.score) + 0.06)
                    k.source = "fused"
                    if cand.reason not in k.reason:
                        k.reason = f"{k.reason} + {cand.reason}"[:180]
                merged = True
                break
        if not merged:
            kept.append(cand)
    kept.sort(key=lambda c: c.score, reverse=True)
    return kept


def _select_diverse_top_k(
    fused: list[DefectCandidate],
    *,
    max_crops: int,
    min_crops: int,
    min_crop_score: float,
) -> list[DefectCandidate]:
    """Select Top-K high-severity candidates maximizing coverage of distinct defect types & views."""
    eligible = [c for c in fused if c.score >= min_crop_score]
    if len(eligible) < min_crops:
        eligible = fused[:min_crops]
    if not eligible or max_crops <= 0:
        return []

    selected: list[DefectCandidate] = [eligible[0]]
    used_types: set[str] = {eligible[0].defect_type}
    used_views: set[int] = {eligible[0].view_index}

    while len(selected) < max_crops:
        best_next: DefectCandidate | None = None
        best_util = -1.0
        for cand in eligible:
            if cand in selected:
                continue
            # Bonus for covering a NEW defect class (e.g., backface_hole + frustum_clip instead of 2x frustum_clip)
            # and a smaller bonus for covering a new camera view
            type_bonus = 0.16 if cand.defect_type not in used_types else 0.0
            view_bonus = 0.06 if cand.view_index not in used_views else 0.0
            util = cand.score + type_bonus + view_bonus
            if util > best_util:
                best_util = util
                best_next = cand
        if best_next is None:
            break
        selected.append(best_next)
        used_types.add(best_next.defect_type)
        used_views.add(best_next.view_index)
    return selected


def _extract_native_foveal_crop(
    im: Any,
    cand: DefectCandidate,
    crop_size: int,
    jpeg_quality: int,
    crop_id: str,
) -> FovealCrop:
    """Extract a crisp native-resolution Level-1 foveal zoom crop around `cand.bbox_px`."""
    from PIL import Image

    full_w, full_h = im.size
    x0, y0, x1, y1 = cand.bbox_px
    roi_w = max(16, x1 - x0)
    roi_h = max(16, y1 - y0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    pad = 1.35
    win_side = int(max(crop_size, min(max(full_w, full_h), max(roi_w, roi_h) * pad)))
    win_w = min(full_w, win_side)
    win_h = min(full_h, win_side)

    left = int(round(cx - win_w * 0.5))
    top = int(round(cy - win_h * 0.5))
    left = max(0, min(full_w - win_w, left))
    top = max(0, min(full_h - win_h, top))
    right = left + win_w
    bottom = top + win_h

    patch = im.crop((left, top, right, bottom))
    if patch.size != (crop_size, crop_size):
        if abs(win_w - win_h) <= 4:
            patch = patch.resize((crop_size, crop_size), Image.Resampling.BILINEAR)
        else:
            scale = crop_size / float(max(win_w, win_h))
            nw = max(16, int(round(win_w * scale)))
            nh = max(16, int(round(win_h * scale)))
            patch = patch.resize((nw, nh), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    patch.save(buf, format="JPEG", quality=jpeg_quality)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return FovealCrop(
        crop_id=crop_id,
        view_index=cand.view_index,
        view_label=cand.view_label,
        defect_type=cand.defect_type,
        score=cand.score,
        bbox_norm=cand.bbox_norm,
        crop_bbox_norm=(left / float(full_w), top / float(full_h), right / float(full_w), bottom / float(full_h)),
        crop_bbox_px=(left, top, right, bottom),
        crop_size=patch.size,
        source=cand.source,
        reason=cand.reason,
        image_bytes=raw,
        image_b64=b64,
    )


def _render_coarse_contact_sheet(
    coarse_tiles: list[tuple[str, Any]],
    crops: list[FovealCrop],
    cfg: FoveatedConfig,
) -> tuple[bytes, tuple[int, int]]:
    """Compose Level-0 compact 2x2 contact sheet reusing pre-resized tiles (zero duplicate resize)."""
    from PIL import Image, ImageDraw

    valid = coarse_tiles[:4]
    if not valid:
        return b"", (0, 0)
    tw, th = cfg.coarse_tile_size
    header_h = int(cfg.coarse_header_h)
    cell_h = header_h + th
    cols = 2 if len(valid) > 1 else 1
    rows = 2 if len(valid) > 2 else 1
    sheet_w = tw * cols
    sheet_h = cell_h * rows
    canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 22))
    draw = ImageDraw.Draw(canvas)

    tile_origins: list[tuple[int, int]] = []
    for idx, (lbl, tile) in enumerate(valid):
        ox = (idx % cols) * tw
        oy = (idx // cols) * cell_h
        tile_origins.append((ox, oy + header_h))
        draw.rectangle([ox, oy, ox + tw - 1, oy + header_h - 1], fill=(18, 22, 34))
        tag = f" {idx + 1}: {lbl[:30]} "
        draw.text((ox + 8, oy + 6), tag, fill=(245, 220, 110))
        canvas.paste(tile, (ox, oy + header_h))

    if cols == 2:
        draw.line([(tw, 0), (tw, sheet_h)], fill=(64, 76, 98), width=1)
    if rows == 2:
        draw.line([(0, cell_h), (sheet_w, cell_h)], fill=(64, 76, 98), width=1)

    if cfg.annotate_coarse and crops:
        palette = [(255, 92, 92), (255, 196, 61), (72, 219, 251)]
        for c_idx, crop in enumerate(crops):
            if crop.view_index >= len(tile_origins):
                continue
            tx, ty = tile_origins[crop.view_index]
            nx0, ny0, nx1, ny1 = crop.crop_bbox_norm
            rx0 = tx + int(round(nx0 * tw))
            ry0 = ty + int(round(ny0 * th))
            rx1 = tx + int(round(nx1 * tw)) - 1
            ry1 = ty + int(round(ny1 * th)) - 1
            col = palette[c_idx % len(palette)]
            draw.rectangle([rx0, ry0, max(rx0 + 4, rx1), max(ry0 + 4, ry1)], outline=col, width=2)
            bx0 = min(tx + tw - 26, max(tx + 2, rx0))
            by0 = min(ty + th - 14, max(ty + 2, ry0))
            draw.rectangle([bx0, by0, bx0 + 22, by0 + 13], fill=col)
            draw.text((bx0 + 3, by0 + 1), crop.crop_id, fill=(10, 12, 18))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=cfg.coarse_jpeg_quality)
    return buf.getvalue(), (sheet_w, sheet_h)


# ---------------------------------------------------------------------------
# Main Public API
# ---------------------------------------------------------------------------

def build_foveated_qa_pyramid(
    labeled_frames: list[tuple[str, bytes]],
    *,
    config: FoveatedConfig | None = None,
    profile: str | None = None,
    dom_defect_boxes: dict[int, list[dict[str, Any]]] | list[dict[str, Any]] | None = None,
    webgl_defect_boxes: dict[int, list[dict[str, Any]]] | list[dict[str, Any]] | None = None,
    layout_summary: dict[str, Any] | None = None,
) -> FoveatedQAResult:
    """Build Level-0 Coarse 2x2 Contact Sheet + Level-1 Top-K High-Res Foveal Crops."""
    from PIL import Image

    t_start = time.perf_counter()
    cfg = config or FoveatedConfig()
    eff_profile = (profile or cfg.profile or "auto").strip().lower()

    valid_raw = [(lbl, raw) for lbl, raw in labeled_frames if raw][:4]
    if not valid_raw:
        return FoveatedQAResult(
            coarse_sheet_bytes=b"",
            coarse_sheet_b64="",
            coarse_size=(0, 0),
            view_labels=[],
            view_sizes=[],
            crops=[],
            candidates=[],
            stats={"elapsed_ms": 0.0, "full_pixels": 0, "foveated_pixels": 0},
        )

    dom_map: dict[int, list[dict[str, Any]]] = {}
    if isinstance(dom_defect_boxes, dict):
        dom_map = {int(k): list(v or []) for k, v in dom_defect_boxes.items()}
    elif isinstance(dom_defect_boxes, list):
        dom_map = {0: list(dom_defect_boxes)}

    webgl_map: dict[int, list[dict[str, Any]]] = {}
    if isinstance(webgl_defect_boxes, dict):
        webgl_map = {int(k): list(v or []) for k, v in webgl_defect_boxes.items()}
    elif isinstance(webgl_defect_boxes, list):
        webgl_map = {0: list(webgl_defect_boxes)}

    # 1. Decode full-res frames once & create shared Level-0 coarse tiles in one pass
    t_dec0 = time.perf_counter()
    tw, th = cfg.coarse_tile_size
    decoded: list[tuple[str, Any]] = []
    coarse_tiles: list[tuple[str, Any]] = []
    view_sizes: list[tuple[int, int]] = []
    full_raw_bytes = 0
    full_b64_bytes = 0
    full_pixels = 0
    full_tok_28 = 0
    full_tok_32 = 0

    for lbl, raw in valid_raw:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        decoded.append((lbl, im))
        coarse_tiles.append((lbl, im.resize((tw, th), Image.Resampling.BILINEAR)))
        view_sizes.append((w, h))
        full_raw_bytes += len(raw)
        full_b64_bytes += ((len(raw) + 2) // 3) * 4
        full_pixels += w * h
        full_tok_28 += estimate_visual_tokens(w, h, patch_size=28)
        full_tok_32 += estimate_visual_tokens(w, h, patch_size=32)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    # 2. Deterministic defect saliency reusing shared tiles (zero duplicate resize!)
    t_sal0 = time.perf_counter()
    all_candidates: list[DefectCandidate] = []

    for idx, (lbl, tile) in enumerate(coarse_tiles):
        full_w, full_h = view_sizes[idx]
        if np is None:
            all_candidates.extend(
                _parse_metadata_candidates(
                    view_index=idx,
                    view_label=lbl,
                    full_w=full_w,
                    full_h=full_h,
                    dom_boxes=dom_map.get(idx),
                    webgl_boxes=webgl_map.get(idx),
                    layout_summary=layout_summary if idx == 0 else None,
                )
            )
            continue
        tile_arr = np.asarray(tile, dtype=np.float32)
        # 2x stride (e.g., 192x120 from 384x240) gives 4x speedup for 3D geometry saliency
        arr = tile_arr[::2, ::2] if (tile_arr.shape[0] >= 180 and tile_arr.shape[1] >= 280) else tile_arr
        lum = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
        _, fg_l1, border_lum = _estimate_row_background(arr)
        fg_mask = fg_l1 > 40.0
        gx = np.abs(np.diff(lum, axis=1))
        gy = np.abs(np.diff(lum, axis=0))

        view_profile = eff_profile
        if view_profile == "auto":
            view_profile = _infer_profile_from_pixels(arr, border_lum)

        all_candidates.extend(
            _parse_metadata_candidates(
                view_index=idx,
                view_label=lbl,
                full_w=full_w,
                full_h=full_h,
                dom_boxes=dom_map.get(idx),
                webgl_boxes=webgl_map.get(idx),
                layout_summary=layout_summary if idx == 0 else None,
            )
        )

        all_candidates.extend(
            _detect_empty_or_misaligned(
                arr, fg_mask, view_profile, view_index=idx, view_label=lbl, full_w=full_w, full_h=full_h
            )
        )

        if view_profile in ("3d_scene", "shader_sdf", "svg"):
            all_candidates.extend(
                _detect_frustum_clipping(
                    arr, lum, fg_mask, gx, gy, view_index=idx, view_label=lbl, full_w=full_w, full_h=full_h
                )
            )
            all_candidates.extend(
                _detect_backface_cavities(
                    lum, fg_l1, fg_mask, gx, gy, border_lum,
                    view_index=idx, view_label=lbl, full_w=full_w, full_h=full_h,
                )
            )
        elif view_profile in ("web_app", "game_2d"):
            # When Playwright DOM defect boxes were NOT provided for this view, run pure-pixel UI detector;
            # on game_2d live canvas frames with DOM already audited, avoid flagging crisp canvas HUDs as text overlap.
            if idx not in dom_map:
                _, src_im = decoded[idx]
                if full_w >= 800:
                    ui_w = 640
                    ui_h = max(160, int(round(full_h * (ui_w / float(full_w)))))
                    ui_arr = np.asarray(src_im.resize((ui_w, ui_h), Image.Resampling.BILINEAR), dtype=np.float32)
                else:
                    ui_arr = np.asarray(src_im, dtype=np.float32)
                all_candidates.extend(
                    _detect_ui_pixel_anomalies(ui_arr, view_index=idx, view_label=lbl, full_w=full_w, full_h=full_h)
                )

    fused = _fuse_and_nms(all_candidates, iou_thresh=cfg.nms_iou_threshold)
    saliency_ms = (time.perf_counter() - t_sal0) * 1000.0

    # 3. Select diverse Top-K foveal crops from native full-resolution frames
    t_crop0 = time.perf_counter()
    selected = _select_diverse_top_k(
        fused,
        max_crops=cfg.max_crops,
        min_crops=cfg.min_crops,
        min_crop_score=cfg.min_crop_score,
    )
    crops: list[FovealCrop] = []
    for k_idx, cand in enumerate(selected, start=1):
        _, src_im = decoded[cand.view_index]
        crops.append(
            _extract_native_foveal_crop(
                src_im,
                cand,
                crop_size=cfg.crop_size,
                jpeg_quality=cfg.crop_jpeg_quality,
                crop_id=f"Z{k_idx}",
            )
        )
    crop_ms = (time.perf_counter() - t_crop0) * 1000.0

    # 4. Compose Level-0 Coarse 2x2 Contact Sheet reusing pre-resized tiles
    t_sheet0 = time.perf_counter()
    coarse_bytes, coarse_size = _render_coarse_contact_sheet(coarse_tiles, crops, cfg)
    coarse_b64 = base64.b64encode(coarse_bytes).decode("ascii") if coarse_bytes else ""
    sheet_ms = (time.perf_counter() - t_sheet0) * 1000.0

    total_ms = (time.perf_counter() - t_start) * 1000.0

    fov_pixels = coarse_size[0] * coarse_size[1] + sum(c.crop_size[0] * c.crop_size[1] for c in crops)
    fov_raw_bytes = len(coarse_bytes) + sum(len(c.image_bytes) for c in crops)
    fov_b64_bytes = len(coarse_b64) + sum(len(c.image_b64) for c in crops)
    fov_tok_28 = estimate_visual_tokens(coarse_size[0], coarse_size[1], patch_size=28) + sum(
        estimate_visual_tokens(c.crop_size[0], c.crop_size[1], patch_size=28) for c in crops
    )
    fov_tok_32 = estimate_visual_tokens(coarse_size[0], coarse_size[1], patch_size=32) + sum(
        estimate_visual_tokens(c.crop_size[0], c.crop_size[1], patch_size=32) for c in crops
    )

    def _pct(full_v: int, fov_v: int) -> float:
        return round((1.0 - (fov_v / float(max(1, full_v)))) * 100.0, 2)

    stats = {
        "views": len(decoded),
        "crops_emitted": len(crops),
        "candidates_total": len(fused),
        "full_pixels": full_pixels,
        "foveated_pixels": fov_pixels,
        "pixel_savings_pct": _pct(full_pixels, fov_pixels),
        "full_raw_bytes": full_raw_bytes,
        "foveated_raw_bytes": fov_raw_bytes,
        "raw_byte_savings_pct": _pct(full_raw_bytes, fov_raw_bytes),
        "full_b64_bytes": full_b64_bytes,
        "foveated_b64_bytes": fov_b64_bytes,
        "b64_savings_pct": _pct(full_b64_bytes, fov_b64_bytes),
        "est_tokens_full_p28": full_tok_28,
        "est_tokens_foveated_p28": fov_tok_28,
        "token_savings_pct_p28": _pct(full_tok_28, fov_tok_28),
        "est_tokens_full_p32": full_tok_32,
        "est_tokens_foveated_p32": fov_tok_32,
        "token_savings_pct_p32": _pct(full_tok_32, fov_tok_32),
        "elapsed_ms": round(total_ms, 2),
        "timing_breakdown_ms": {
            "decode_and_tile": round(decode_ms, 2),
            "saliency": round(saliency_ms, 2),
            "crop_encode": round(crop_ms, 2),
            "coarse_stitch": round(sheet_ms, 2),
        },
    }

    return FoveatedQAResult(
        coarse_sheet_bytes=coarse_bytes,
        coarse_sheet_b64=coarse_b64,
        coarse_size=coarse_size,
        view_labels=[lbl for lbl, _ in decoded],
        view_sizes=view_sizes,
        crops=crops,
        candidates=fused,
        stats=stats,
    )
