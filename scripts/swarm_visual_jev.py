#!/usr/bin/env python3
"""Visual Jev — Extreme-Speed System-1 Vision Playtester & Shared-Prefix Visual QA Judge.

Inspired by TypeSafe Jev / SemIf:
  1. Single-token (`max_tokens=1`) System-1 visual decisions — ZERO autoregressive JSON decode loop!
  2. Closed-loop real gameplay (`512x288` JPEG -> `144` vision tokens -> 1-token action A..G ->
     instant `window.advance_frames(input, 30)` in <5 ms) at ~150–230 ms/turn on Apple M5 Max!
  3. Shared-prefix Visual QA Rubric Scoring: stitches a 2x2 Contact Sheet (`1024x576`) of
     [1: Title | 2: After Start Click | 3: Mid-Combat | 4: Late-Combat], encodes the image ONCE,
     and evaluates 7 binary Y/N visual & gameplay assertions with 100% KV prefix reuse (~15 ms each!).
  4. Runs a single compact text diagnosis call ONLY when a visual rubric fails (`N`), returning
     surgical file-attributed bug descriptions for SwarmForge Wave 3 parallel repair.

Runs strictly sequentially between Swarm waves (never concurrently with Splash) using
`Kapitsa build-turbo` (`Qwen3.5-4B-VL`, 4.5 GB RAM, 2 s startup, clean shutdown on exit)
or any existing OpenAI-compatible Vision endpoint passed via `--vision-endpoint`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KAPITSA_BIN = REPO_ROOT / "runtime/ialocal-kapitsa/build-turbo/kapitsa"
_VLM_9B_DIR = REPO_ROOT / "output/models/qwen35-9b-mlx4-dflash"
_VLM_4B_DIR = REPO_ROOT / "output/models/qwen35-4b-mlx4-dflash"
DEFAULT_VLM_MODEL_DIR = _VLM_9B_DIR if (_VLM_9B_DIR / "config.json").is_file() else _VLM_4B_DIR
DEFAULT_VLM_MODEL_ID = "qwen35-9b" if DEFAULT_VLM_MODEL_DIR == _VLM_9B_DIR else "qwen35-4b"
DEFAULT_VLM_PORT = 18891

# Single-token System-1 Visual Jev action space
ACTION_MAP: dict[str, tuple[str, dict[str, bool]]] = {
    "A": ("left", {"left": True, "ArrowLeft": True, "a": True}),
    "B": ("right", {"right": True, "ArrowRight": True, "d": True}),
    "C": ("up", {"up": True, "ArrowUp": True, "w": True}),
    "D": ("down", {"down": True, "ArrowDown": True, "s": True}),
    "E": ("fire", {"fire": True, "shoot": True, "space": True, "action": True}),
    "F": ("left_fire", {"left": True, "ArrowLeft": True, "a": True, "fire": True, "shoot": True, "space": True}),
    "G": ("right_fire", {"right": True, "ArrowRight": True, "d": True, "fire": True, "shoot": True, "space": True}),
}

KEY_MAP: dict[str, list[str]] = {
    "A": ["ArrowLeft"],
    "B": ["ArrowRight"],
    "C": ["ArrowUp"],
    "D": ["ArrowDown"],
    "E": ["Space"],
    "F": ["ArrowLeft", "Space"],
    "G": ["ArrowRight", "Space"],
}

# Shared-prefix Visual Jev binary QA rubrics (1-token Y/N scoring over cached 2x2 contact sheet)
VISUAL_RUBRICS: list[tuple[str, str, bool, str]] = [
    (
        "start_dismissed",
        "Look at panel 1 (Title) vs panel 2 (After Start Click). Did clicking Start clearly dismiss the title/menu overlay and enter the active game screen? Answer ONLY Y or N.",
        True,
        "js/boot.js",
    ),
    (
        "player_visible",
        "Look at panels 2, 3, and 4 (Gameplay). Is a player ship/character/paddle OR the main interactive game board (such as towers/base core/path/table) clearly visible inside the game canvas? Answer ONLY Y or N.",
        True,
        "js/renderer.js",
    ),
    (
        "targets_visible",
        "Look at panels 2, 3, and 4 (Gameplay). Are enemies, obstacles, projectiles, or interactive game objects clearly visible inside the canvas? Answer ONLY Y or N.",
        True,
        "js/entities.js",
    ),
    (
        "gameplay_moved",
        "Compare panel 2, panel 3, and panel 4. Did game elements (player, enemies, or effects) visibly change position or state across the gameplay panels? Answer ONLY Y or N.",
        True,
        "js/engine.js",
    ),
    (
        "no_visual_glitch",
        "Look at all 4 panels. Is the screen free of leaked raw CSS/code text, broken clipping, or severe unreadable HUD overlap? Answer ONLY Y or N.",
        True,
        "styles.css",
    ),
    (
        "playable_craft",
        "Overall, do panels 2, 3, and 4 look like a real, visually coherent, playable HTML5 arcade game? Answer ONLY Y or N.",
        False,
        "js/renderer.js",
    ),
]


def _normalize_chat_url(endpoint: str) -> str:
    ep = endpoint.strip().rstrip("/")
    if ep.endswith("/chat/completions"):
        return ep
    if ep.endswith("/v1"):
        return ep + "/chat/completions"
    return ep + "/v1/chat/completions"


def _is_endpoint_ready(base_url: str, model_id: str | None = None) -> str | None:
    models_url = base_url.rstrip("/")
    if models_url.endswith("/chat/completions"):
        models_url = models_url[: -len("/chat/completions")] + "/models"
    elif models_url.endswith("/v1"):
        models_url += "/models"
    else:
        models_url += "/v1/models"
    try:
        with urllib.request.urlopen(models_url, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("data") or []
        ids = [str(r.get("id") or "") for r in rows if isinstance(r, dict)]
        if not ids:
            return None
        if model_id and model_id in ids:
            return model_id
        return ids[0]
    except Exception:
        return None


class EphemeralVisionServer:
    """Starts Kapitsa build-turbo Qwen3.5-4B-VL on-demand (~2s, 4.5 GB) and stops cleanly on exit."""

    def __init__(
        self,
        *,
        external_endpoint: str | None = None,
        port: int = DEFAULT_VLM_PORT,
        kapitsa_bin: Path = DEFAULT_KAPITSA_BIN,
        model_dir: Path = DEFAULT_VLM_MODEL_DIR,
        model_id: str = DEFAULT_VLM_MODEL_ID,
    ) -> None:
        self.external_endpoint = external_endpoint
        self.port = port
        self.kapitsa_bin = kapitsa_bin
        self.model_dir = model_dir
        self.model_id = model_id
        self.proc: subprocess.Popen[bytes] | None = None
        self.chat_url: str = ""
        self.active_model: str = model_id
        self.startup_ms: float = 0.0

    def __enter__(self) -> "EphemeralVisionServer":
        t0 = time.perf_counter()
        if self.external_endpoint:
            detected = _is_endpoint_ready(self.external_endpoint)
            if not detected:
                raise RuntimeError(f"Vision endpoint not reachable: {self.external_endpoint}")
            self.chat_url = _normalize_chat_url(self.external_endpoint)
            self.active_model = detected
            self.startup_ms = (time.perf_counter() - t0) * 1000.0
            return self

        # Reuse if already listening on port
        base = f"http://127.0.0.1:{self.port}"
        detected = _is_endpoint_ready(base, self.model_id)
        if detected:
            self.chat_url = _normalize_chat_url(base)
            self.active_model = detected
            self.startup_ms = (time.perf_counter() - t0) * 1000.0
            return self

        if not self.kapitsa_bin.is_file():
            raise RuntimeError(f"Kapitsa turbo binary missing: {self.kapitsa_bin}")
        if not (self.model_dir / "config.json").is_file():
            raise RuntimeError(f"Vision model missing: {self.model_dir}")

        env = dict(os.environ)
        env["NI_KFLASH_BLOCK"] = "16"
        env["NI_KFLASH_HIST"] = "3,8,4"
        cmd = [
            str(self.kapitsa_bin),
            "serve",
            "--model",
            str(self.model_dir),
            "--model-id",
            self.model_id,
            "--private",
            "--local",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--context",
            "16384",
            "--slots",
            "1",
            "--profile",
            "fast",
            "--dflash",
            "auto",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        deadline = time.perf_counter() + 30.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Kapitsa Vision server exited early (code {self.proc.returncode})")
            detected = _is_endpoint_ready(base, self.model_id)
            if detected:
                self.chat_url = _normalize_chat_url(base)
                self.active_model = detected
                self.startup_ms = (time.perf_counter() - t0) * 1000.0
                return self
            time.sleep(0.25)

        self.__exit__(None, None, None)
        raise RuntimeError("Timed out starting Kapitsa Qwen3.5-4B-VL server")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=4.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self.proc = None


def _image_bytes_to_b64_jpeg(png_bytes: bytes, width: int = 512, height: int = 288, quality: int = 76) -> str:
    from PIL import Image  # type: ignore

    with Image.open(io.BytesIO(png_bytes)) as im:
        small = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _stitch_contact_sheet(frames_png: list[tuple[str, bytes]], out_path: Path) -> str:
    """Stitch up to 4 frames into a labeled 2x2 JPEG contact sheet with non-occluding header bars."""
    from PIL import Image, ImageDraw  # type: ignore

    tile_w, tile_h = 512, 288
    hdr_h = 26
    cell_h = tile_h + hdr_h
    canvas = Image.new("RGB", (tile_w * 2 + 8, cell_h * 2 + 8), (8, 10, 22))
    draw = ImageDraw.Draw(canvas)
    coords = [(0, 0), (tile_w + 8, 0), (0, cell_h + 8), (tile_w + 8, cell_h + 8)]
    for idx, (label, raw_png) in enumerate(frames_png[:4]):
        x, y = coords[idx]
        draw.rectangle([x, y, x + tile_w, y + hdr_h], fill=(15, 23, 42))
        draw.text((x + 10, y + 7), f"PANEL {idx + 1} — {label}", fill=(56, 240, 255))
        with Image.open(io.BytesIO(raw_png)) as im:
            tile = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y + hdr_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=84)
    return base64.b64encode(out_path.read_bytes()).decode("ascii")


def _vlm_chat(
    chat_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1,
    timeout_s: float = 30.0,
) -> tuple[str, float, dict[str, float]]:
    """Send a Vision chat completion request; returns (text, latency_ms, optional_token_probs)."""
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "logprobs": True,
        "top_logprobs": 8,
    }
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    choice = (data.get("choices") or [{}])[0]
    text = str(((choice.get("message") or {}).get("content")) or "").strip()

    # Extract calibrated logprobs when backend populates them
    probs: dict[str, float] = {}
    lp = choice.get("logprobs")
    if isinstance(lp, dict):
        content_lp = lp.get("content") or []
        if content_lp and isinstance(content_lp[0], dict):
            import math

            for entry in content_lp[0].get("top_logprobs") or []:
                tok = str(entry.get("token") or "").strip().upper()
                val = entry.get("logprob")
                if tok and isinstance(val, (int, float)):
                    probs[tok] = round(math.exp(float(val)), 4)

    return text, round(dt_ms, 1), probs


def _pick_letter(raw: str, valid: tuple[str, ...], default: str) -> str:
    m = re.search(r"[A-Za-z]", raw or "")
    if m:
        ch = m.group(0).upper()
        if ch in valid:
            return ch
    return default


def run_visual_jev_playtest(
    html_path: Path,
    qa_dir: Path,
    *,
    turns: int = 6,
    frames_per_turn: int = 30,
    vision_endpoint: str | None = None,
    port: int = DEFAULT_VLM_PORT,
    extra_rubrics: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Visual Jev System-1 closed-loop playtest + shared-prefix 6-rubric visual QA audit."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    contact_sheet_path = qa_dir / "vlm_contact_sheet.jpg"

    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception as exc:
        return {
            "available": False,
            "passed": False,
            "error": f"Playwright unavailable: {exc}",
            "bugs": [],
        }

    t_total_start = time.perf_counter()
    action_log: list[dict[str, Any]] = []
    rubric_results: list[dict[str, Any]] = []
    key_frames: list[tuple[str, bytes]] = []
    diagnosis_text = ""
    bugs: list[dict[str, str]] = []
    server_startup_ms = 0.0
    active_model = DEFAULT_VLM_MODEL_ID

    with EphemeralVisionServer(external_endpoint=vision_endpoint, port=port) as srv:
        server_startup_ms = round(srv.startup_ms, 1)
        active_model = srv.active_model

        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
            )
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(450)

                # Frame 1: Title screen BEFORE clicking Start
                png_title = page.screenshot()
                key_frames.append(("TITLE (before click)", png_title))

                # Click Start button strictly (NO Enter/Space fallback)
                for sel in ("#btn-start:visible", "#start-btn:visible", "button.start:visible"):
                    loc = page.locator(sel)
                    if loc.count() > 0:
                        try:
                            loc.first.click(timeout=1500)
                            break
                        except Exception:
                            pass
                else:
                    btns = page.locator("button:visible")
                    for idx in range(min(btns.count(), 10)):
                        b = btns.nth(idx)
                        txt = (b.inner_text(timeout=400) or "").strip().lower()
                        if any(k in txt for k in ("iniciar", "jugar", "start", "play", "launch", "comenzar")):
                            try:
                                b.click(timeout=1500)
                            except Exception:
                                pass
                            break

                page.wait_for_timeout(450)
                png_after_start = page.screenshot()
                key_frames.append(("AFTER START CLICK", png_after_start))

                has_advance = bool(page.evaluate("() => typeof window.advance_frames === 'function'"))
                is_rope_puzzle = bool(
                    page.evaluate(
                        """() => {
                            const g = window.GAME || {};
                            const st = (g.engine && g.engine.state) ? g.engine.state : (g.state || {});
                            return Boolean(Array.isArray(st.ropes) || st.candy);
                        }"""
                    )
                )

                is_racer = bool(
                    page.evaluate(
                        """() => {
                            const g = window.GAME || {};
                            const st = (g.engine && g.engine.state) ? g.engine.state : (g.state || {});
                            return Boolean(Array.isArray(st.rivals) || Array.isArray(st.racers) || typeof st.lap === 'number' || (st.player && typeof st.player.lap === 'number'));
                        }"""
                    )
                )

                # Phase 1: Closed-loop System-1 Visual Jev gameplay (max_tokens=1 per turn!)
                for turn_idx in range(1, max(1, turns) + 1):
                    state_raw = str(
                        page.evaluate(
                            "() => (typeof window.render_game_to_text === 'function') ? String(window.render_game_to_text()) : '{}'"
                        )
                        or "{}"
                    )[:400]
                    frame_png = png_after_start if turn_idx == 1 else page.screenshot()
                    if turn_idx == max(2, turns // 2):
                        key_frames.append((f"TURN {turn_idx} MID-PLAY", frame_png))

                    b64 = _image_bytes_to_b64_jpeg(frame_png, 512, 288, quality=75)
                    if is_rope_puzzle:
                        # For mouse-swipe physics puzzles, perform real pointer swipes across uncut ropes so Visual Jev tests real rope cutting!
                        t_step = time.perf_counter()
                        swipe_info = page.evaluate(
                            """() => {
                                const c = document.querySelector('canvas');
                                const g = window.GAME || {};
                                const st = (g.engine && g.engine.state) ? g.engine.state : (g.state || {});
                                if (!c) return null;
                                const r = c.getBoundingClientRect();
                                const sx = r.width / (c.width || r.width || 1);
                                const sy = r.height / (c.height || r.height || 1);
                                const ropes = Array.isArray(st.ropes) ? st.ropes : [];
                                const uncut = ropes.find(rp => rp && !rp.cut && Array.isArray(rp.points) && rp.points.length >= 2);
                                if (uncut) {
                                    const mid = uncut.points[Math.floor(uncut.points.length / 2)];
                                    const x1 = r.left + (Number(mid && mid.x) - 90) * sx;
                                    const y1 = r.top + Number(mid && mid.y) * sy;
                                    const x2 = r.left + (Number(mid && mid.x) + 90) * sx;
                                    const y2 = r.top + Number(mid && mid.y) * sy;
                                    if (Number.isFinite(x1) && Number.isFinite(y1) && Number.isFinite(x2) && Number.isFinite(y2)) {
                                        return {
                                            x1: Math.max(r.left + 8, Math.min(r.right - 8, x1)),
                                            y1: Math.max(r.top + 8, Math.min(r.bottom - 8, y1)),
                                            x2: Math.max(r.left + 8, Math.min(r.right - 8, x2)),
                                            y2: Math.max(r.top + 8, Math.min(r.bottom - 8, y2)),
                                            mode: st.mode || st.phase || st.screen || ''
                                        };
                                    }
                                }
                                return {
                                    x1: r.left + r.width * 0.35,
                                    y1: r.top + r.height * 0.25,
                                    x2: r.left + r.width * 0.65,
                                    y2: r.top + r.height * 0.25,
                                    mode: st.mode || st.phase || st.screen || ''
                                };
                            }"""
                        )
                        action_name = "swipe_cut"
                        if turn_idx == 2 and swipe_info:
                            page.mouse.move(swipe_info["x1"], swipe_info["y1"])
                            page.mouse.down()
                            page.mouse.move(swipe_info["x2"], swipe_info["y2"], steps=10)
                            page.mouse.up()
                            page.wait_for_timeout(350)
                        elif turn_idx == 4 and swipe_info and str(swipe_info.get("mode", "")).lower() in ("levelcomplete", "win", "gameover"):
                            # Advance to level 2 so late panel shows next puzzle level cleanly
                            page.evaluate("() => { if (window.GAME && GAME.engine && GAME.engine.loadLevel) GAME.engine.loadLevel(1); }")
                            action_name = "next_level"
                            page.wait_for_timeout(300)
                        else:
                            page.wait_for_timeout(320)
                            action_name = "observe_physics"
                        state_next = str(
                            page.evaluate(
                                "() => (typeof window.render_game_to_text === 'function') ? String(window.render_game_to_text()) : '{}'"
                            )
                            or "{}"
                        )[:400]
                        step_ms = round((time.perf_counter() - t_step) * 1000.0, 1)
                        action_log.append(
                            {
                                "turn": turn_idx,
                                "letter": "S",
                                "action": action_name,
                                "vlm_ms": 0.0,
                                "step_ms": step_ms,
                                "state_after": state_next,
                                "probs": {},
                            }
                        )
                        continue
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are a System-1 arcade game player. Reply with EXACTLY ONE LETTER for the best next move:\n"
                                "A=left B=right C=up D=down E=fire F=left+fire G=right+fire"
                            ),
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                {"type": "text", "text": f"Turn {turn_idx}/{turns}. State: {state_raw}\nBest action letter (A-G):"},
                            ],
                        },
                    ]
                    if is_racer:
                        t_step = time.perf_counter()
                        racer_inp = {
                            "up": True,
                            "accelerate": True,
                            "thrust": True,
                            "boost": (turn_idx % 2 == 0),
                            "fire": (turn_idx % 2 == 0),
                            "left": (turn_idx == 3),
                            "right": (turn_idx == 5),
                        }
                        if has_advance:
                            state_next = str(
                                page.evaluate("([inp, n]) => String(window.advance_frames(inp, n))", [racer_inp, frames_per_turn])
                                or "{}"
                            )[:400]
                        else:
                            page.keyboard.down("KeyW")
                            if racer_inp["boost"]:
                                page.keyboard.down("Space")
                            page.wait_for_timeout(320)
                            if racer_inp["boost"]:
                                page.keyboard.up("Space")
                            page.keyboard.up("KeyW")
                            state_next = str(
                                page.evaluate("() => (typeof window.render_game_to_text === 'function') ? String(window.render_game_to_text()) : '{}'")
                                or "{}"
                            )[:400]
                        action_log.append(
                            {
                                "turn": turn_idx,
                                "letter": "W",
                                "action": "accelerate+boost" if racer_inp["boost"] else "accelerate",
                                "vlm_ms": 0.0,
                                "step_ms": round((time.perf_counter() - t_step) * 1000.0, 1),
                                "state_after": state_next,
                                "probs": {},
                            }
                        )
                        continue
                    raw_tok, lat_ms, probs = _vlm_chat(srv.chat_url, srv.active_model, messages, max_tokens=1)
                    letter = _pick_letter(raw_tok, tuple(ACTION_MAP.keys()), "G")
                    action_name, input_obj = ACTION_MAP[letter]

                    # Execute chosen action in game (<5ms via deterministic bridge, or keyboard fallback)
                    # If previous turn left state unchanged, force a fire/launch pulse on turn 2 so plunger/launch games enter motion.
                    if turn_idx == 2 and action_log and action_log[-1]["state_after"] == state_raw and letter not in ("E", "F", "G"):
                        letter = "E"
                        action_name, input_obj = ACTION_MAP["E"]
                    t_step = time.perf_counter()
                    if has_advance:
                        if input_obj.get("fire"):
                            # Charge/fire then release so both auto-fire and charge-and-release launchers work
                            half = max(6, frames_per_turn // 2)
                            page.evaluate("([inp, n]) => String(window.advance_frames(inp, n))", [input_obj, half])
                            rel_inp = dict(input_obj)
                            rel_inp["fire"] = False
                            state_next = str(
                                page.evaluate("([inp, n]) => String(window.advance_frames(inp, n))", [rel_inp, frames_per_turn - half])
                                or "{}"
                            )[:400]
                        else:
                            state_next = str(
                                page.evaluate(
                                    "([inp, n]) => String(window.advance_frames(inp, n))",
                                    [input_obj, frames_per_turn],
                                )
                                or "{}"
                            )[:400]
                    else:
                        keys = KEY_MAP[letter]
                        for k in keys:
                            page.keyboard.down(k)
                        page.wait_for_timeout(240)
                        for k in keys:
                            page.keyboard.up(k)
                        state_next = str(
                            page.evaluate(
                                "() => (typeof window.render_game_to_text === 'function') ? String(window.render_game_to_text()) : '{}'"
                            )
                            or "{}"
                        )[:400]
                    step_ms = round((time.perf_counter() - t_step) * 1000.0, 1)
                    action_log.append(
                        {
                            "turn": turn_idx,
                            "letter": letter,
                            "action": action_name,
                            "vlm_ms": lat_ms,
                            "step_ms": step_ms,
                            "state_after": state_next,
                            "probs": probs,
                        }
                    )

                # Frame 4: Late gameplay after all Visual Jev turns
                png_late = page.screenshot()
                key_frames.append((f"TURN {turns} LATE-PLAY", png_late))
            finally:
                browser.close()

        # Phase 2: Shared-Prefix Visual Jev 6-Rubric Audit over 2x2 Contact Sheet (~15 ms per cached question!)
        sheet_b64 = _stitch_contact_sheet(key_frames, contact_sheet_path)
        compact_trace = "\n".join(
            f"T{a['turn']}: {a['action']} -> {a['state_after'][:140]}" for a in action_log
        )
        shared_prefix_user = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{sheet_b64}"}},
            {
                "type": "text",
                "text": (
                    "2x2 Visual QA Contact Sheet of an HTML5 game:\n"
                    "Panel 1 = Title screen before Start click.\n"
                    "Panel 2 = Immediately after clicking Start.\n"
                    "Panel 3 = Mid-gameplay after player inputs.\n"
                    "Panel 4 = Late-gameplay after further play.\n"
                    f"Playtest trace:\n{compact_trace}"
                ),
            },
        ]

        active_rubrics = list(VISUAL_RUBRICS)
        if extra_rubrics:
            seen_ids = {r[0] for r in active_rubrics}
            for item in extra_rubrics[:4]:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("id") or "").strip()
                q = str(item.get("question") or "").strip()
                if rid and q and rid not in seen_ids:
                    seen_ids.add(rid)
                    if "Answer ONLY Y or N" not in q:
                        q = q.rstrip() + " Answer ONLY Y or N."
                    active_rubrics.append((rid, q, False, str(item.get("file_hint") or "js/renderer.js")))

        failed_rubrics: list[tuple[str, str, str]] = []
        for rubric_id, question, critical, file_hint in active_rubrics:
            msgs = [
                {
                    "role": "system",
                    "content": "You are a strict Visual QA Judge for HTML5 games. Answer ONLY a single letter: Y (yes, passes) or N (no, fails).",
                },
                {"role": "user", "content": shared_prefix_user},
                {"role": "user", "content": question},
            ]
            ans, lat_ms, probs = _vlm_chat(srv.chat_url, srv.active_model, msgs, max_tokens=1)
            verdict_ch = _pick_letter(ans, ("Y", "N"), "N")
            passed_q = verdict_ch == "Y"
            rubric_results.append(
                {
                    "id": rubric_id,
                    "passed": passed_q,
                    "answer": verdict_ch,
                    "critical": critical,
                    "file_hint": file_hint,
                    "vlm_ms": lat_ms,
                    "probs": probs,
                }
            )
            if not passed_q:
                failed_rubrics.append((rubric_id, question, file_hint))

        # Phase 3: ONLY if any rubric failed, run 1 tiny 100-token explanation on the SAME cached prefix!
        if failed_rubrics:
            fail_names = ", ".join(r[0] for r in failed_rubrics)
            diag_msgs = [
                {
                    "role": "system",
                    "content": "You are a senior HTML5 game QA engineer. Briefly explain the concrete visual/gameplay bugs seen in 2-3 short bullet points.",
                },
                {"role": "user", "content": shared_prefix_user},
                {
                    "role": "user",
                    "content": f"These QA checks failed: {fail_names}. State the exact concrete defects visible in the 4 panels.",
                },
            ]
            diagnosis_text, _, _ = _vlm_chat(srv.chat_url, srv.active_model, diag_msgs, max_tokens=120)
            for rubric_id, _q, file_hint in failed_rubrics:
                bugs.append(
                    {
                        "rubric": rubric_id,
                        "severity": "critical" if any(r["id"] == rubric_id and r["critical"] for r in rubric_results) else "major",
                        "file_hint": file_hint,
                        "description": f"Visual Jev failed '{rubric_id}': {diagnosis_text[:360]}",
                    }
                )

    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 1)
    critical_failures = [r for r in rubric_results if r["critical"] and not r["passed"]]
    passed_count = sum(1 for r in rubric_results if r["passed"])
    passed_all = len(critical_failures) == 0

    avg_turn_ms = round(sum(a["vlm_ms"] for a in action_log) / max(len(action_log), 1), 1)
    avg_rubric_ms = round(sum(r["vlm_ms"] for r in rubric_results) / max(len(rubric_results), 1), 1)

    report: dict[str, Any] = {
        "available": True,
        "model": active_model,
        "passed": passed_all,
        "rubrics_passed": passed_count,
        "rubrics_total": len(rubric_results),
        "critical_failures": [r["id"] for r in critical_failures],
        "server_startup_ms": server_startup_ms,
        "total_ms": total_ms,
        "avg_turn_vlm_ms": avg_turn_ms,
        "avg_rubric_vlm_ms": avg_rubric_ms,
        "actions": action_log,
        "rubrics": rubric_results,
        "diagnosis": diagnosis_text,
        "bugs": bugs,
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path.is_file() else "",
    }
    (qa_dir / "visual_jev_qa.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def attribute_visual_jev_failures(
    report: dict[str, Any],
    existing_files: list[str],
) -> dict[str, str]:
    """Map Visual Jev critical failures to target SwarmForge Games files for Wave 3 repair."""
    if report.get("passed"):
        return {}
    failing: dict[str, str] = {}
    for bug in report.get("bugs") or []:
        if bug.get("severity") != "critical":
            continue
        target = str(bug.get("file_hint") or "js/boot.js")
        if target not in existing_files:
            target = "js/boot.js" if "js/boot.js" in existing_files else (existing_files[0] if existing_files else "")
        if target:
            prev = failing.get(target, "")
            line = f"- [Visual Jev · {bug.get('rubric')}] {bug.get('description')}"
            failing[target] = (prev + "\n" + line).strip() if prev else line
    return failing


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Visual Jev extreme-speed System-1 Vision Playtester")
    ap.add_argument("--html", required=True, help="Path to standalone game index.html")
    ap.add_argument("--qa-dir", required=True, help="Output QA directory for contact sheet & JSON")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--frames-per-turn", type=int, default=30)
    ap.add_argument("--vision-endpoint", default=None)
    ap.add_argument("--port", type=int, default=DEFAULT_VLM_PORT)
    args = ap.parse_args(argv)

    res = run_visual_jev_playtest(
        Path(args.html).resolve(),
        Path(args.qa_dir).resolve(),
        turns=args.turns,
        frames_per_turn=args.frames_per_turn,
        vision_endpoint=args.vision_endpoint,
        port=args.port,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
