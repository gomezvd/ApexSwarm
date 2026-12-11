"""Model-level visual design directions, anti-AI-slop rules, and 2.5D/3D craft guidance.

Self-contained, zero-dependency Python 3.12 module porting and extending
`scripts/web_design_directions.py` and `scripts/web_page_quality.py` for ApexSwarm:
  - Editorial / UI / Web Design Directions (including `shrine_traditional` & `arcade_diegetic`)
    with strict `USER CONSTRAINTS ALWAYS OVERRIDE` semantics (never a rigid template).
  - 2.5D Sprite-Stacking (`Voxel Slice Extrusion`) architectural craft guide for 2D/2.5D
    action, vehicle, character, tactics, and isometric worlds.
  - 3D Three.js PBR & Lighting craft guide (PMREMGenerator sky IBL, soft radial-alpha
    CanvasTexture particles, grounded contact shadows, 55-70% viewport framing).
  - Anti-AI-slop rubric for symmetric Vision pairwise judging (`visual_judge.py`) and
    zero-overhead frontend turn detection for external coding harnesses (`tool_swarm.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

__all__ = [
    "ANTI_AI_VISUAL_JUDGE_RUBRIC",
    "CRAFT_HINT_HEADER",
    "DIRECTIONS",
    "DesignDirection",
    "SPRITE_STACKING_CRAFT_GUIDE",
    "THREEJS_PBR_CRAFT_GUIDE",
    "VERLET_CONTINUUM_CRAFT_GUIDE",
    "WEBGL_SDF_CRAFT_GUIDE",
    "build_web_craft_guidance",
    "classify_web_domain",
    "extract_active_user_prompt",
    "has_explicit_user_aesthetic",
    "infer_frontend_domain",
    "is_frontend_tool_turn",
    "select_design_direction",
    "should_recommend_sprite_stacking",
]

CRAFT_HINT_HEADER: str = "[DESIGN & VISUAL CRAFT]"


@dataclass(frozen=True)
class DesignDirection:
    key: str
    name: str
    palette: tuple[str, ...]
    fonts: str
    composition: str
    texture: str
    interaction: str
    avoid: tuple[str, ...]
    best_for: tuple[str, ...]


DIRECTIONS: tuple[DesignDirection, ...] = (
    DesignDirection(
        key="editorial_monocle",
        name="Editorial Monocle",
        palette=("#101014", "#F4F0E8", "#D6B46A", "#7E8C7A", "#D94F45"),
        fonts="serif display for headlines, neutral sans for UI/meta, mono only for labels/data",
        composition="magazine cover hierarchy, strong masthead, asymmetric feature story, dense scannable cards",
        texture="fine rules, issue labels, captions, pull quotes, source strips",
        interaction="subtle hover lifts, issue-style section anchors, readable source strips for factual pages",
        avoid=("generic card grid only", "placeholder headlines", "too many accent highlights"),
        best_for=("news", "noticias", "revista", "magazine", "article", "editorial", "report", "journal"),
    ),
    DesignDirection(
        key="tech_utility",
        name="Tech Utility",
        palette=("#0B1020", "#E6EDF7", "#4ECDC4", "#8AB4FF", "#1D2433"),
        fonts="system sans with tabular mono numerals for metrics and technical labels",
        composition="dashboard clarity, modular panels, compact headers, status chips, readable data density",
        texture="thin hairline borders, subtle grids, code/data accents, restrained state glow",
        interaction="crisp control states, compact hover/focus feedback, counters/chips only when data-backed",
        avoid=("invented metrics", "decorative terminal noise", "purple-blue trust gradients"),
        best_for=("ai", "llm", "saas", "dashboard", "metric", "tech", "technical", "arquitectura", "telemetry"),
    ),
    DesignDirection(
        key="modern_minimal",
        name="Modern Minimal",
        palette=("#FAFAF7", "#141414", "#D9E2D0", "#A7B5FF", "#E8E0D2"),
        fonts="clean sans, large calm headings, generous line height",
        composition="spacious sections, clear CTA/content rhythm, few strong blocks, intentional breathing room",
        texture="soft separators, quiet cards, precise spacing, zero decorative clutter",
        interaction="visible focus/hover states, calm state transitions only when useful",
        avoid=("empty hero with vague copy", "nested cards", "stock-looking visual placeholders"),
        best_for=("landing", "portfolio", "producto", "product", "startup", "personal", "simple", "studio"),
    ),
    DesignDirection(
        key="soft_warm",
        name="Soft Warm",
        palette=("#FFF7EE", "#2A211B", "#F08A5D", "#6A994E", "#FFD6A5"),
        fonts="rounded humanist sans, friendly headlines, readable body copy",
        composition="welcoming hero, story-led sections, warm tactile cards, clear repeated rhythm",
        texture="gentle elevation shadows, warm surfaces, organic spacing, crisp vector/CSS accents",
        interaction="gentle transitions, friendly tactile button states without clutter",
        avoid=("corporate dashboard styling", "beige monotone wash", "generic wellness filler"),
        best_for=("cafe", "cafeteria", "restaurant", "educacion", "nino", "niño", "familia", "wellness", "bakery"),
    ),
    DesignDirection(
        key="brutalist_signal",
        name="Brutalist Signal",
        palette=("#050505", "#F7F7F2", "#39FF14", "#FF3B30", "#BDBDBD"),
        fonts="bold grotesk or condensed sans, mono micro-labels, oversized tabular numerals",
        composition="high-contrast blocks, hard architectural edges, visible grid, poster-like hierarchy",
        texture="thick rules, ticker strips, raw coordinate/spec labels, deliberate tension",
        interaction="crisp toggles, scanline/kinetic motion only when thematic, high-contrast focus rings",
        avoid=("random neon everywhere", "unreadable bloom", "default rounded SaaS cards"),
        best_for=("neon", "cyberpunk", "poster", "experimental", "brutal", "brutalist", "led", "rain", "synthwave"),
    ),
    DesignDirection(
        key="dark_optical_lab",
        name="Gallery Obsidian Optics & Observatory",
        palette=("#07080C", "#0D121D", "#ECE8DF", "#E5B567", "#58B8B0"),
        fonts="refined editorial serif or clean grotesk headings paired with crisp tabular mono (`SF Mono`) >=11px",
        composition="full-bleed dark gallery/observatory stage with luminous spectral caustics or engraved antique-brass astrolabe rings and floating translucent smoked-glass HUD placards/docks",
        texture="deep obsidian/Prussian navy depth, 1px hairline brass/glass borders, Fresnel specular rims, additive polychromatic light dispersion",
        interaction="direct dragging of optical crystal lenses/prisms/emitters or interactive orbital epoch scrubbing with live numerical Kepler/Snell telemetry",
        avoid=("bright white/beige outer page framing optical light", "single thin laser line missing lenses", "blurry low-res color blobs", "unstyled browser blue range sliders", "empty date inputs causing NaN"),
        best_for=("optica", "óptica", "caustica", "cáustica", "causticas", "cáusticas", "dispersion", "dispersión", "prisma", "refraccion", "refracción", "interferencia", "astrolabio", "astronomico", "astronómico", "observatorio", "efemerides", "efemérides", "kepler", "celestial", "cartografico", "cartográfico"),
    ),
    DesignDirection(
        key="industrial_braun",
        name="Industrial Braun / Teenage Engineering",
        palette=("#E5E1D8", "#EFECE4", "#1E1F22", "#E04F1A", "#2E7D58"),
        fonts="precision grotesk sans (`Helvetica Neue`, `Avenir Next`) + crisp tabular mono (`SF Mono`) for hardware markings",
        composition="machined anodized ceramic/aluminum hardware unit centered in viewport, recessed matte-black CRT oscilloscope bezel, tactile rotary encoders, 4x16 step matrix, and playable keyboard deck",
        texture="machined 1px specular bevels, subtle speaker-grille dot matrix, matte physical keycaps, zero neon glow",
        interaction="draggable rotary encoders, clickable sequencer pads, playable keyboard + computer keys, live Web Audio API synthesis + animated waveform/Lissajous scope even on standby",
        avoid=("dark-navy neon cyan/purple slop", "empty black spectrum boxes", "flat dead oscilloscope lines", "microscopic <11px labels"),
        best_for=("dieter rams", "braun", "teenage engineering", "sintetizador", "synthesizer", "instrumento", "web audio", "secuenciador", "diseno industrial", "diseño industrial"),
    ),
    DesignDirection(
        key="gallery_archival",
        name="Archival Gallery / Swiss Exhibition",
        palette=("#F3EFE6", "#EBE5D8", "#141311", "#D6361C", "#2B445E"),
        fonts="authoritative grotesk display (`Helvetica Neue`) paired with editorial serif (`Iowan Old Style`, `Baskerville`, Georgia) and tabular mono (`SF Mono`) >=11px",
        composition="integrated full-viewport architectural CSS Grid (masthead + curated side index rail + framed interactive exhibition stage with Swiss registration hairlines + precision control/telemetry rail + colophon)",
        texture="warm archival/washi paper ground, 1px hairline rules, hanko/vermilion focal accent, generous intentional negative space without empty orphan cards",
        interaction="direct pointer modulation of kinetic offscreen glyph slicing / Moiré / shear or connected organic brush canopies fully bloomed at Frame 0",
        avoid=("plain bouncing text in empty void", "disconnected floating twig segments", "growth=0 bare stick on load", "orphan neo-brutalist boxes", "microscopic <11px labels"),
        best_for=("tipografia", "tipografía", "cinetica", "cinética", "reticula suiza", "retícula suiza", "swiss", "museo", "galeria", "galería", "washi", "sumi", "herbario", "botanico", "botánico", "arte generativo"),
    ),
    DesignDirection(
        key="swiss_data",
        name="Swiss Data",
        palette=("#F7F7F2", "#151515", "#0057FF", "#FFB000", "#D9D9D2"),
        fonts="grotesk sans for headings/body, mono labels, large tabular numerals for quantitative data",
        composition="strict modular grid, optical alignment, data-first hierarchy, compact explanatory panels",
        texture="1px hairline rules, numbered sections, understated legends, zero ornamental gradients",
        interaction="precise hover/focus states, sortable/comparative table & chart states",
        avoid=("decorative gradients", "loose alignment", "fake unlabelled KPIs"),
        best_for=("data", "datos", "analytics", "analitica", "benchmark", "bench", "tabla", "comparison", "financial", "finance"),
    ),
    DesignDirection(
        key="cinematic_shadow",
        name="Cinematic Shadow",
        palette=("#0A0A0B", "#ECE8DF", "#C1121F", "#34343A", "#8A8F98"),
        fonts="sharp display serif or condensed sans for headlines, clean readable sans for body",
        composition="dramatic framed first viewport, deep chiaroscuro contrast, staged editorial/scene reveal",
        texture="layered shadow planes, sharp dividers, caption plates, restrained crimson/amber key accent",
        interaction="measured emphasis transitions, crisp focus rings, unobtrusive corner chrome",
        avoid=("low-contrast text", "muddy blurred backgrounds", "generic dark-navy SaaS pill headers"),
        best_for=("security", "seguridad", "dramatic", "cinematic", "investigacion", "dark", "oscuro", "noir"),
    ),
    DesignDirection(
        key="shrine_traditional",
        name="Shrine Traditional",
        palette=("#131110", "#F5EFE4", "#C83E2B", "#D4A853", "#4A5D4E"),
        fonts="refined serif/mincho display headlines, clean humanist sans UI, tabular numerals for counters",
        composition="architectural poise with organic asymmetry, framed focal sanctuary/subject, discreet corner plates",
        texture="washi/woodblock hairline rules, lacquer vermilion & hinoki warmth, soft warm lantern glow",
        interaction="calm deliberate hover/focus states, warm gold/vermilion active accents, unobstructed scene view",
        avoid=("dark-navy SaaS rounded-pill headers", "purple-blue tech gradients", "generic corporate card chrome"),
        best_for=(
            "shrine",
            "pagoda",
            "torii",
            "temple",
            "zen",
            "sakura",
            "kyoto",
            "japanese",
            "edo",
            "samurai",
            "ronin",
            "lantern",
            "traditional",
            "bamboo",
            "ink",
        ),
    ),
    DesignDirection(
        key="arcade_diegetic",
        name="Arcade Diegetic",
        palette=("#090C12", "#F2F5FA", "#FFB703", "#00E5FF", "#FF3366"),
        fonts="condensed geometric display callouts, crisp UI sans, monospace tabular-nums for score/wave/speed",
        composition="full-bleed playfield priority, diegetic corner/bezel telemetry HUD, zero web-navbar chrome",
        texture="chamfered HUD brackets, grounded cast shadows, crisp hit-flashes, layered parallax/arena depth",
        interaction="snappy 60fps input response, tactile active/pressed controls, clear wave/combo/cooldown states",
        avoid=("cookie-cutter dark-navy pill bars", "ctx.arc stick-figure programmer art", "HUD overlapping playfield"),
        best_for=(
            "arcade",
            "top down",
            "twin stick",
            "shooter",
            "shmup",
            "racer",
            "racing",
            "drift",
            "bullet hell",
            "roguelike",
            "arena",
            "tactics",
            "turret",
            "mech",
            "starfighter",
            "spaceship",
            "highscore",
            "high score",
        ),
    ),
    DesignDirection(
        key="broadsheet_press",
        name="Broadsheet Press",
        palette=("#FFF1E5", "#1C1917", "#990F3D", "#0D7680", "#F2DFCE"),
        fonts="classic newsprint serif (`Iowan Old Style`, Georgia, serif) for headlines & body, crisp sans for decks/meta, tabular mono for figures",
        composition="Financial Times / Economist masthead with double rule, multi-column feature lead, sidebar brief, structured comparative tables",
        texture="warm newsprint paper surface, crisp 1px ink dividers, burgundy/teal editorial accents, zero glowing SaaS cards",
        interaction="clean section jump nav, understated underline links, crisp table row highlights",
        avoid=("dark-navy SaaS dark mode", "neon cyan accents", "rounded generic pill headers"),
        best_for=("economy", "economia", "economic", "economicas", "banking", "banca", "markets", "mercados", "geopolitics", "policy", "press", "dossier"),
    ),
    DesignDirection(
        key="academic_monograph",
        name="Academic Monograph",
        palette=("#FCFBF7", "#18181B", "#1E40AF", "#B45309", "#EFECE4"),
        fonts="book serif (`Charter`, `Baskerville`, Georgia, serif) for prose, `SF Mono`/monospace for algorithms/complexity/citations, clean sans for captions",
        composition="Edward Tufte / Nature monograph layout: generous reading measure (65ch), numbered sections, callout proof/caveat boxes, crisp quantitative tables",
        texture="archival ivory paper, fine academic rules, muted Prussian blue & amber annotations, zero marketing hero clutter",
        interaction="clickable footnote/reference anchors, clean collapsible technical appendices, zero distracting animations",
        avoid=("dark cyberpunk themes", "rounded startup cards", "flashy gradients", "marketing CTAs"),
        best_for=("quantum", "cuantico", "cuanticos", "algorithm", "algoritmo", "rsa", "cryptography", "criptografia", "paper", "scientific", "ciencia", "arxiv", "math", "physics"),
    ),
    DesignDirection(
        key="botanical_atelier",
        name="Botanical Atelier",
        palette=("#F5F2EB", "#1B3B2B", "#C88A2E", "#5B7A62", "#E7E1D3"),
        fonts="refined humanist serif (`Athelas`, Palatino, serif) paired with `Optima`/`Avenir Next` sans and subtle tracked caps",
        composition="gallery-like editorial rhythm, generous margins, framed focal plates, organic balance",
        texture="unbleached linen paper, deep forest ink, warm ochre highlights, tactile fine hairline borders",
        interaction="calm measured hover transitions, tactile framed buttons, unhurried scroll pacing",
        avoid=("sterile corporate blue", "generic SaaS grids", "high-saturation neon"),
        best_for=("nature", "naturaleza", "botanical", "sustainability", "sostenibilidad", "architecture", "arquitectura", "museum", "museo", "art", "arte", "travel", "viajes"),
    ),
)

SPRITE_STACKING_CRAFT_GUIDE: str = (
    "2.5D SPRITE-STACKING CRAFT (VOXEL SLICE EXTRUSION):\n"
    "- Slice Stacks: render heroes, vehicles, enemies, turrets, trees, and props as vertical stacks of 10-20 horizontal 2D slices (`z = 0..H-1`) — NEVER flat `ctx.arc`/`ctx.lineTo` stick-figures.\n"
    "- Subpixel Extrusion: step slices by `sliceStep = 0.55 * scale` (stamping twice or at subpixel vertical offset `-z * sliceStep`) for solid silhouettes with zero 'sliced bread' gaps.\n"
    "- Bake-Time Normal Rim-Light + AO: darken lower slices (`ao = 0.68 + 0.32 * (z / totalSlices)`) and rim-shade along light `(lx, ly)` via 2D alpha neighbor diffs (`alpha(x-1,y) - alpha(x+1,y)`), plus crisp white `hitFlash` (`flash = 0..1`) on damage.\n"
    "- OffscreenCanvas 32-Angle Cache (`angleCache[0..31]`): pre-bake rotated stacks at boot (<15ms) so runtime costs 1 `ctx.drawImage()` per entity at 60 FPS.\n"
    "- Ground Shadow + Global Y-Sort: stamp a skewed dark `z=0` silhouette offset by `(lightX, lightY)` BEFORE Y-sorting all entities by base `y` (Painter's Algorithm)."
)

THREEJS_PBR_CRAFT_GUIDE: str = (
    "3D MUSEUM CRAFT SYSTEM — THREE.JS r187 ESM, PBR/IBL, CURVED PROCEDURAL GEOMETRY & LOCALIZED HUD:\n"
    "- Mandatory Offline-Safe Three.js r187 ESM Importmap & Physical Renderer:\n"
    "  * Use `<script type=\"importmap\">` mapping `\"three\": \"https://unpkg.com/three@0.187.0/build/three.module.min.js\"` and "
    "`\"three/addons/\": \"https://unpkg.com/three@0.187.0/examples/jsm/\"`, importing `OrbitControls` (`three/addons/controls/OrbitControls.js`) "
    "and `RoomEnvironment` (`three/addons/environments/RoomEnvironment.js`).\n"
    "  * ALWAYS initialize studio IBL via `THREE.PMREMGenerator` + `RoomEnvironment` (`scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture`), "
    "`renderer.toneMapping = THREE.ACESFilmicToneMapping` (`toneMappingExposure = 1.12..1.35`), and `renderer.shadowMap.enabled = true` (`THREE.PCFSoftShadowMap`, 2048x2048). "
    "Calibrate directional key, rim, and hemisphere light intensities for r187 physical lighting (`decay=2`) so polished metals/wood/water NEVER crush to pitch-black.\n"
    "- Analytical Grounding, Y-Stack Contacts & Zero-Collision Discipline:\n"
    "  * Derive EVERY terrain-seated structure, tree, boulder, lamp, and prop Y-coordinate from one shared analytical `getGroundY(x, z)` heightfield or explicit stacked contact heights (`baseY + height`) — ZERO floating air gaps, ZERO interpenetrating roofs/bridges/gears, and ALWAYS call `geo.center()` on symmetric `ExtrudeGeometry`.\n"
    "  * Mount dioramas cleanly on a beveled museum plinth or cohesive sculpted terrain/floating-island underside with continuous cutaway skirts.\n"
    "- Curved & Procedural Museum Craft (STRICTLY BANNED PRIMITIVE ANTI-PATTERNS):\n"
    "  * BANNED: flat 4-sided `CylinderGeometry(..., 4)` or bare `ConeGeometry` roofs, lollipop `IcosahedronGeometry`/`SphereGeometry` tree blobs on straight sticks, "
    "cone-spike grass, boxy `BoxGeometry` ship hulls, hemispherical `SphereGeometry` mushroom-cap sails, disconnected floating planets/tiers, flat solid monochrome sky, or untextured square `Points` rain/dust.\n"
    "  * Architecture & Sweeping Roofs: sculpt subdivided curved *sori* / hipped eaves via vertex-displaced `BufferGeometry`/`PlaneGeometry` with upturned corners, brackets, radiating rafters, turned finials (`LatheGeometry`), and glowing mullioned windows.\n"
    "  * Organic Trees, Foliage & Reefs: build gnarled multi-order tapered trunks/branches/corals via `CatmullRomCurve3` + `TubeGeometry`, crowned strictly at branch tips by volumetric botanical clusters and curved grass blades via `InstancedMesh`.\n"
    "  * Mechanisms, Horology & Vessels: build true involute toothed spoked gears (`ExtrudeGeometry` rotated `rotation.x = -Math.PI/2` for coaxial horizontal XZ meshing) seated at exact pitch-radius meshing (`r1 + r2`), `LatheGeometry` pedestals/cannons/lanterns, lofted curved planked ship hulls with tall buoyant bulwarks, translucent cutaway fluid walls, and wind-bellied vertically curved canvas sails (`PlaneGeometry` displaced along wind normal).\n"
    "  * Procedural PBR Textures & Atmosphere: author 3–6 `256x256`/`512x512` `CanvasTexture` PBR maps (`map` + `bumpMap` + `roughnessMap` + soft `radial-gradient` `alphaMap` masks for puddles, decals, and round drifting particle sprites) plus custom GLSL `ShaderMaterial` gradient sky dome (sun/moon/stars) and animated water/waves/caustics.\n"
    "- Exact `Box3` 8-Corner Auto-Framing (`hero_clipped = false`):\n"
    "  * Compute `new THREE.Box3().setFromObject(heroGroup)` and project all 8 bounding corners to solve camera distance so the entire hero (spires, masts, plinth/island underside) fits cleanly inside NDC `[-0.86, +0.86]` with 10–15% breathing margin.\n"
    "- Ultra-Minimalist Localized Editorial HUD (`>= 88%` Open Viewport) & Telemetry Hook:\n"
    "  * Place ONLY a refined floating corner title and a compact smoked-glass preset/mode control pill (`<= 12%` viewport coverage, APCA Lc >= 55, custom-styled `<input type=\"range\">` sliders) in the EXACT language of the user prompt (100% Spanish when prompted in Spanish — zero English drift!).\n"
    "  * Expose `window.__APEX_3D__ = { renderer, scene, camera, controls, heroGroup, setPreset }` immediately after initialization."
)

VERLET_CONTINUUM_CRAFT_GUIDE: str = (
    "2D VERLET CONTINUUM & SOFT-BODY PHYSICS CRAFT:\n"
    "- Sub-Stepped Position-Based Verlet (`api.verlet.createWorld({ gravity, damping, substeps: 6 })`): integrate points and relax stick constraints (`addStick(pA, pB, stiffness, tearDist)`) across 5-8 substeps so cloth, suspension bridges, ropes, chains, and tentacles never explode or tunnel.\n"
    "- Interactive Tearing, Wind & Strain Shading: apply turbulent wind (`applyWind(fx, fy, turbulence, elapsed)`), let pointer drag/slice pin or sever high-tension sticks (`tearDist`), and shade continuum ribbons/quads by strain tension and surface normal."
)

WEBGL_SDF_CRAFT_GUIDE: str = (
    "WEBGL2 PROCEDURAL SDF RAYMARCHING & NATURAL PHYSICAL OPTICS CRAFT:\n"
    "- True Cosmic / Atmospheric Backgrounds: for space/astrophysics, `getBackground(rd, t)` MUST render deep pitch-black cosmos (`vec3(0.004, 0.007, 0.018)`) with subtle cool/warm starlight and faint dust — NEVER muddy brown/taupe `PAL_BG` fog!\n"
    "- Separate Solid SDFs from Translucent Gas Volumes: keep ONLY solid surfaces in opaque `mapScene` hits; integrate gaseous accretion disks, nebulae, clouds, and plasma as smooth continuous 3D density fields (`rho(p)` = radial ring profile * Gaussian vertical falloff `exp(-abs(p.y)*14.0)` * multi-octave FBM spiral filaments — NEVER hard opaque `smin` shells with plastic stair-stepped rings!).\n"
    "- Physical Blackbody & Radiative Transfer (`renderRay`): accumulate `glow += trans * blackbodyCol * rho * stepLen; trans *= exp(-rho * stepLen);` (continuous Planckian spectrum from deep crimson-red outer gas -> incandescent white-gold innerphoton ring -> cool sapphire-blue Doppler approaching side; `r < rHorizon -> surfaceCol = vec3(0.0); break;`), pinpoint sub-cell stars (`smoothstep(0.13, 0.0, length(fract(rd*190.0)-0.5))`), and `return surfaceCol * trans + glow;`."
)

ANTI_AI_VISUAL_JUDGE_RUBRIC: str = (
    "Visual Craft & Anti-AI-Slop Rubric:\n"
    "- Penalize cookie-cutter AI tells & HUD clutter: full-width opaque header/footer banners, dual left+right sidebars covering >18% of a 3D canvas, generic purple-blue SaaS gradients, emoji-as-icons, and any overlapping text/controls.\n"
    "- 2D/2.5D Games & Worlds: strongly prefer volumetric 2.5D sprite-stacked or richly shaded multi-part sprites with grounded cast shadows, Y-sorted depth, and sub-stepped Verlet continuum physics over flat programmer-art `ctx.arc` circles, stick-figures, or bare rectangles (unless flat minimalism was requested).\n"
    "- 3D Scenes & Dioramas (Three.js r187 Museum Standard): HEAVILY PENALIZE: (1) primitive-slop geometry (lollipop `IcosahedronGeometry`/`SphereGeometry` trees, bare `ConeGeometry` or flat 4-sided pyramid pagoda roofs, boxy hulls, hemispherical mushroom-cap sails, cone-spike grass), (2) missing `PMREMGenerator` / `RoomEnvironment` IBL causing crushed pitch-black unlit metals/surfaces, (3) clipped hero crowns/masts/plinth undersides (`hero_clipped=true`), floating air gaps, or interpenetrating collisions/z-fighting, (4) flat monochrome sky backgrounds or dead/static presets, and (5) oversized sidebars/topbars (>16% viewport coverage) or English HUD labels on Spanish prompts. Strongly reward: unobstructed 3/4 `Box3`-framed museum composition (10-15% breathing margin), curved procedural `BufferGeometry`/`ExtrudeGeometry`/`TubeGeometry`/`LatheGeometry`/`InstancedMesh` craft, procedural `CanvasTexture` PBR maps + GLSL sky/water shaders, `PMREMGenerator` + `RoomEnvironment` IBL + `ACESFilmicToneMapping`, and an ultra-minimalist localized corner HUD (>=88% open canvas).\n"
    "- Editorial & UI: prefer bespoke typographic hierarchy, `tabular-nums` data alignment, intentional 4-layer surface tokens, and crisp interactive controls over generic template card grids."
)

_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")

_EXPLICIT_AESTHETIC_RE = re.compile(
    r"(?:\bpalette\b|\bpaleta\b|\bcolors?\b|\bcolores\b|\bcolor\s+scheme\b"
    r"|\btypography\b|\btipograf[ií]a\b|\bfont[-\s]?family\b|\btypeface\b"
    r"|\bminimalist(?:a)?\b|\bbrutalist(?:a)?\b|\bglassmorphism\b|\bneumorphism\b"
    r"|\bsynthwave\b|\bvaporwave\b|\bcyberpunk\b|\bpixel[\s-]*art\b|\bbauhaus\b"
    r"|\bart\s+deco\b|\bmonochrome\b|\bpastel\b|\bretro\b|\baesthetic\b"
    r"|\bestilo\b|\bstyle\s*:|\bin\s+the\s+style\s+of\b|\bsimilar\s+a\b)",
    re.IGNORECASE,
)

_EXPLICIT_3D_RE = re.compile(
    r"(?:\bthree\.?js\b|\bwebgl2?\b|\bbabylon\.?js\b|\bplaycanvas\b|\ba-frame\b"
    r"|\borbit\s*controls?\b|\bmeshstandardmaterial\b|\bpmremgenerator\b"
    r"|\bglsl\b|\braymarch(?:ing)?\b|\b(?:vertex|fragment)\s+shader\b"
    r"|(?<!2\.5)(?<!pseudo[\s_-])(?<!faux[\s_-])\b3d\b)",
    re.IGNORECASE,
)

_EXPLICIT_SPRITE_STACK_RE = re.compile(
    r"(?:\bsprite[\s_-]*stack(?:ing|ed|s)?\b|\bvoxel[\s_-]*slice(?:s|d)?\b"
    r"|\b2\.5\s*d\b|\b(?:pseudo|faux)[\s_-]*3d\b)",
    re.IGNORECASE,
)

_FLAT_MINIMAL_EXCLUSION_RE = re.compile(
    r"(?:\btetris\b|\b2048\b|\bsudoku\b|\bminesweeper\b|\bwordle\b|\bcrossword\b"
    r"|\bchess\b|\bcheckers\b|\bothello\b|\breversi\b|\bgo\s+board\b|\bmahjong\b"
    r"|\bsolitaire\b|\bblackjack\b|\bpoker\b|\btic[\s_-]*tac[\s_-]*toe\b"
    r"|\bconnect\s*(?:four|4)\b|\bpong\b|\bbreakout\b|\barkanoid\b|\bbrick[\s_-]*breaker\b"
    r"|\bmatch[\s_-]*3\b|\bbejeweled\b|\bnonogram\b|\bpicross\b|\bmemory\s+card\b"
    r"|\btrivia\b|\bquiz\b|\btyping\s+(?:game|test|tutor)\b"
    r"|\bflat\s+2d\b|\bminimalist\s+2d\b|\bascii\s+game\b|\btext[\s_-]*based\b)",
    re.IGNORECASE,
)

_PURE_UI_DATA_EXCLUSION_RE = re.compile(
    r"(?:\bdashboard\b|\bfinancial\b|\bfinance\b|\banalytics\b|\bspreadsheet\b"
    r"|\bkanban\b|\bcalendar\b|\btodo\b|\bcalculator\b|\binvoice\b|\bmortgage\b"
    r"|\bpricing\b|\blanding\s+page\b|\bportfolio\b|\bmagazine\b|\bnewsletter\b"
    r"|\bblog\b|\bcrm\b|\badmin\s+panel\b|\bcheckout\b|\bform\s+builder\b)",
    re.IGNORECASE,
)

_STRONG_SPRITE_WORLD_RE = re.compile(
    r"(?:\btop\s+down\b|\btwin\s+stick\b|\bisometric\b|\bshooter\b|\bshmup\b"
    r"|\bbullet\s+hell\b|\bracer\b|\bracing\b|\bdrift(?:ing)?\b|\bkart\b"
    r"|\broguelike\b|\broguelite\b|\bdungeon\s+crawler\b|\barena\b|\btactics\b"
    r"|\btactical\s+rpg\b|\btower\s+defense\b|\bbrawler\b|\bslasher\b"
    r"|\bhack\s+and\s+slash\b|\btank\s+battle\b|\bdogfight\b|\bboss\s+fight\b"
    r"|\bronin\b|\bsamurai\b|\bninja\b|\bmech\b|\bstarfighter\b|\bcity\s+builder\b)",
    re.IGNORECASE,
)

_ENTITY_NOUN_RE = re.compile(
    r"(?:\barcade\b|\btank\b|\bturret\b|\bvehicle\b|\bcar\b|\btruck\b|\bhovercraft\b"
    r"|\bspaceship\b|\bhelicopter\b|\bpirate\b|\bknight\b|\bwarrior\b|\bwizard\b"
    r"|\bzombie\b|\bmonster\b|\bdragon\b|\bdungeon\b|\bvillagers?\b|\bkingdom\b|\bcolony\b)",
    re.IGNORECASE,
)

_GAME_WORLD_CONTEXT_RE = re.compile(
    r"(?:\bgame\b|\bgameplay\b|\bcanvas\b|\bplay(?:able)?\b|\bdrive\b|\bdriving\b"
    r"|\bpilot\b|\bsteer(?:ing)?\b|\bcombat\b|\bfight(?:ing)?\b|\bbattle\b"
    r"|\bshoot(?:ing)?\b|\bwaves?\b|\benemies\b|\bsurvival\b|\brpg\b|\bworld\b"
    r"|\bscene\b|\bsimulator\b|\bexplore\b)",
    re.IGNORECASE,
)

_FRONTEND_FILE_EXT_RE = re.compile(
    r"(?<![\w/.-])[\w./-]+\.(?:html?|css|scss|sass|less|tsx|jsx|vue|svelte|astro|svg)\b",
    re.IGNORECASE,
)

_BACKEND_ONLY_FILE_EXT_RE = re.compile(
    r"(?<![\w/.-])[\w./-]+\.(?:py|pyi|rs|go|c|cc|cpp|h|hpp|java|kt|rb|php|sql|sh|zsh|bash|toml|ya?ml|ini|cfg)\b",
    re.IGNORECASE,
)

_FRONTEND_CONCEPT_RE = re.compile(
    r"(?:\bhtml5?\b|\bcss3?\b|\btailwind(?:css)?\b|\breact\b|\bnext\.?js\b|\bvue\b"
    r"|\bsvelte\b|\bastro\b|\btsx\b|\bjsx\b|\bsvg\b|\bcanvas\s*2d\b|\bhtml5?\s+canvas\b"
    r"|\bthree\.?js\b|\bwebgl2?\b|\bweb\s*(?:page|app|site|game|ui)\b|\bwebpage\b"
    r"|\blanding\s+page\b|\bmicrosite\b|\bfrontend\b|\bfront-end\b"
    r"|\bui\s+(?:component|design|layout|panel|kit)\b|\binteractive\s+(?:dashboard|simulation|canvas|game)\b"
    r"|\b(?:glsl|raymarch(?:ing)?|mandelbulb|fragment\s+shader|signed\s+distance|black\s+hole|accretion\s+disk)\b"
    r"|\b(?:2d|2\.5d|3d|browser|arcade|canvas|isometric|top-down|top\s+down)\s+(?:game|racer|shooter|arena|scene|diorama)\b)",
    re.IGNORECASE,
)

_FRONTEND_WRITE_INTENT_RE = re.compile(
    r"(?:\bcreate\b|\bbuild\b|\bdesign\b|\bwrite\b|\bmake\b|\bimplement\b"
    r"|\bdevelop\b|\bgenerate\b|\bupdate\b|\bedit\b|\bmodify\b|\brefactor\b"
    r"|\bstyle\b|\bredesign\b|\bpolish\b|\bfix\b|\badd\b|\brender\b|\bscaffold\b"
    r"|\bcrea(?:r)?\b|\bconstruye\b|\bdise[ñn]a\b|\bhaz\b)",
    re.IGNORECASE,
)

_READ_ONLY_INTENT_RE = re.compile(
    r"^\s*(?:read|explain|summarize|describe|inspect|list|search|grep|find|show|what\s+does|how\s+does|why\s+does)\b",
    re.IGNORECASE,
)

_BACKEND_DOMINANT_RE = re.compile(
    r"(?:\bpytest\b|\bunittest\b|\bcargo\s+(?:test|build|check)\b|\bgo\s+test\b"
    r"|\blru[\s_-]*cache\b|\bfastapi\b|\bflask\b|\bdjango\b|\bsqlalchemy\b"
    r"|\bargparse\b|\bgrpc\b|\basyncio\b|\bmultiprocessing\b|\bthreading\b"
    r"|\bdockerfile\b|\bkubernetes\b|\bgit\s+(?:status|diff|log|commit)\b)",
    re.IGNORECASE,
)

_WRITE_CAPABLE_TOOL_SUBSTRS: tuple[str, ...] = (
    "write",
    "create",
    "edit",
    "patch",
    "replace",
    "save",
    "update",
    "insert",
    "apply",
)

_SHELL_TOOL_NAMES: frozenset[str] = frozenset(
    {"bash", "sh", "shell", "exec", "execute", "run_command", "terminal", "cmd"}
)

_PATH_ARG_KEYS: tuple[str, ...] = ("path", "file_path", "target_file", "filename", "filePath", "file")


def _normalize_tokens(text: str) -> str:
    return re.sub(r"[_/\\-]+", " ", (text or "").lower())


def _direction_marker_matches(lower_raw: str, lower_norm: str, marker: str) -> bool:
    m = marker.lower()
    if " " in m:
        return m in lower_raw or m in lower_norm
    if len(m) <= 4:
        pat = rf"\b{re.escape(m)}\b"
        return bool(re.search(pat, lower_norm))
    return m in lower_raw or m in lower_norm


def select_design_direction(prompt: str) -> DesignDirection:
    """Deterministically pick the strongest default `DesignDirection` for `prompt`."""
    lower_raw = (prompt or "").lower()
    lower_norm = _normalize_tokens(lower_raw)
    default_dir = DIRECTIONS[2]  # modern_minimal
    best = default_dir
    best_score = 0
    for direction in DIRECTIONS:
        score = sum(1 for marker in direction.best_for if _direction_marker_matches(lower_raw, lower_norm, marker))
        if score > best_score:
            best = direction
            best_score = score
    return best


def has_explicit_user_aesthetic(prompt: str) -> bool:
    """Return True when the user explicitly specified colors, hex codes, fonts, or a style."""
    text = prompt or ""
    return bool(_HEX_COLOR_RE.search(text) or _EXPLICIT_AESTHETIC_RE.search(text))


_EXPLICIT_POLYGON_3D_RE = re.compile(
    r"(?:\bthree\.?js\b|\bbabylon\.?js\b|\bplaycanvas\b|\ba-frame\b"
    r"|\bmeshstandardmaterial\b|\bpmremgenerator\b|\borbit\s*controls?\b"
    r"|\bpolygon(?:al)?\s+(?:3d\s+)?scene\b|\bdiorama\b|\bpagoda\b|\bgalleon\b|\borrery\b)",
    re.IGNORECASE,
)

_EXPLICIT_2D_GAME_DOMAIN_RE = re.compile(
    r"(?:\b2d\s+(?:game|canvas|arcade|shooter|platformer|arena)\b|\bcanvas\s*2d\b"
    r"|\bhtml5?\s+canvas\s+game\b|\bsprite[\s_-]*stack(?:ing|ed|s)?\b|\b2\.5\s*d\b"
    r"|\btetris\b|\barkanoid\b|\bbreakout\b|\bsnake\b|\bpong\b|\bpac-?man\b"
    r"|\bflappy\b|\basteroids\b|\binvaders\b|\bgalaga\b|\bshmup\b|\bbullet\s*hell\b"
    r"|\bplatformer\b|\broguelike\b|\btower\s*defense\b|\bminesweeper\b|\b2048\b"
    r"|\btop[\s_-]*down\b|\btwin[\s_-]*stick\b)",
    re.IGNORECASE,
)

_SHADER_SDF_RE = re.compile(
    r"(?:\bblack\s*holes?\b|\bschwarzschild\b|\bkerr\s+(?:metric|black\s*hole)\b"
    r"|\bevent\s+horizon\b|\bgravitational\s+lensing\b|\baccretion\s+disks?\b"
    r"|\bray\s*march(?:ing|ed|er)?\b|\bsphere\s+trac(?:ing|er)\b"
    r"|\bsdfs?\b|\bsigned\s+distance\s+(?:fields?|functions?)\b"
    r"|\bmandelbulb\b|\bmandelbox\b|\bmenger\s+sponge\b|\bquaternion\s+julia\b"
    r"|\b(?:glsl|webgl2?|shader|raymarched|volumetric|3d)\s+fractals?\b"
    r"|\bfractals?\s+(?:shader|explorer|raymarcher|sdf|world)\b"
    r"|\bmetaballs?\b|\bnebulae?\b|\bgalax(?:y|ies)\b"
    r"|\b(?:ocean|water|sea)\s+caustics?(?:\s+shaders?)?\b|\bcaustics?\s+shaders?\b"
    r"|\b(?:plasma|lava|magma)\s+shaders?\b"
    r"|\bglsl\b|\bfragment\s+shaders?\b|\bshadertoy\b"
    r"|\bshader\s+(?:worlds?|labs?|scenes?|art|sandbox|studio|visualizers?)\b)",
    re.IGNORECASE,
)

_STRONG_3D_SCENE_RE = re.compile(
    r"(?:\bthree\.?js\b|\bwebgl2?\b|\b3d\b|\bdiorama\b|\bpagoda\b|\bgalleon\b"
    r"|\bpbr\b|\borbit\s*controls?\b|\bisometric\s+3d\b|\borrery\b"
    r"|\b(?:vertex|fragment)\s+shader\b)",
    re.IGNORECASE,
)
_STRICT_3D_NO_BARE_WEBGL_RE = re.compile(
    r"(?:\bthree\.?js\b|\b3d\b|\bdiorama\b|\bpagoda\b|\bgalleon\b"
    r"|\bpbr\b|\borbit\s*controls?\b|\bisometric\s+3d\b|\borrery\b"
    r"|\b(?:vertex|fragment)\s+shader\b)",
    re.IGNORECASE,
)
_OPTIONAL_WEBGL_BG_RE = re.compile(
    r"(?:canvas\s+webgl2?\s+(?:o|or|/)\s+canvas\s*2d|canvas\s*2d\s+(?:o|or|/)\s+(?:canvas\s+)?webgl2?|html5\s*/\s*webgl2?)",
    re.IGNORECASE,
)

_VERLET_CONTINUUM_RE = re.compile(
    r"(?:\bverlet\b|\bcloth\b|\bfabric\b|\bcurtain\b|\btearable\b"
    r"|\bsuspension\s+bridge\b|\brope\s+(?:physics|simulation|bridge)\b"
    r"|\bsoft[\s_-]*body\b|\btentacles?\b|\bchain\s+(?:physics|simulation)\b"
    r"|\bpendulum\s+chain\b|\bspring[\s_-]*mass\b)",
    re.IGNORECASE,
)


def _is_shader_sdf_prompt(text: str) -> bool:
    if not text or _EXPLICIT_POLYGON_3D_RE.search(text) or _EXPLICIT_2D_GAME_DOMAIN_RE.search(text):
        return False
    if re.search(r"\bgame\b", text, re.IGNORECASE) and not re.search(
        r"\b(?:not\s+a\s+game|ray\s*march(?:ing)?|glsl|sdf|fragment\s+shader)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return bool(_SHADER_SDF_RE.search(text))


def classify_web_domain(prompt: str) -> str:
    """Classify a web synthesis prompt into `'shader_sdf'`, `'3d_scene'`, `'game_2d'`, or `'interactive_app'`."""
    text = re.sub(r"\n*\[Deliver as [^\]]+\]\s*$", "", (prompt or "").strip(), flags=re.IGNORECASE).strip()
    if not text:
        return "interactive_app"
    if _is_shader_sdf_prompt(text):
        return "shader_sdf"
    text_no_opt_webgl = _OPTIONAL_WEBGL_BG_RE.sub("canvas 2d", text)
    if _EXPLICIT_2D_GAME_DOMAIN_RE.search(text):
        if _STRICT_3D_NO_BARE_WEBGL_RE.search(text_no_opt_webgl):
            return "3d_scene"
        return "game_2d"
    if _STRONG_3D_SCENE_RE.search(text_no_opt_webgl) or _EXPLICIT_3D_RE.search(text_no_opt_webgl):
        return "3d_scene"
    if re.search(r"\bshaders?\b", text, re.IGNORECASE) and not _EXPLICIT_2D_GAME_DOMAIN_RE.search(text):
        return "shader_sdf"
    norm = _normalize_tokens(text)
    if (
        _EXPLICIT_2D_GAME_DOMAIN_RE.search(text)
        or _STRONG_SPRITE_WORLD_RE.search(norm)
        or _FLAT_MINIMAL_EXCLUSION_RE.search(norm)
        or re.search(r"\b(?:arcade|gameplay|high\s*score|game\s*over|power-?ups?)\b", text, re.IGNORECASE)
    ):
        return "game_2d"
    if re.search(r"\bgame\b", text, re.IGNORECASE) and not re.search(r"\bnot\s+a\s+game\b", text, re.IGNORECASE):
        return "game_2d"
    if re.search(r"\bscore\b", text, re.IGNORECASE) and re.search(
        r"\b(?:lives|levels?|waves?|enemies|combos?)\b", text, re.IGNORECASE
    ):
        return "game_2d"
    return "interactive_app"


def should_recommend_sprite_stacking(prompt: str, domain: str = "") -> bool:
    """Return True for 2D/2.5D action, vehicle, character, isometric, or arcade world prompts.

    Returns False for explicit Three.js/WebGL 3D scenes, WebGL2 SDF shaders, SVGs, flat grid/board/card puzzles
    (Tetris, Sudoku, 2048, Chess, Pong, etc.), and pure data dashboards / non-game UIs.
    """
    raw = (prompt or "").strip()
    if not raw:
        return False
    dom = (domain or "").strip().lower()
    if dom in ("3d_scene", "shader_sdf", "svg"):
        return False
    if _is_shader_sdf_prompt(raw) or _EXPLICIT_3D_RE.search(raw):
        return False
    if _EXPLICIT_SPRITE_STACK_RE.search(raw):
        return True

    norm = _normalize_tokens(raw)
    if _FLAT_MINIMAL_EXCLUSION_RE.search(raw) or _FLAT_MINIMAL_EXCLUSION_RE.search(norm):
        return False

    has_strong_world = bool(_STRONG_SPRITE_WORLD_RE.search(norm))
    if _PURE_UI_DATA_EXCLUSION_RE.search(norm) and not has_strong_world:
        return False

    if has_strong_world:
        return True

    if _ENTITY_NOUN_RE.search(norm) and (dom == "game_2d" or _GAME_WORLD_CONTEXT_RE.search(norm)):
        return True

    return False


def infer_frontend_domain(prompt: str) -> str:
    """Infer `'shader_sdf'`, `'3d_scene'`, `'game_2d'`, or `'interactive_app'` from a frontend prompt."""
    raw = (prompt or "").strip()
    if not raw:
        return "interactive_app"
    if _is_shader_sdf_prompt(raw):
        return "shader_sdf"
    if _EXPLICIT_3D_RE.search(raw):
        return "3d_scene"
    norm = _normalize_tokens(raw)
    if (
        _EXPLICIT_SPRITE_STACK_RE.search(raw)
        or _STRONG_SPRITE_WORLD_RE.search(norm)
        or _FLAT_MINIMAL_EXCLUSION_RE.search(norm)
        or re.search(r"\b(?:game|gameplay|arcade|platformer|highscore|high\s+score)\b", norm)
    ):
        return "game_2d"
    return "interactive_app"


def _editorial_or_app_craft_lines(prompt: str) -> str:
    lower = _normalize_tokens(prompt)
    if any(k in lower for k in ("news", "noticias", "revista", "magazine", "article", "articulo", "editorial", "journal")):
        focus = "Editorial Hierarchy: build a real masthead, asymmetric feature lead, source/date metadata strips, and varied scannable story rhythm (not uniform card grids)."
    elif any(k in lower for k in ("dashboard", "metric", "datos", "data", "analytics", "financial", "finance", "benchmark")):
        focus = "Data & Dashboard Discipline: use compact comparison panels, clear legends/units, `tabular-nums` alignment, honest sample/empty states, and zero invented fake KPIs."
    else:
        focus = "Interactive UI Craft: define reusable CSS custom-property tokens, semantic `<header>/<main>/<section>` landmarks, crisp responsive reflow, and purposeful state feedback."
    return f"UI & LAYOUT CRAFT:\n- {focus}"


FONT_PAIRING_STACKS: dict[str, str] = {
    "broadsheet_serif": 'Display/Headings: `"Iowan Old Style", "Palatino Linotype", Georgia, serif`; Body: `"Charter", Georgia, serif`; UI/Meta: `"Avenir Next", -apple-system, sans-serif`; Mono: `"SF Mono", ui-monospace, Menlo, monospace`',
    "editorial_serif": 'Display/Headings: `"Baskerville", "Iowan Old Style", Georgia, serif`; Body: `"Avenir Next", -apple-system, "Helvetica Neue", sans-serif`; Mono: `"SF Mono", ui-monospace, Menlo, monospace`',
    "academic_book": 'Display/Body: `"Charter", "Athelas", Georgia, serif`; Captions/UI: `"Helvetica Neue", -apple-system, sans-serif`; Math/Code: `"SF Mono", ui-monospace, Menlo, monospace`',
    "swiss_grotesk": 'Display/Body: `"Helvetica Neue", "Avenir Next", -apple-system, sans-serif` (tight display tracking `-0.025em`); Labels/Data: `"SF Mono", ui-monospace, Menlo, monospace`',
    "humanist_craft": 'Display: `"Athelas", "Optima", Palatino, serif`; Body: `"Avenir Next", "Optima", -apple-system, sans-serif`; Mono: `"SF Mono", ui-monospace, monospace`',
    "condensed_signal": 'Display: `"DIN Alternate", "Avenir Next Condensed", "Arial Narrow", sans-serif`; Body: `"Avenir Next", -apple-system, sans-serif`; Data: `"SF Mono", ui-monospace, Menlo, monospace`',
    "technical_mono": 'Display: `"Avenir Next", -apple-system, sans-serif`; Telemetry/Data/Labels: `"SF Mono", ui-monospace, Menlo, monospace`',
}

_DIRECTION_BY_KEY: dict[str, DesignDirection] = {d.key: d for d in DIRECTIONS}


async def choose_art_direction(
    prompt: str,
    proxy: Any,
    *,
    domain: str = "interactive_app",
) -> dict[str, Any] | None:
    """Fast (~0.4s) JEV / System-1 Art Director selecting bespoke palette, typography, polarity & layout per topic."""
    import os as _os  # noqa: PLC0415

    raw = (prompt or "").strip()
    if not raw or proxy is None or not hasattr(proxy, "_backend_chat"):
        return None
    if _os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if _os.environ.get("APEX_ART_DIRECTOR", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    # If the user already specified explicit visual/palette constraints, honor theirs without overriding!
    if has_explicit_user_aesthetic(raw):
        return None

    archetypes_list = ", ".join(d.key for d in DIRECTIONS)
    fonts_list = ", ".join(FONT_PAIRING_STACKS.keys())
    sys_msg = (
        "You are an elite editorial & digital Art Director (Monocle / Financial Times / Stripe Press / Teenage Engineering). "
        "Your mission is to PREVENT repetitive generic dark-navy 'AI slop' by choosing a distinctive, authentic visual identity "
        "tailored specifically to the user's subject matter and tone.\n"
        "Return ONLY a compact JSON object with these exact keys:\n"
        f'- "direction_key": one of [{archetypes_list}]\n'
        '- "polarity": "light" or "dark" (IMPORTANT: prefer "light" warm paper/ivory/Swiss white for research reports, economics, press dossiers, science, cafés, portfolios; use "dark" ONLY when the topic genuinely calls for cinema, security noir, space, telemetry, or arcade)\n'
        '- "palette": object with 5 cohesive hex strings: {"bg", "surface", "ink", "accent", "accent2"} with strong WCAG AA contrast between bg/surface and ink\n'
        f'- "font_pairing": one of [{fonts_list}]\n'
        '- "layout_motif": short concrete structural motif (e.g. "FT broadsheet double-rule masthead + 2-column executive lead + comparative tables", "Tufte ivory monograph + numbered sections + margin caveat notes", "Swiss 1px grid + left index rail + high-density data tables", "Gallery asymmetric split + generous whitespace")\n'
        '- "signature_detail": 1 crisp visual craft detail tailored to this exact topic (under 15 words)\n'
        "Return ONLY valid JSON. No prose."
    )
    try:
        out = await proxy._backend_chat(
            {
                "model": getattr(proxy, "backend_model", ""),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"Domain: {domain}\nUser request: {raw[:1000]}"},
                ],
                "max_tokens": 260,
                "temperature": 0.55,
                "reasoning_effort": "none",
            },
            use_fast=bool(getattr(proxy, "is_hybrid", False)),
        )
        txt = (((out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            return None
        spec = json.loads(m.group(0))
        if not isinstance(spec, dict):
            return None
        d_key = str(spec.get("direction_key") or "").strip().lower()
        if d_key not in _DIRECTION_BY_KEY:
            d_key = select_design_direction(raw).key
        spec["direction_key"] = d_key
        fp = str(spec.get("font_pairing") or "").strip().lower()
        if fp not in FONT_PAIRING_STACKS:
            fp = "broadsheet_serif" if d_key in ("broadsheet_press", "editorial_monocle") else "swiss_grotesk"
        spec["font_pairing"] = fp
        pal = spec.get("palette")
        if isinstance(pal, dict):
            valid_pal = {
                k: str(v).strip()
                for k, v in pal.items()
                if k in ("bg", "surface", "ink", "accent", "accent2") and _HEX_COLOR_RE.fullmatch(str(v).strip())
            }
            if len(valid_pal) >= 4:
                spec["palette"] = valid_pal
            else:
                spec.pop("palette", None)
        else:
            spec.pop("palette", None)
        return spec
    except Exception:
        return None


def build_web_craft_guidance(
    prompt: str,
    domain: str = "interactive_app",
    *,
    art_direction: dict[str, Any] | None = None,
) -> str:
    """Build a compact (~180-360 token) model-level visual & architectural craft block."""
    raw = (prompt or "").strip()
    dom = (domain or "").strip().lower()
    effective_dom = infer_frontend_domain(raw) if not dom else dom

    ad = art_direction if isinstance(art_direction, dict) else None
    if ad and str(ad.get("direction_key") or "") in _DIRECTION_BY_KEY:
        direction = _DIRECTION_BY_KEY[str(ad["direction_key"])]
    else:
        direction = select_design_direction(raw)

    pal_dict = ad.get("palette") if (ad and isinstance(ad.get("palette"), dict)) else None
    if pal_dict:
        palette_str = ", ".join(f"--{k}: {v}" for k, v in pal_dict.items())
    else:
        palette_str = ", ".join(direction.palette)

    avoid_str = "; ".join(direction.avoid)
    explicit_user = has_explicit_user_aesthetic(raw)
    user_override_note = (
        "Explicit user style/palette detected — honor it strictly; use this direction only for unspecified details."
        if explicit_user
        else f"Bespoke CSS-var palette (mandatory unless user overrides): {palette_str}."
    )

    fp_key = str((ad or {}).get("font_pairing") or "")
    font_line = FONT_PAIRING_STACKS.get(fp_key, direction.fonts)
    layout_motif = str((ad or {}).get("layout_motif") or "").strip() or direction.composition
    sig_detail = str((ad or {}).get("signature_detail") or "").strip()
    polarity = str((ad or {}).get("polarity") or "").strip().lower()
    pol_note = f" Polarity: {polarity.upper()} surface." if polarity in ("light", "dark") and not explicit_user else ""
    sig_note = f" Signature craft detail: {sig_detail}." if sig_detail and not explicit_user else ""

    if effective_dom == "shader_sdf":
        domain_block = WEBGL_SDF_CRAFT_GUIDE
    elif effective_dom == "3d_scene" or (
        effective_dom != "game_2d"
        and _EXPLICIT_3D_RE.search(_OPTIONAL_WEBGL_BG_RE.sub("canvas 2d", raw))
        and not _is_shader_sdf_prompt(raw)
    ):
        domain_block = THREEJS_PBR_CRAFT_GUIDE
    elif _VERLET_CONTINUUM_RE.search(raw):
        domain_block = VERLET_CONTINUUM_CRAFT_GUIDE
    elif should_recommend_sprite_stacking(raw, effective_dom):
        domain_block = SPRITE_STACKING_CRAFT_GUIDE
    else:
        domain_block = _editorial_or_app_craft_lines(raw)

    if effective_dom in ("3d_scene", "shader_sdf", "game_2d") and not explicit_user:
        return (
            f"{CRAFT_HINT_HEADER} (DEFAULT DIRECTION — USER CONSTRAINTS ALWAYS OVERRIDE)\n"
            f"- HUD Typography Reference: {direction.name} (`{direction.key}`, {font_line}, `tabular-nums` metrics, zero HUD overlap). "
            f"IMPORTANT COLOR RULE: DO NOT restrict the 3D scene, shader, or game world to a 4-color UI palette — derive rich, physically natural colors directly from real-world materials, sky, water, foliage, and spectral optics!\n"
            f"- Ban AI Tells: NO dark-navy rounded-pill header bars, monochrome orange/brown color-washing, emoji-as-icons, or `ctx.arc` stick-figure art ({avoid_str}).\n"
            f"{domain_block}"
        )
    return (
        f"{CRAFT_HINT_HEADER} (DEFAULT DIRECTION — USER CONSTRAINTS ALWAYS OVERRIDE)\n"
        f"- Art Direction: {direction.name} (`{direction.key}`).{pol_note} {user_override_note}\n"
        f"- Typography Stack (native crisp offline rendering — DO NOT fall back to generic Inter/slate): {font_line}; 6-8 type sizes, `tabular-nums` metrics, tracked caps labels.\n"
        f"- Layout & Craft: {layout_motif}.{sig_note} 4-layer CSS-var surfaces, real `:hover/:focus-visible/:active` states, zero HUD overlap (sticky/fixed headers MUST have solid opaque background + z-index >= 20), CSS Grid `min-height: 0; overflow: hidden;` on stage/deck rows, >=14px vertical gap between range sliders, and `flex-wrap: wrap` so buttons NEVER clip inside sidebars.\n"
        f"- Legibility, Language & Frame-0 Exhibition Guardrails: match the EXACT language of the user prompt across 100% of visible titles/buttons/controls (NEVER leak internal spec slogans like FRAME 0 LIVE or APCA into visible copy); custom-style ALL `<input type=\"range\">` sliders (`appearance: none` + `-webkit-slider-thumb`); EVERY visible UI label/badge/button MUST have `font-size >= 11px` with APCA Lc >= 60 contrast; EVERY `<input type=\"date\">`/`time` MUST set an explicit default `value=\"...\"` (preventing NaN blank canvases); EVERY `<canvas>` MUST call `resize()` and draw a rich, bold, high-contrast living centerpiece artwork on Frame 0 (never empty black canvas, washed-out ghost text, flat dead scope, growth=0 bare stick, or plain static word).\n"
        f"- Ban AI Tells: NO generic `#0f172a` dark-navy rounded-pill header bars, purple-blue SaaS gradients, emoji-as-icons, lorem/fake KPIs, or `ctx.arc` stick-figure art ({avoid_str}).\n"
        f"{domain_block}"
    )


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return ""


def extract_active_user_prompt(messages: list[dict[str, Any]]) -> str:
    """Return the latest non-synthetic user prompt text from `messages`."""
    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        txt = _content_to_text(msg.get("content")).strip()
        if not txt or txt.startswith("[ApexSwarm Death-Spiral Rescue"):
            continue
        return txt
    return ""


def _tools_support_writing(tools: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return `(has_file_write_tool, has_shell_tool)` across OpenAI/harness tool specs."""
    has_write = False
    has_shell = False
    for spec in tools:
        if not isinstance(spec, dict):
            continue
        fn = spec.get("function") if isinstance(spec.get("function"), dict) else spec
        name = str((fn or {}).get("name") or "").strip().lower()
        if not name:
            continue
        if any(sub in name for sub in _WRITE_CAPABLE_TOOL_SUBSTRS):
            has_write = True
        if name in _SHELL_TOOL_NAMES or "bash" in name or "shell" in name:
            has_shell = True
    return has_write, has_shell


def _recent_tool_target_paths_and_cmds(messages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Inspect assistant tool_calls since the last user turn for file paths and shell commands."""
    paths: list[str] = []
    cmds: list[str] = []
    for msg in reversed(messages[-6:]):
        role = msg.get("role")
        if role == "user" and not _content_to_text(msg.get("content")).startswith("[ApexSwarm Death-Spiral Rescue"):
            break
        if role != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").lower()
            raw_args = fn.get("arguments")
            parsed: Any = None
            if isinstance(raw_args, dict):
                parsed = raw_args
            elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
                try:
                    parsed = json.loads(raw_args)
                except Exception:
                    parsed = None
            if isinstance(parsed, dict):
                for key in _PATH_ARG_KEYS:
                    val = parsed.get(key)
                    if isinstance(val, str) and val.strip():
                        paths.append(val.strip())
                if name in _SHELL_TOOL_NAMES or "bash" in name or "shell" in name:
                    for ckey in ("command", "cmd", "script"):
                        cval = parsed.get(ckey)
                        if isinstance(cval, str) and cval.strip():
                            cmds.append(cval.strip())
    return paths, cmds


def is_frontend_tool_turn(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> bool:
    """Detect when an external coding harness (`pi`, `OpenCode`, `omp`) is creating/updating frontend/UI/game files.

    Returns `False` for pure Python/Rust/Go/CLI/backend turns and read-only turns so backend turns pay 0 extra tokens.
    """
    if not tools or not messages:
        return False

    has_write_tool, has_shell_tool = _tools_support_writing(tools)
    if not has_write_tool and not has_shell_tool:
        return False

    user_prompt = extract_active_user_prompt(messages)
    recent_paths, recent_cmds = _recent_tool_target_paths_and_cmds(messages)

    # Check if the latest tool step is a pure backend test/CLI shell command with no frontend files.
    if recent_cmds and not any(_FRONTEND_FILE_EXT_RE.search(p) for p in recent_paths):
        joined_cmds = " ; ".join(recent_cmds)
        if _BACKEND_DOMINANT_RE.search(joined_cmds) and not _FRONTEND_FILE_EXT_RE.search(joined_cmds):
            return False

    # Recent write/edit targeting a frontend file directly in an ongoing multi-turn task.
    recent_has_fe_path = any(_FRONTEND_FILE_EXT_RE.search(p) for p in recent_paths)
    recent_has_be_only_path = bool(recent_paths) and all(_BACKEND_ONLY_FILE_EXT_RE.search(p) for p in recent_paths)

    if not user_prompt:
        return bool(has_write_tool and recent_has_fe_path)

    has_fe_ext = bool(_FRONTEND_FILE_EXT_RE.search(user_prompt)) or recent_has_fe_path
    has_be_ext = bool(_BACKEND_ONLY_FILE_EXT_RE.search(user_prompt))
    has_fe_concept = bool(_FRONTEND_CONCEPT_RE.search(user_prompt))

    # Pure backend/CLI prompt without frontend file extensions or frontend/UI concepts -> 0 extra tokens.
    if not has_fe_ext and not has_fe_concept:
        return False

    # Guard against backend prompts that casually mention a word while targeting only `.py`/`.rs`/`.go` or `pytest`.
    if (has_be_ext or _BACKEND_DOMINANT_RE.search(user_prompt) or recent_has_be_only_path) and not has_fe_ext:
        return False

    # Pure read-only inspection question ("explain index.html", "read App.tsx") without write/edit intent.
    if _READ_ONLY_INTENT_RE.search(user_prompt) and not _FRONTEND_WRITE_INTENT_RE.search(user_prompt) and not recent_has_fe_path:
        return False

    # If only a shell tool is exposed (no dedicated file write/edit tool), require an explicit frontend file + write intent.
    if not has_write_tool and has_shell_tool:
        return bool(has_fe_ext and _FRONTEND_WRITE_INTENT_RE.search(user_prompt))

    # With write/edit tools present, accept explicit frontend file targets, write/build/design intents, or active frontend specs.
    if has_fe_ext or _FRONTEND_WRITE_INTENT_RE.search(user_prompt) or should_recommend_sprite_stacking(user_prompt):
        return True

    return has_fe_concept
