#!/usr/bin/env bash
# Builds the portable ApexSwarm-Windows-Installer-0.6.0.zip from the latest ApexSwarm sources.
# Never mutates tracked windows/ApexSwarmControl.ico in place.
set -euo pipefail

VERSION="0.6.0"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$ROOT/output/apps"
STAGE="$OUT_DIR/.apexswarm-win-zip-stage-$$"
BUNDLE="$STAGE/ApexSwarm-Windows"
OUT_ZIP="$OUT_DIR/ApexSwarm-Windows-Installer-${VERSION}.zip"
ICON_PNG="$ROOT/macos/ApexSwarmControlApp/Resources/ApexSwarmIcon_1024.png"

cleanup() {
  rm -rf "$STAGE"
}
trap cleanup EXIT

mkdir -p "$BUNDLE/inkling_lab" "$BUNDLE/scripts" "$BUNDLE/assets" "$BUNDLE/windows" "$OUT_DIR"

# Copy ALL inkling_lab/*.py + web_ui.html (complete runtime: jev_router, routing, swarm_board, etc.)
for pyf in "$ROOT/inkling_lab"/*.py; do
  [[ -f "$pyf" ]] || continue
  cp "$pyf" "$BUNDLE/inkling_lab/$(basename "$pyf")"
done
if [[ -f "$ROOT/inkling_lab/web_ui.html" ]]; then
  cp "$ROOT/inkling_lab/web_ui.html" "$BUNDLE/inkling_lab/web_ui.html"
fi
[[ -f "$BUNDLE/inkling_lab/__init__.py" ]] || touch "$BUNDLE/inkling_lab/__init__.py"

# Copy ALL scripts/*.py
for sf in "$ROOT/scripts"/*.py; do
  [[ -f "$sf" ]] || continue
  cp "$sf" "$BUNDLE/scripts/$(basename "$sf")"
done

# Copy assets/photon_jev, assets/webgl, and assets/taste_priors when present
for asset_sub in photon_jev webgl taste_priors; do
  if [[ -d "$ROOT/assets/$asset_sub" ]]; then
    cp -R "$ROOT/assets/$asset_sub" "$BUNDLE/assets/$asset_sub"
  fi
done

# Copy Windows runtime scripts, launchers, icon, and compiled launcher EXE (without mutating repo files)
for wf in "$ROOT/windows"/*; do
  [[ -e "$wf" ]] || continue
  base="$(basename "$wf")"
  [[ "$base" == "src" || "$base" == *.pdb ]] && continue
  cp -R "$wf" "$BUNDLE/windows/$base"
done
if [[ -f "$ROOT/windows/LEEME_WINDOWS.txt" ]]; then
  cp "$ROOT/windows/LEEME_WINDOWS.txt" "$BUNDLE/LEEME_WINDOWS.txt"
fi

# Generate staged .ico ONLY if missing from tracked windows/ (never mutate tracked file in place!)
if [[ ! -f "$BUNDLE/windows/ApexSwarmControl.ico" && -f "$ICON_PNG" ]]; then
  PY_BIN="$ROOT/.venv/bin/python"
  [[ ! -x "$PY_BIN" && -x "$ROOT/../.venv/bin/python" ]] && PY_BIN="$ROOT/../.venv/bin/python"
  [[ -x "$PY_BIN" ]] || PY_BIN="python3"
  "$PY_BIN" -c "
from PIL import Image
im = Image.open('$ICON_PNG').convert('RGBA')
im.save('$BUNDLE/windows/ApexSwarmControl.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
print('[build] Generated staged ApexSwarmControl.ico')
" 2>/dev/null || echo "[build] Pillow not available; skipping staged .ico generation"
fi

# Convenience root launcher inside the zip
cat > "$BUNDLE/Instalar-ApexSwarm.bat" <<'BATEOF'
@echo off
chcp 65001 >nul
call "%~dp0windows\Instalar-ApexSwarm.bat" %*
BATEOF

rm -f "$OUT_ZIP"
(cd "$STAGE" && zip -qr -9 "$OUT_ZIP" "ApexSwarm-Windows")

ls -lh "$OUT_ZIP"
echo "[build] Ready -> $OUT_ZIP"
