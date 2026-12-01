#!/usr/bin/env zsh
# Builds the portable ApexSwarm-Windows-Installer.zip from the latest ApexSwarm sources.

set -euo pipefail

ROOT="${0:A:h:h}"
STAGE="$ROOT/.tmp/apexswarm-win-stage"
OUT_DIR="$ROOT/output/apps"
OUT_ZIP="$OUT_DIR/ApexSwarm-Windows-Installer.zip"
ICON_PNG="$ROOT/macos/ApexSwarmControlApp/Resources/ApexSwarmIcon_1024.png"

rm -rf "$STAGE"
mkdir -p "$STAGE/ApexSwarm-Windows/inkling_lab" "$STAGE/ApexSwarm-Windows/scripts" "$STAGE/ApexSwarm-Windows/windows" "$OUT_DIR"

# Generate Windows .ico from macOS 1024px icon if Pillow is available
if [[ -f "$ICON_PNG" ]]; then
  PY_BIN="$ROOT/.venv/bin/python"
  if [[ ! -x "$PY_BIN" && -x "$ROOT/../.venv/bin/python" ]]; then
    PY_BIN="$ROOT/../.venv/bin/python"
  fi
  [[ -x "$PY_BIN" ]] || PY_BIN="python3"
  "$PY_BIN" -c "
from PIL import Image
im = Image.open('$ICON_PNG').convert('RGBA')
im.save('$ROOT/windows/ApexSwarmControl.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
print('[build] Generated windows/ApexSwarmControl.ico')
" 2>/dev/null || echo "[build] Pillow not available; skipping .ico generation"
fi

# Copy latest Layer 3 runtime (auto-discover all inkling_lab/*.py except legacy server.py)
# plus unified Web UI, scripts/apex_*.py, scripts/swarm_code_utils.py, and Windows installer.
for pyf in "$ROOT/inkling_lab"/*.py(N); do
  base="${pyf:t}"
  [[ "$base" == "server.py" ]] && continue
  cp "$pyf" "$STAGE/ApexSwarm-Windows/inkling_lab/$base"
done
if [[ -f "$ROOT/inkling_lab/web_ui.html" ]]; then
  cp "$ROOT/inkling_lab/web_ui.html" "$STAGE/ApexSwarm-Windows/inkling_lab/"
fi
[[ -f "$STAGE/ApexSwarm-Windows/inkling_lab/__init__.py" ]] || touch "$STAGE/ApexSwarm-Windows/inkling_lab/__init__.py"
for sf in "$ROOT/scripts"/apex_*.py(N); do
  cp "$sf" "$STAGE/ApexSwarm-Windows/scripts/${sf:t}"
done
for extra_sf in swarm_code_utils.py mflux_server.py; do
  if [[ -f "$ROOT/scripts/$extra_sf" ]]; then
    cp "$ROOT/scripts/$extra_sf" "$STAGE/ApexSwarm-Windows/scripts/$extra_sf"
  fi
done
cp -R "$ROOT/windows/"* "$STAGE/ApexSwarm-Windows/windows/"

# Convenience root launcher inside the zip
cat > "$STAGE/ApexSwarm-Windows/Instalar-ApexSwarm.bat" <<'BATEOF'
@echo off
call "%~dp0windows\Instalar-ApexSwarm.bat"
BATEOF

rm -f "$OUT_ZIP"
(cd "$STAGE" && zip -qr "$OUT_ZIP" "ApexSwarm-Windows")
rm -rf "$STAGE"

ls -lh "$OUT_ZIP"
echo "[build] Ready -> $OUT_ZIP"
