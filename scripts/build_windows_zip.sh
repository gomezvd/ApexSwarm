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
  [[ -x "$PY_BIN" ]] || PY_BIN="python3"
  "$PY_BIN" -c "
from PIL import Image
im = Image.open('$ICON_PNG').convert('RGBA')
im.save('$ROOT/windows/ApexSwarmControl.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
print('[build] Generated windows/ApexSwarmControl.ico')
" 2>/dev/null || echo "[build] Pillow not available; skipping .ico generation"
fi

# Copy latest Layer 3 runtime + unified Web UI + Windows installer
cp "$ROOT/inkling_lab/apex_server.py" "$STAGE/ApexSwarm-Windows/inkling_lab/"
cp "$ROOT/inkling_lab/jev_router.py" "$STAGE/ApexSwarm-Windows/inkling_lab/"
cp "$ROOT/inkling_lab/web_ui.html" "$STAGE/ApexSwarm-Windows/inkling_lab/"
touch "$STAGE/ApexSwarm-Windows/inkling_lab/__init__.py"
for f in apex_swarm.py apex_sandbox.py apex_review.py apex_utils.py; do
  cp "$ROOT/scripts/$f" "$STAGE/ApexSwarm-Windows/scripts/"
done
cp -R "$ROOT/windows/"* "$STAGE/ApexSwarm-Windows/windows/"

# Convenience root launcher inside the zip
cat > "$STAGE/ApexSwarm-Windows/Instalar-ApexSwarm.bat" <<'EOF'
@echo off
call "%~dp0windows\Instalar-ApexSwarm.bat"
EOF

rm -f "$OUT_ZIP"
(cd "$STAGE" && zip -qr "$OUT_ZIP" "ApexSwarm-Windows")
rm -rf "$STAGE"

ls -lh "$OUT_ZIP"
echo "[build] Ready -> $OUT_ZIP"
