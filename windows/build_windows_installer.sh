#!/usr/bin/env bash
# Builds the native Windows 10/11 x64 executables & installers for ApexSwarm Control v0.6.0:
#   1) windows/ApexSwarm Control.exe                       (Native Win32 launcher with log capture + -WaitForUI)
#   2) output/apps/ApexSwarm-Windows-Setup-0.6.0.exe       (Single-file 1-click native Windows GUI Setup installer)
#   3) output/apps/ApexSwarm-Windows-Installer-0.6.0.zip   (Complete portable zip + Setup.exe + .bat/.ps1/.iss)
set -euo pipefail

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
VERSION="0.6.0"
WIN_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$WIN_DIR/.." && pwd)"
OUT_DIR="$ROOT_DIR/output/apps"
STAGE_DIR="$OUT_DIR/.win_stage_$$"
BUNDLE_DIR="$STAGE_DIR/ApexSwarm-Windows"
ICON_PNG="$ROOT_DIR/macos/ApexSwarmControlApp/Resources/ApexSwarmIcon_1024.png"

PY_BIN="$ROOT_DIR/.venv/bin/python"
[[ ! -x "$PY_BIN" && -x "$ROOT_DIR/../.venv/bin/python" ]] && PY_BIN="$ROOT_DIR/../.venv/bin/python"
[[ ! -x "$PY_BIN" && -x "$HOME/Documents/next-lm_v1.0/.venv/bin/python" ]] && PY_BIN="$HOME/Documents/next-lm_v1.0/.venv/bin/python"
[[ ! -x "$PY_BIN" && -x "$HOME/next-lm_v1.0/.venv/bin/python" ]] && PY_BIN="$HOME/next-lm_v1.0/.venv/bin/python"
[[ -x "$PY_BIN" ]] || PY_BIN="python3"

RUST_LLD="$(find "$HOME/.rustup/toolchains" -name "rust-lld" 2>/dev/null | head -n 1 || true)"
if [[ -z "$RUST_LLD" ]]; then
  echo "ERROR: rust-lld not found in ~/.rustup/toolchains (install Rust + x86_64-pc-windows-msvc target)" >&2
  exit 1
fi
rustup target add x86_64-pc-windows-msvc >/dev/null 2>&1 || true

cleanup() {
  rm -rf "$STAGE_DIR"
}
trap cleanup EXIT

mkdir -p "$OUT_DIR" "$BUNDLE_DIR/inkling_lab" "$BUNDLE_DIR/scripts" "$BUNDLE_DIR/assets" "$BUNDLE_DIR/windows"

echo "[1/5] Preparing Windows .ico and Win32 .res icon resource..."
ICO_SRC="$WIN_DIR/ApexSwarmControl.ico"
STAGE_ICO="$STAGE_DIR/ApexSwarmControl.ico"
if [[ -f "$ICO_SRC" ]]; then
  cp "$ICO_SRC" "$STAGE_ICO"
elif [[ -f "$ICON_PNG" ]]; then
  "$PY_BIN" -c "
from PIL import Image
im = Image.open('$ICON_PNG').convert('RGBA')
im.save('$STAGE_ICO', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
"
else
  echo "ERROR: Neither $ICO_SRC nor $ICON_PNG found" >&2
  exit 1
fi
"$PY_BIN" "$WIN_DIR/make_win_res.py" "$STAGE_ICO" "$STAGE_DIR/ApexSwarmControl.res"

echo "[2/5] Cross-compiling native Windows launcher (ApexSwarm Control.exe)..."
LAUNCHER_EXE="$WIN_DIR/ApexSwarm Control.exe"
rustc --target x86_64-pc-windows-msvc \
  -C linker-flavor=lld-link \
  -C linker="$RUST_LLD" \
  -C link-arg=/NODEFAULTLIB \
  -C link-arg=/ENTRY:WinMainCRTStartup \
  -C link-arg="$STAGE_DIR/ApexSwarmControl.res" \
  -C panic=abort -O \
  "$WIN_DIR/src/launcher_win.rs" \
  -o "$LAUNCHER_EXE"
rm -f "$WIN_DIR/ApexSwarm Control.pdb"

echo "[3/5] Staging complete ApexSwarm v${VERSION} Windows runtime..."
# Copy ALL inkling_lab/*.py + web_ui.html
for pyf in "$ROOT_DIR/inkling_lab"/*.py; do
  [[ -f "$pyf" ]] || continue
  cp "$pyf" "$BUNDLE_DIR/inkling_lab/$(basename "$pyf")"
done
cp "$ROOT_DIR/inkling_lab/web_ui.html" "$BUNDLE_DIR/inkling_lab/web_ui.html"
[[ -f "$BUNDLE_DIR/inkling_lab/__init__.py" ]] || touch "$BUNDLE_DIR/inkling_lab/__init__.py"

# Copy ALL scripts/*.py
for sf in "$ROOT_DIR/scripts"/*.py; do
  [[ -f "$sf" ]] || continue
  cp "$sf" "$BUNDLE_DIR/scripts/$(basename "$sf")"
done

# Copy assets/photon_jev, assets/webgl, and assets/taste_priors when present
for asset_sub in photon_jev webgl taste_priors; do
  if [[ -d "$ROOT_DIR/assets/$asset_sub" ]]; then
    cp -R "$ROOT_DIR/assets/$asset_sub" "$BUNDLE_DIR/assets/$asset_sub"
  fi
done

# Copy Windows scripts, launchers, icon, and compiled launcher EXE (exclude .pdb / src)
cp "$STAGE_ICO" "$BUNDLE_DIR/windows/ApexSwarmControl.ico"
cp "$LAUNCHER_EXE" "$BUNDLE_DIR/windows/ApexSwarm Control.exe"
for wf in \
  install_apexswarm_windows.ps1 \
  start_apexswarm_windows.ps1 \
  stop_apexswarm_windows.ps1 \
  Instalar-ApexSwarm.bat \
  Abrir-ApexSwarm.bat \
  Abrir-OpenCode-ApexSwarm.bat \
  Abrir-OMP-ApexSwarm.bat \
  Abrir-Pi-ApexSwarm.bat \
  Detener-ApexSwarm.bat \
  ApexSwarm.iss; do
  cp "$WIN_DIR/$wf" "$BUNDLE_DIR/windows/$wf"
done
cp "$WIN_DIR/LEEME_WINDOWS.txt" "$BUNDLE_DIR/LEEME_WINDOWS.txt"

cat > "$BUNDLE_DIR/Instalar-ApexSwarm.bat" <<'BATEOF'
@echo off
chcp 65001 >nul
call "%~dp0windows\Instalar-ApexSwarm.bat" %*
BATEOF

PAYLOAD_ZIP="$STAGE_DIR/payload.zip"
(cd "$STAGE_DIR" && zip -qr -9 "$PAYLOAD_ZIP" "ApexSwarm-Windows")

echo "[4/5] Compiling single-file 1-click Setup EXE (ApexSwarm-Windows-Setup-${VERSION}.exe)..."
OUT_SETUP_EXE="$OUT_DIR/ApexSwarm-Windows-Setup-${VERSION}.exe"
APEX_PAYLOAD_ZIP_PATH="$PAYLOAD_ZIP" rustc --target x86_64-pc-windows-msvc \
  -C linker-flavor=lld-link \
  -C linker="$RUST_LLD" \
  -C link-arg=/NODEFAULTLIB \
  -C link-arg=/ENTRY:WinMainCRTStartup \
  -C link-arg="$STAGE_DIR/ApexSwarmControl.res" \
  -C panic=abort -O \
  "$WIN_DIR/src/setup_win.rs" \
  -o "$OUT_SETUP_EXE"
rm -f "${OUT_SETUP_EXE%.exe}.pdb"

echo "[5/5] Packaging ApexSwarm-Windows-Installer-${VERSION}.zip..."
cp "$OUT_SETUP_EXE" "$STAGE_DIR/ApexSwarm-Windows-Setup-${VERSION}.exe"
cp "$WIN_DIR/LEEME_WINDOWS.txt" "$STAGE_DIR/LEEME_WINDOWS.txt"
OUT_ZIP="$OUT_DIR/ApexSwarm-Windows-Installer-${VERSION}.zip"
rm -f "$OUT_ZIP"
(cd "$STAGE_DIR" && zip -qr -9 "$OUT_ZIP" "ApexSwarm-Windows-Setup-${VERSION}.exe" "LEEME_WINDOWS.txt" "ApexSwarm-Windows")

file "$OUT_SETUP_EXE" "$LAUNCHER_EXE"
ls -lh "$OUT_SETUP_EXE" "$OUT_ZIP"
echo "APEXSWARM_WINDOWS_INSTALLERS_READY_OK"
