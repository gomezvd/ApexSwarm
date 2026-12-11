#!/usr/bin/env bash
# Builds a lightweight, distributable macOS DMG (~3-4 MB) containing ONLY our
# proprietary ApexSwarm Control.app + bundled ApexRuntime scripts.
# All third-party engines & open weights (Splash 1.7.3, Inkling-2-Mini NVFP4,
# DFlash2) are downloaded on first launch by the built-in Setup Wizard.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="ApexSwarm Control"
DMG_NAME="ApexSwarm-Control-Installer.dmg"
STAGE_DIR="$REPO_ROOT/macos/ApexSwarmControlApp/.build/dmg_stage"
OUT_DMG="$REPO_ROOT/output/apps/$DMG_NAME"
DESKTOP_DMG="$HOME/Desktop/$DMG_NAME"

# 1. Build standalone self-contained ApexSwarm Control.app (with embedded ApexRuntime)
bash "$REPO_ROOT/macos/ApexSwarmControlApp/build_app.sh"

# 2. Stage clean DMG contents
rm -rf "$STAGE_DIR" "$OUT_DMG"
mkdir -p "$STAGE_DIR"
cp -R "$REPO_ROOT/macos/ApexSwarmControlApp/dist/$APP_NAME.app" "$STAGE_DIR/$APP_NAME.app"
ln -s /Applications "$STAGE_DIR/Applications"

cat > "$STAGE_DIR/LEEME.txt" <<'EOF'
ApexSwarm Control — Instalador Ligero para Apple Silicon (macOS)
================================================================

1. Arrastra "ApexSwarm Control.app" a la carpeta "Applications".
2. Ábrela desde Aplicaciones.
   (Si macOS muestra aviso de desarrollador no verificado:
    clic derecho -> Abrir, o ejecuta en Terminal:
    xattr -dr com.apple.quarantine "/Applications/ApexSwarm Control.app")
3. En el primer arranque, el Asistente descargará automáticamente
   desde fuentes oficiales (con verificación SHA256 y reanudación):
     - Motor Splash 1.7.3 (~103 MB, incluye Python 3.13)
     - Entorno del proxy (~15 MB)
     - Modelo Inkling-2-Mini NVFP4 + Visión (~18.6 GB) o EXL3 2.50bpw (M5 NAX)
     - Acelerador especulativo DFlash2 (~944 MB)
     - Perfiles v0.6.0 (v5.7.5 Imaginative IQ + 3D Studio v6.2): ApexForge v5.7 auto-route, Idea Crossover multi-familia, Oráculo Estético + SigLIP VRM & Visual Backtracking, 3D Studio v6.2 offline Three.js r187, Proyectos + Dictado de Voz local, Eco-VRAM 48 GB y 128 GB M5 Max

Requisitos recomendados:
  - Mac Apple Silicon (M1–M5), macOS compatible con Splash 1.7.3
  - 32 GB+ de memoria unificada recomendada (24 GB mínimo)
  - ~22 GB libres en disco
EOF

# 3. Create compressed read-only UDZO DMG
echo "[dmg] Creating $OUT_DMG..."
hdiutil create \
  -volname "ApexSwarm Control" \
  -srcfolder "$STAGE_DIR" \
  -ov -format UDZO \
  -imagekey zlib-level=9 \
  "$OUT_DMG" >/dev/null

rm -rf "$STAGE_DIR"

# 4. Copy installer DMG to Desktop if requested (default: yes)
if [[ "${COPY_TO_DESKTOP:-1}" == "1" && -d "$HOME/Desktop" ]]; then
  cp -f "$OUT_DMG" "$DESKTOP_DMG"
  echo "[dmg] Desktop copy: $DESKTOP_DMG"
fi

ls -lh "$OUT_DMG"
