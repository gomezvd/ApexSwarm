#!/usr/bin/env bash
set -euo pipefail

APP_NAME="ApexSwarm Control"
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/../.." && pwd)"
BUILD_DIR="$ROOT_DIR/.build/release"
APP_DIR="$ROOT_DIR/dist/$APP_NAME.app"
OUT_APPS_DIR="$REPO_ROOT/output/apps/$APP_NAME.app"
MODULE_CACHE_DIR="$ROOT_DIR/.build/module-cache"

mkdir -p "$BUILD_DIR" "$MODULE_CACHE_DIR"

if [[ -z "${SDKROOT:-}" ]]; then
  if [[ -d "/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk" ]]; then
    export SDKROOT="/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"
  elif [[ -d "/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk" ]]; then
    export SDKROOT="/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk"
  else
    export SDKROOT="$(xcrun --show-sdk-path)"
  fi
fi

export CLANG_MODULE_CACHE_PATH="$MODULE_CACHE_DIR"
export SWIFT_MODULECACHE_PATH="$MODULE_CACHE_DIR"

echo "[build] Compiling ApexSwarmControlApp with swiftc (SDK=$SDKROOT)..."
swiftc -sdk "$SDKROOT" -target arm64-apple-macosx14.0 -O -parse-as-library \
  -framework SwiftUI -framework AppKit -framework WebKit \
  "$REPO_ROOT"/macos/Packages/LocalHarnessKit/Sources/LocalHarnessKit/*.swift \
  "$ROOT_DIR"/Sources/ApexSwarmControlApp/*.swift \
  -o "$BUILD_DIR/ApexSwarmControlApp"

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$BUILD_DIR/ApexSwarmControlApp" "$APP_DIR/Contents/MacOS/ApexSwarmControlApp"
cp "$ROOT_DIR/Info.plist" "$APP_DIR/Contents/Info.plist"
if [[ -f "$ROOT_DIR/Resources/ApexSwarmControl.icns" ]]; then
  cp "$ROOT_DIR/Resources/ApexSwarmControl.icns" "$APP_DIR/Contents/Resources/ApexSwarmControl.icns"
fi

# Embed our lightweight proprietary runtime so the .app is 100% standalone
# and can bootstrap Splash 1.7.3 + models on any fresh Apple Silicon Mac!
# Auto-discover all inkling_lab/*.py modules except legacy server.py so newly
# extracted modules are always embedded automatically.
RUNTIME_DST="$APP_DIR/Contents/Resources/ApexRuntime"
mkdir -p "$RUNTIME_DST/inkling_lab" "$RUNTIME_DST/scripts"
for pyf in "$REPO_ROOT/inkling_lab"/*.py; do
  [[ -f "$pyf" ]] || continue
  base="$(basename "$pyf")"
  [[ "$base" == "server.py" ]] && continue
  cp "$pyf" "$RUNTIME_DST/inkling_lab/$base"
done
if [[ ! -f "$RUNTIME_DST/inkling_lab/__init__.py" ]]; then
  touch "$RUNTIME_DST/inkling_lab/__init__.py"
fi
if [[ -f "$REPO_ROOT/inkling_lab/web_ui.html" ]]; then
  cp "$REPO_ROOT/inkling_lab/web_ui.html" "$RUNTIME_DST/inkling_lab/"
fi
for f in apex_swarm.py apex_review.py apex_sandbox.py apex_utils.py bootstrap_apexswarm.sh start_apexswarm_stack.sh; do
  cp "$REPO_ROOT/scripts/$f" "$RUNTIME_DST/scripts/$f"
done
for lf in swarm_code_utils.py apex_component_swarm.py apex_brute_fuzzer.py apex_verify_guards.py launch_opencode_apexswarm.sh launch_pi_apexswarm.sh launch_omp_apexswarm.sh ialocal_client_runtime.zsh ialocal_client_metadata.py ialocal_omp_config.py; do
  if [[ -f "$REPO_ROOT/scripts/$lf" ]]; then
    cp "$REPO_ROOT/scripts/$lf" "$RUNTIME_DST/scripts/$lf"
  fi
done
chmod +x "$RUNTIME_DST"/scripts/*.sh "$REPO_ROOT/scripts/bootstrap_apexswarm.sh" "$REPO_ROOT/scripts/start_apexswarm_stack.sh" "$REPO_ROOT/scripts/build_installer_dmg.sh" 2>/dev/null || true
chmod +x "$APP_DIR/Contents/MacOS/ApexSwarmControlApp"

# Ad-hoc sign cleanly so macOS launches it without gatekeeper friction
codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

# Copy alongside other workspace apps without touching any existing .app (like oMLX-0.3.8.app)
mkdir -p "$REPO_ROOT/output/apps"
rm -rf "$OUT_APPS_DIR"
cp -R "$APP_DIR" "$OUT_APPS_DIR"

echo "[build] Ready: $APP_DIR"
echo "[build] Copy:  $OUT_APPS_DIR"
