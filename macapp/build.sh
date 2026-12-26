#!/bin/bash
# Builds "FID Lab.app" (native window + icon) and installs it to ~/Applications.
set -euo pipefail
cd "$(dirname "$0")"
APP="$HOME/Applications/FID Lab.app"
BUILD="$(pwd)/build/FID Lab.app"
rm -rf build && mkdir -p "$BUILD/Contents/MacOS" "$BUILD/Contents/Resources"

if [ ! -f AppIcon.icns ]; then
  ../.venv/bin/python make_icon.py AppIcon.iconset && iconutil -c icns AppIcon.iconset -o AppIcon.icns
fi
cp AppIcon.icns "$BUILD/Contents/Resources/AppIcon.icns"
swiftc -O -swift-version 5 main.swift overlay.swift -o "$BUILD/Contents/MacOS/FIDLab" \
  -framework Cocoa -framework WebKit -framework ScreenCaptureKit -framework Carbon

cat > "$BUILD/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>FID Lab</string>
  <key>CFBundleDisplayName</key><string>FID Lab</string>
  <key>CFBundleIdentifier</key><string>local.fidlab</string>
  <key>CFBundleShortVersionString</key><string>2.0</string>
  <key>CFBundleVersion</key><string>2</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>FIDLab</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>FID / KID evaluation for GAN and diffusion models</string>
  <key>NSCameraUsageDescription</key><string>FID Lab's Recognize tab uses the camera to find and identify objects and faces. Frames stay on this Mac.</string>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST

find "$BUILD" -name '._*' -delete  # exFAT AppleDouble files break code signing
codesign --force --deep -s - "$BUILD"
osascript -e 'tell application "FID Lab" to quit' >/dev/null 2>&1 || true
rm -rf "$APP" && mkdir -p "$HOME/Applications" && cp -R "$BUILD" "$APP"
touch "$APP"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP"
echo "Installed $APP"
# Ad-hoc signing: every rebuild is a new app to macOS, so Screen Recording must be allowed again.
tccutil reset ScreenCapture local.fidlab >/dev/null 2>&1 || true
echo "Screen Recording permission reset: allow FID Lab again on the first ⌃⌥F."
