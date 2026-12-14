#!/bin/zsh
set -eu
cd "${0:A:h}"
app="Sunpool.app/Contents"
mkdir -p "$app/MacOS" "$app/Resources"
cp Info.plist "$app/"
cp Pond.metal "$app/Resources/"
xcrun clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -mmacosx-version-min=13.0 Pond.mm -o "$app/MacOS/Sunpool.new" -framework Cocoa -framework Metal -framework MetalKit -framework QuartzCore -framework UniformTypeIdentifiers
mv -f "$app/MacOS/Sunpool.new" "$app/MacOS/Sunpool"
codesign --force --sign - Sunpool.app
