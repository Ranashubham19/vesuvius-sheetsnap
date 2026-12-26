#!/usr/bin/env bash
# Usage: bash scripts/check_native.sh /path/to/villa [--real]
set -euo pipefail
v=$(realpath "$1")
test "$(git -C "$v" rev-parse HEAD)" = 54e1f07ad8097953035351f4b1db834ee1d59c99
build=$(mktemp -d)
core="$v/volume-cartographer/core"
mkdir "$build/vc_reader"
ln -s "$v/vc_reader/src/cpp" "$build/vc_reader/native"
flags=(-std=c++20 -O1 -DNDEBUG -Wno-deprecated-enum-enum-conversion -I"$build"
       -I"$core/include" -I"$v/vc_object_store/include" -I"$v/vc_reader/include"
       -I/usr/include/opencv4 -I/usr/include/eigen3)
g++ "${flags[@]}" -ffunction-sections -fdata-sections -Wl,--gc-sections tests/native/io.cpp \
    "$core/src/PointCollections.cpp" "$v/vc_reader/src/cpp/tifxyz/tifxyz.cpp" -o "$build/io"
g++ "${flags[@]}" tests/native/inpaint.cpp "$core/src/InpaintSurface.cpp" \
    -lceres -lglog -lopencv_core -lopencv_imgproc -o "$build/inpaint"
python scripts/check_native.py "$build" "${@:2}"
