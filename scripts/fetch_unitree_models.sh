#!/usr/bin/env bash
# Fetch the official Unitree robot descriptions (URDF + meshes, BSD-3-Clause) at a pinned commit.
# They are not committed here: ~100 MB of meshes. Run once before building.
set -euo pipefail
COMMIT=9f64f72886f224f1b9fb040aac9fa80c68864c99   # unitreerobotics/unitree_ros, 2026-12-09
DEST="$(cd "$(dirname "$0")/.." && pwd)/src/qnav_description/models/unitree"
if [ -f "$DEST/.commit" ] && [ "$(cat "$DEST/.commit")" = "$COMMIT" ]; then echo "models already at $COMMIT"; exit 0; fi
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
git -C "$TMP" init -q && git -C "$TMP" remote add origin https://github.com/unitreerobotics/unitree_ros.git
git -C "$TMP" sparse-checkout set robots/go2_description robots/a2_description robots/as2_description
git -C "$TMP" fetch -q --depth 1 --filter=blob:none origin "$COMMIT" && git -C "$TMP" checkout -q FETCH_HEAD
rm -rf "$DEST" && mkdir -p "$DEST"
for r in go2 a2 as2; do
  src="$TMP/robots/${r}_description"; mkdir -p "$DEST/$r"
  cp -r "$src/urdf" "$DEST/$r/"; [ -d "$src/meshes" ] && cp -r "$src/meshes" "$DEST/$r/"; [ -d "$src/dae" ] && cp -r "$src/dae" "$DEST/$r/"
done
curl -fsSL "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/$COMMIT/LICENSE" -o "$DEST/LICENSE" || true
echo "$COMMIT" > "$DEST/.commit"; echo "fetched Unitree models into $DEST"
