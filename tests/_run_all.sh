#!/usr/bin/env bash
# Run every headless CageSkin suite with a given Blender executable.
# Usage: bash tests/_run_all.sh "/c/Program Files/Blender Foundation/Blender 5.2/blender.exe" /tmp/logs52
set -u
BL="$1"
OUT="$2"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$OUT"
cd "$ROOT" || exit 1

SUITES=(
  test_cageskin_mvp.py
  test_cageskin_bughunt_stress.py
  test_cageskin_v02_islands_antibleed.py
  test_cageskin_real_assets_v02.py
  test_cageskin_v03_pose_qa.py
  test_cageskin_real_assets_v03.py
  test_cageskin_v04_presets_i18n.py
  test_cageskin_v04_presets_synergy_i18n.py
  test_cageskin_v10_gate_fixes.py
  test_cageskin_v10_engine_roundtrip.py
)

for name in "${SUITES[@]}"; do
  f="tests/$name"
  if [ ! -f "$f" ]; then
    echo "=== MISSING $name ==="
    continue
  fi
  echo "=== RUN $name ==="
  "$BL" --background --factory-startup --python "$f" > "$OUT/${name%.py}.log" 2>&1
  rc=$?
  echo "=== DONE $name rc=$rc ==="
  grep -E "RISULTATO|\[FAIL\]" "$OUT/${name%.py}.log" || echo "NO VERDICT LINE ($name rc=$rc)"
done
echo "=== ALL DONE ==="
