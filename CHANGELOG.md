# Changelog

All notable changes to CageSkin. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-24

First production release: the v0.4.0 GUI gate findings are fixed, the pipeline is
proven to survive a round trip through Blender's glTF/FBX importers and Godot 4.3,
and the package ships as a validated Blender Extension.

### Fixed

- **Localized audit summary** (`cageskin/cageskin_audit.py`): `MeshAuditReport.to_summary_lines()`
  now renders through `cageskin_i18n` (`sum.*`, `risk.*` keys), so the Italian panel shows
  `Vertici:`, `Bordi non-manifold:`, `Isole:`, `Rischio: ALTO (...)`. English output is
  byte-identical to v0.1, including the tested tokens `Verts:` and `orphans=0`.
- **Localized enum labels** (`cageskin/cageskin_enums.py`, `cageskin/__init__.py`): `rigid_island_mode`
  and `mirror_mode` resolve their items through language-aware callables, so the Italian panel reads
  `Accessori Auto`, `Tutte Secondarie`, `Solo Verifica`, `Media L/R`, `Copia +X a -X`. Identifiers
  (`AUTO`, `ALL_SECONDARY`, `OFF`, `CHECK`, `AVERAGE`, `L_TO_R`, `R_TO_L`) and defaults are unchanged,
  so presets, saved scenes and operator code keep working.
- **Heatmap no longer overwrites the Pose QA summary** (`cageskin/cageskin_ops.py`): the heatmap
  writes the new `last_heatmap_summary` property, so `Spikes: N -> 0` stays visible in the panel
  ("4. Pose QA & Smooth" draws both boxes). `last_status` still reports the heatmap result.
- **`cageskin.audit_mesh` updates `last_status`** (`cageskin/cageskin_ops.py`): the status line now
  reads `CageSkin Audit: <risk>` (`Analisi CageSkin: ALTO (...)` in Italian) like every other operator.
- **`tests/_run_all.sh`** registers every suite, including `test_cageskin_v04_presets_i18n.py`
  and the two new v1.0.0 suites.

### Added

- `tests/test_cageskin_v10_gate_fixes.py` (`54` checks): one regression per gate finding, plus
  i18n parity for the new keys, the enum identifier freeze and the `ui_probe` gate in EN and IT.
- `tests/test_cageskin_v10_engine_roundtrip.py` (`33` checks): synthetic multi-part character,
  full pipeline, `.glb` + `.fbx` export, re-import in a factory-clean Blender, and the engine
  contract - UV delta `0.0`, `<= 4` influences, `0` orphans, deform vertex groups == deform bones,
  spike-free stress pose - with a Godot 4.3 headless smoke test when the tooling is installed.
- `tests/bench_cageskin_v100.py` + `docs/benchmarks_v100.md`: reproducible
  `Blender Native Automatic Weights` vs `CageSkin v1.0.0` benchmark on a real AI asset, a
  `118k`-triangle dense non-manifold mesh and a multi-part character.
- `docs/gui_gate_v040/`: evidence of the v0.4.0 GUI gate that produced the findings fixed here.

### Changed

- `bl_info["version"]` and `blender_manifest.toml` bumped to `1.0.0`
  (`blender_version_min` stays `4.2.0`, license stays `GPL-3.0-or-later`).
- i18n dictionary grew from `91` to `116` keys per language (EN/IT parity and `str.format`
  placeholder parity enforced by the suites).
- The two v0.4.0 suites now assert the release version once, from the manifest and `bl_info`.

### Verified

- Full headless matrix (`tests/test_cageskin_*.py`) green on Blender `4.2.23 LTS`, `5.2.0 LTS`
  and `5.3.1`: `571/571` checks, `falliti=0`, local `CAGESKIN_PERF_BUDGET_S` default (`1.5`).
- GLB round trip: UV delta `0.0` (per-polygon signature), `0` orphans, `<= 4` influences,
  `11` deform groups for `11` deform bones, `0` pose spikes at the `45` deg stress pose.
- Godot 4.3 headless: `ENGINE_CHECK_OK | engine=4.3-stable | bones=11 | seg_bones=11 | meshes=1`.
- `blender --command extension validate cageskin` clean, `dist/cageskin-1.0.0.zip` built and
  installed from file into an isolated `BLENDER_USER_CONFIG`.

## [0.4.0] - 2026-12-23

Phase 3: 1-click source presets, zero-dependency suite synergy hooks, bilingual EN/IT UI with a
deterministic `ui_probe` gate, and the high-density numpy/BVHTree fast path
(`484/484` headless checks on Blender `5.2.0 LTS` and `5.3.1`).

## [0.3.0] - 2026-12-23

Phase 2: pose-spike detector with automatic repair, boundary weight smoothing, L/R symmetry
check/average/copy, and the non-destructive weight heatmap.

## [0.2.0] - 2026-12-23

Phase 1: connected-island classifier, rigid island binding with accessory protection, and the
fused-limb anti-bleed guard.

## [0.1.0] - 2026-12-23

Initial release: audit, conservative clean (UV preserving), watertight voxel proxy skinning with
bone-heat rescue, weight QA with a `4`-influence cap.
