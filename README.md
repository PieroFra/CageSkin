# CageSkin

Free, GPL-3.0-or-later Blender add-on (`4.2 LTS` – `5.2+`) that cleans AI-generated / non-manifold meshes, rescues failed `Bone Heat Weighting`, and transfers game-ready skinning without touching UVs or textures.

Pure Python: `bpy`, `bmesh`, `mathutils`, `numpy` only. No external dependency, no network access, no bundled binaries.

## Why CageSkin?

Meshes from Hunyuan3D, Tripo, Meshy, and Rodin often ship as dense, non-manifold triangle soups with detached dust shells and zero-area triangles. Blender's native `With Automatic Weights` (`Bone Heat Weighting`) fails on them, while voxel-remeshing the target mesh directly destroys its UVs and PBR textures.

**CageSkin solves this in one click:**
1. **Audit:** counts non-manifold edges, zero-area faces, floating dust islands, UV layers, materials, and bones outside the bounding box.
2. **Conservative Clean (Keep UVs):** removes detached dust shells and degenerate faces while leaving UVs, seams, and materials untouched.
3. **Watertight Proxy Skinning (Bone Heat Rescue):** generates a temporary watertight Voxel proxy, skins the proxy (with automatic 10x tiny-mesh scale guard and a pure-Python/`numpy` inverse-distance fallback if Bone Heat still fails), transfers weights back to the untouched original mesh via `DATA_TRANSFER`, and destroys the temporary proxy.
4. **Weight QA & 4-Cap:** rescues 0-weight orphan vertices via `KDTree`, caps influences to `<= 4` per vertex (Unity/UE5/Godot), and normalizes weights to `1.0`.

## What's new in `v1.0.0` (Phase 4)

### GUI-gate fixes (IT localization + panel state)

Every finding of the `v0.4.0` GUI gate (`docs/gui_gate_v040/report.md`) is closed:

- **The audit summary is localized.** `MeshAuditReport.to_summary_lines()` renders through the
  dictionary, so the Italian panel reads `Vertici:`, `Bordi non-manifold:`, `Isole:`,
  `Rischio: ALTO (Bone Heat probabilmente fallisce ...)` instead of English lines. The English
  output is byte-identical to `v0.1.0`, tested tokens (`Verts:`, `orphans=0`, `CageSkin Audit: <risk>`)
  included.
- **Enum values are localized without touching their identifiers.** `rigid_island_mode` and
  `mirror_mode` resolve their items through `cageskin_enums.py` callables: `Accessori Auto`,
  `Tutte Secondarie`, `Off (Morbido)`, `Solo Verifica`, `Media L/R`, `Copia +X a -X`, `Copia -X a +X`.
  Identifiers (`AUTO`, `ALL_SECONDARY`, `OFF`, `CHECK`, `AVERAGE`, `L_TO_R`, `R_TO_L`), defaults and
  every preset write are unchanged, so saved scenes keep loading.
- **The heatmap no longer eats the Pose QA result.** It writes the new `last_heatmap_summary`
  property, so `Spikes: N -> 0` stays on screen while the heatmap state is shown in its own box.
- **`Audit` now updates the status bar** with `CageSkin Audit: <risk>` (`Analisi CageSkin: ALTO ...`),
  like every other operator.

### Engine round trip (glTF + FBX + Godot 4.3)

`tests/test_cageskin_v10_engine_roundtrip.py` builds a synthetic multi-part character
(`13` shells, `11` deform bones), runs the full pipeline, exports `.glb` and `.fbx`, and re-imports
both into a factory-clean Blender:

| Check | Result |
|---|---|
| UV delta across the round trip (per-polygon signature) | `0.000000` (glTF and FBX) |
| Orphan vertices after re-import | `0` |
| Influences per vertex after re-import | `<= 4` |
| Deform vertex groups vs deform bones | `11` == `11` |
| Stress pose (`10` poses, `45°`) after re-import | `0` spikes, `1.80x` max stretch |
| Godot 4.3 headless | `ENGINE_CHECK_OK \| engine=4.3-stable \| bones=11 \| seg_bones=11 \| meshes=1` |

When the Godot tooling is missing the suite prints `GODOT_ROUNDTRIP NOT EXECUTED | reason=...`
instead of a verdict - never a PASS by inference, and never a CI failure on a bare runner.

### Benchmarks

`docs/benchmarks_v100.md` (harness: `tests/bench_cageskin_v100.py`) compares
`Blender Native Automatic Weights` against `CageSkin v1.0.0` on the real `Xbot` asset, a
`120k`-triangle dense non-manifold mesh and a multi-part character. On `Xbot` native leaves
`3,610` orphans and `218` pose spikes up to `15.64x` stretch; CageSkin delivers `0` orphans,
`0` spikes, `1.58x` and UV delta `0.0`. On the dense mesh native binds nothing at all
(`60,254` orphans); CageSkin binds every vertex in `1.08 s`.

## What's new in `v0.4.0` (Phase 3)

### 1-Click Source Presets
One dropdown sets every parameter for the generator you used:

| Preset | Proxy voxel res | Dust purge | Rigid islands | 4-cap | High-density path |
|---|---|---|---|---|---|
| `Hunyuan / Rodin Static` | `72` | on | `OFF` | `4` | off |
| `Meshy / Tripo Character` | `64` | on | `AUTO` | `4` | off |
| `High-Density Sculpt (150k+)` | `80` | on | `AUTO` | `4` | **on** |

Presets only touch their own parameters: any value you edit afterwards is kept until you pick another preset. Shape keys, existing modifiers and non-deform vertex groups (`Cloth_Pin`, …) are never touched, and the enum can be switched from Edit or Pose mode.

### Zero-Dependency Suite Synergy Hooks
`cageskin_synergy.py` detects four sibling add-ons at runtime — `ctrl_def`, `auto_copy_transforms_def`, `intelligent_uv`, `flexforge` — and shows optional handoff buttons in the panel footer:

- detection reads `context.preferences.addons` (including `bl_ext.*` extension keys) **and** probes the real `bpy.ops` namespace, so a sibling whose operator class was renamed is still found;
- a sibling that is listed but whose operator is missing (partial install) is simply not advertised;
- handoff restores the caller's active object, selection and mode, and a sibling that raises or cancels is contained and reported, never propagated;
- with none of them installed the footer prints one localized line — there is **no hard import** of any sibling module.

### Bilingual UI (EN/IT) + UI probe gate
`cageskin_i18n.py` carries a complete EN/IT dictionary (116 keys per language in `v1.0.0`, identical key sets, identical `str.format` placeholders; a shared `risk.*` mapping localizes the three audit risk levels). `cageskin_ui.py` exposes a deterministic gate:

```python
from cageskin.cageskin_ui import ui_probe_report
ui_probe_report("en")  # {'flagged': 0, 'checked': 46, 'widest_px': 154.0, ...}
ui_probe_report("it")  # {'flagged': 0, 'checked': 46, 'widest_px': 146.0, ...}
```

`ui_probe` measures every visible panel label with `blf.dimensions` at the default UI font, flags missing translations / unresolved placeholders / labels wider than the Sidebar budget (`186 px` for buttons and section headers, `150 px` for property rows), and summary/status lines are wrapped at `WRAP_CHARS = 30` so they cannot be clipped.

## Testing

Every suite is headless and self-contained:

```powershell
& 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' --background --factory-startup --python 'tests\test_cageskin_v04_presets_synergy_i18n.py'
```

Run the whole matrix with `bash tests/_run_all.sh "<blender.exe>" <log-dir>`.

### Verified results (`2026-12-24`, `v1.0.0`)

Headless matrix, local `CAGESKIN_PERF_BUDGET_S` at its default (`1.5`), real-asset folder present,
one Blender at a time:

| Suite | Blender `4.2.23 LTS` | Blender `5.2.0 LTS` | Blender `5.3.1` |
|---|---|---|---|
| `test_cageskin_mvp.py` | `RISULTATO passati=35 falliti=0 totale=35` | `RISULTATO passati=35 falliti=0 totale=35` | `RISULTATO passati=35 falliti=0 totale=35` |
| `test_cageskin_bughunt_stress.py` | `BUGHUNT_RISULTATO passati=17 falliti=0 totale=17` | `BUGHUNT_RISULTATO passati=17 falliti=0 totale=17` | `BUGHUNT_RISULTATO passati=17 falliti=0 totale=17` |
| `test_cageskin_v02_islands_antibleed.py` | `RISULTATO passati=69 falliti=0 totale=69` | `RISULTATO passati=69 falliti=0 totale=69` | `RISULTATO passati=69 falliti=0 totale=69` |
| `test_cageskin_real_assets_v02.py` | `REAL_ASSETS_RISULTATO passati=35 falliti=0 totale=35` | `REAL_ASSETS_RISULTATO passati=35 falliti=0 totale=35` | `REAL_ASSETS_RISULTATO passati=35 falliti=0 totale=35` |
| `test_cageskin_v03_pose_qa.py` | `RISULTATO passati=98 falliti=0 totale=98` | `RISULTATO passati=98 falliti=0 totale=98` | `RISULTATO passati=98 falliti=0 totale=98` |
| `test_cageskin_real_assets_v03.py` | `REAL_ASSETS_V03_RISULTATO passati=23 falliti=0 totale=23` | `REAL_ASSETS_V03_RISULTATO passati=23 falliti=0 totale=23` | `REAL_ASSETS_V03_RISULTATO passati=23 falliti=0 totale=23` |
| `test_cageskin_v04_presets_i18n.py` | `RISULTATO passati=47 falliti=0 totale=47` | `RISULTATO passati=47 falliti=0 totale=47` | `RISULTATO passati=47 falliti=0 totale=47` |
| `test_cageskin_v04_presets_synergy_i18n.py` | `RISULTATO passati=160 falliti=0 totale=160` | `RISULTATO passati=160 falliti=0 totale=160` | `RISULTATO passati=160 falliti=0 totale=160` |
| `test_cageskin_v10_gate_fixes.py` | `RISULTATO passati=54 falliti=0 totale=54` | `RISULTATO passati=54 falliti=0 totale=54` | `RISULTATO passati=54 falliti=0 totale=54` |
| `test_cageskin_v10_engine_roundtrip.py` | `RISULTATO passati=33 falliti=0 totale=33` | `RISULTATO passati=33 falliti=0 totale=33` | `RISULTATO passati=33 falliti=0 totale=33` |
| **Total** | **`571/571` PASS (`0` failures)** | **`571/571` PASS (`0` failures)** | **`571/571` PASS (`0` failures)** |

The `v1.0.0` suites add one regression per GUI-gate finding (localized audit summary, localized
enum values with frozen identifiers, heatmap/Pose QA state separation, `Audit` status line), the
`ui_probe` gate in EN and IT, and the engine round trip (UV delta `0.0`, `<= 4` influences,
deform groups == deform bones, spike-free stress pose after re-import, Godot 4.3 headless).
`tests/_run_all.sh` runs the same ten suites with any Blender executable.

## Benchmarks (`v0.4.0` timing history, headless, `AMD Ryzen 9 9900X`)

For the `v1.0.0` Before/After comparison against `Blender Native Automatic Weights` (real `Xbot` asset, `120k`-triangle dense mesh, multi-part character, with the verbatim run output) see [`docs/benchmarks_v100.md`](docs/benchmarks_v100.md).

| Mesh | Metric | Blender `5.2` | Blender `5.3` |
|---|---|---|---|
| `1,153` tris | audit / proxy skin | `2.5 ms` / `61.4 ms` | `2.5 ms` / `60.9 ms` |
| `4,609` tris | audit / proxy skin | `8.2 ms` / `85.3 ms` | `8.3 ms` / `85.4 ms` |
| `18,433` tris | audit / proxy skin | `30.5 ms` / `177.3 ms` | `41.5 ms` / `231.6 ms` |
| `117,900` tris (`58,960` verts, multi-part) | audit | `132.1 ms` | `160.4 ms` |
| `117,900` tris | full high-density pipeline | `913.5 ms` | `1,040.6 ms` |

High-density BVHTree transfer (`117,900` tris with shape keys, identical data, interleaved A/B runs, min of 3):

| Path | Blender `5.2` | Blender `5.3` |
|---|---|---|
| `v0.3.0` scalar per-vertex loop | `232.8 ms` | `196.0 ms` |
| `v0.4.0` numpy chunked transfer | `141.2 ms` | `169.3 ms` |
| Speed-up | `1.65x` | `1.16x` |

The measured speed-up moves between `1.16x` and `1.65x` depending on machine load (Blender allocator warm-up dominates the variance); the gate only asserts that the vectorized path is used, stays correct (`0` orphans, `4`-cap), and is not slower than the scalar loop.

In `v0.3.0` `high_density_mode` was an inert switch (`chunk_size = 8192 if high_density else 8192`) and the transfer was a per-vertex Python loop; in `v0.4.0` the switch is wired to a `16,384`-vertex chunk, the per-face blend is numpy-vectorized, and `ProxySkinResult.high_density_used` reports the path actually taken.

## Packaging

```powershell
& 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' --command extension validate cageskin
& 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' --command extension build --source-dir cageskin --output-filepath dist\cageskin-1.0.0.zip
```

## License

GPL-3.0-or-later. Copyright (C) 2026 Pierfrancesco Diodato.
