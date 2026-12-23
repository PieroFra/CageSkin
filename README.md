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
`cageskin_i18n.py` carries a complete EN/IT dictionary (91 keys per language, identical key sets, identical `str.format` placeholders). `cageskin_ui.py` exposes a deterministic gate:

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

### Verified results (`2026-12-23`, `v0.4.0`)

| Suite | Blender `5.2.0 LTS` | Blender `5.3.1` |
|---|---|---|
| `test_cageskin_mvp.py` | `RISULTATO passati=35 falliti=0 totale=35` | `RISULTATO passati=35 falliti=0 totale=35` |
| `test_cageskin_bughunt_stress.py` | `BUGHUNT_RISULTATO passati=17 falliti=0 totale=17` | `BUGHUNT_RISULTATO passati=17 falliti=0 totale=17` |
| `test_cageskin_v02_islands_antibleed.py` | `RISULTATO passati=69 falliti=0 totale=69` | `RISULTATO passati=69 falliti=0 totale=69` |
| `test_cageskin_real_assets_v02.py` | `REAL_ASSETS_RISULTATO passati=35 falliti=0 totale=35` | `REAL_ASSETS_RISULTATO passati=35 falliti=0 totale=35` |
| `test_cageskin_v03_pose_qa.py` | `RISULTATO passati=98 falliti=0 totale=98` | `RISULTATO passati=98 falliti=0 totale=98` |
| `test_cageskin_real_assets_v03.py` | `REAL_ASSETS_V03_RISULTATO passati=23 falliti=0 totale=23` | `REAL_ASSETS_V03_RISULTATO passati=23 falliti=0 totale=23` |
| `test_cageskin_v04_presets_i18n.py` | `RISULTATO passati=47 falliti=0 totale=47` | `RISULTATO passati=47 falliti=0 totale=47` |
| `test_cageskin_v04_presets_synergy_i18n.py` | `RISULTATO passati=160 falliti=0 totale=160` | `RISULTATO passati=160 falliti=0 totale=160` |
| **Total** | **`484/484` PASS (`0` failures)** | **`484/484` PASS (`0` failures)** |

The v0.4.0 suites cover the preset tables and their real application (including preset → user override → shape keys → Edit/Pose mode → `overwrite_weights=False` preservation), synergy detection with no sibling / partial install / renamed operator class / all four at once, handoff execution and exception isolation, EN/IT dictionary parity and placeholder parity, the UI probe in both languages, `100k+` triangle performance, three register/unregister cycles, and regression checks for the bugs found in the bug hunt.

## Benchmarks (`v0.4.0`, headless, `AMD Ryzen 9 9900X`)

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
& 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' --command extension build --source-dir cageskin --output-filepath dist\cageskin-0.4.0.zip
```

## License

GPL-3.0-or-later. Copyright (C) 2026 Pierfrancesco Diodato.
