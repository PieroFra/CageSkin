# CageSkin — Evolution Roadmap (`v0.1.0` -> `v1.0.0`)

Verified baseline (`v0.1.0`, 2026-12-23):
- `52/52` headless checks passed on Blender `5.2.0 LTS` (`35` MVP + `17` bug-hunt/stress) and `35/35` on Blender `5.3`.
- EEVEE pose render verified (zero UV tearing, zero spikes, smooth limb/spine deformation).
- Benchmarks (Blender 5.2 headless): `1.1k tris` `45.1 ms`, `4.6k tris` `57.7 ms`, `18.4k tris` `107.0 ms`.
- Official Extension package `cageskin-0.1.0.zip` built and validated via `blender --command extension build`.

Verified `v0.4.0` (`2026-12-23`):
- `484/484` headless checks passed (`0` failures) on Blender `5.2.0 LTS` **and** `484/484` on Blender `5.3.1`:
  `35` MVP + `17` bug-hunt/stress + `69` islands/anti-bleed + `35` real assets v0.2 + `98` pose QA + `23` real assets v0.3 + `47` presets/i18n + `160` presets/synergy/i18n.
- UI probe gate: `flagged=0` in EN and IT (`46` labels checked, widest label `154.0 px` EN / `146.0 px` IT, Sidebar budget `186 px`).
- High-density: `117,900` tris `58,960` verts → audit `132.1 ms` (5.2) / `160.4 ms` (5.3), full pipeline `913.5 ms` (5.2) / `1,040.6 ms` (5.3), budget `< 1.5 s`.
- Chunked BVHTree transfer on `117,900` tris with shape keys: `232.8 ms` → `141.2 ms` (`1.65x`, 5.2) and `196.0 ms` → `169.3 ms` (`1.16x`, 5.3) versus the `v0.3.0` scalar loop (interleaved A/B runs, min of 3).
- Official Extension package `cageskin-0.4.0.zip` built and validated; isolated install verified in a temporary `BLENDER_USER_CONFIG`.

Verified `v1.0.0` (`2026-12-24`, Phase 4, local release prep):
- `571/571` headless checks passed (`0` failures) on Blender `4.2.23 LTS`, `5.2.0 LTS` **and** `5.3.1` with the local perf budget at its default (`1.5 s`):
  `35` MVP + `17` bug-hunt/stress + `69` islands/anti-bleed + `35` real assets v0.2 + `98` pose QA + `23` real assets v0.3 + `47` presets/i18n + `160` presets/synergy/i18n + `54` gate fixes + `33` engine round trip.
- GUI-gate discrepancies closed: localized audit summary (`Vertici:`, `Rischio: ALTO (...)`) with EN tokens byte-identical, localized `rigid_island_mode` / `mirror_mode` labels with frozen identifiers, dedicated `last_heatmap_summary` (the Pose QA result is no longer overwritten), `Audit` writes `last_status`. `ui_probe` still `flagged=0` in EN and IT.
- Engine round trip on a synthetic multi-part character (`13` shells, `11` deform bones): `.glb` and `.fbx` re-imported with UV delta `0.000000`, `0` orphans, `<= 4` influences, `11` deform groups == `11` deform bones, `0` pose spikes (`1.80x` max stretch). Godot 4.3 headless: `ENGINE_CHECK_OK | engine=4.3-stable | bones=11 | seg_bones=11 | meshes=1`.
- Before/After benchmark (`docs/benchmarks_v100.md`): on the real `Xbot` asset native `Automatic Weights` leaves `3,610` orphans and `218` pose spikes (`15.64x`), CageSkin delivers `0` / `0` / `1.58x` / UV `0.0`; on a `120,344`-triangle dense non-manifold mesh native binds nothing (`60,254` orphans) while CageSkin binds every vertex in `1.08 s`.
- Official Extension package `cageskin-1.0.0.zip` built and validated; isolated `extension install-file` verified in a temporary `BLENDER_USER_CONFIG`.

---

## Phase 1 — `v0.2.0`: Rigid Island Binding & Accessory Protection
**Goal:** Handle multi-part AI characters (eyes, helmet, armor plates, swords, jewelry, capes) that deform badly under soft voxel weights.
1. **Connected-Island Classifier (`cageskin_islands.py`):**
   - Segment disconnected shells by volume + vertex count + proximity to head/hand/torso bones.
   - Distinguish true dust (`< 0.1%` volume AND `< 32` faces) from legitimate small parts (eyes, buttons, teeth) so Clean never eats eyes.
2. **Rigid Island Weighting:**
   - Option to assign uniform `1.0` weight of the nearest bone to rigid accessories (armor, helmet, sword, eyes) instead of soft gradient bleeding.
3. **Fused-Limb Anti-Bleed Guard:**
   - Post-transfer weight filter using geodesic/normal angle checks so weights do not bleed across tight gaps (e.g., cape touching legs, arm touching torso).
- **Verify:** Headless test with detached eyes + helmet + sword + fused cloak-to-leg gap (`0` bleed, rigid islands have `std(weight) == 0.0`).

## Phase 2 — `v0.3.0`: Pose-Spike Detector, Weight Smoothing & L/R Symmetry
**Goal:** Automated QA that catches skinning defects before export to Unity/Unreal/Godot.
1. **Automated Pose Stress & Spike Detector (`cageskin_pose_qa.py`):**
   - Temporarily tests standard limb rotations (`±45°` arms/legs/spine) on depsgraph, computes edge-stretch ratio per vertex, flags spike vertices (`stretch > 3.0x`) and selects/fixes them via neighbor weight averaging.
2. **Boundary Weight Smooth + L/R Mirror Check:**
   - Iterative Laplacian weight smooth limited to deform groups, preserving 4-weight cap and normalization.
   - Optional X-mirror weight symmetry pass for symmetric characters (`*.L` <-> `*.R`).
3. **Interactive Weight Heatmap Preview:**
   - 1-click toggle to visualize orphan vertices (red) and `> 4` influence vertices (yellow) via temporary vertex color attribute (restored cleanly on toggle off).
- **Verify:** Synthetic spike vertex injected -> detector finds exact vertex index and reduces stretch ratio `< 1.5x` automatically.

## Phase 3 — `v0.4.0`: Presets, Suite Synergy & Localization (IT/EN) — **DELIVERED**
**Goal:** Zero-friction UX for Hunyuan3D / Tripo / Meshy / Rodin users and optional integration with the `PieroFra` suite.
1. **1-Click Source Presets (`cageskin_presets.py`):**
   - `Hunyuan3D / Rodin Static (Dense Soup)` (voxel res 72, dust purge on, 4-cap, rigid islands off).
   - `Meshy / Tripo Character (Multi-Part)` (voxel res 64, rigid island mode on, 4-cap).
   - `High-Density Sculpt (150k+ tris)` (fast `numpy` audit + proxy res 80 + `BVHTree` chunking).
2. **Zero-Dependency Suite Synergy Hooks (`cageskin_synergy.py`):**
   - Dynamic detection of `ctrl_def`, `auto_copy_transforms_def`, `intelligent_uv`, `flexforge` through `context.preferences.addons` plus a real `bpy.ops` namespace probe (renamed operator classes still detected, partial installs simply hidden).
   - Optional handoff buttons in the panel footer, selection/mode restored after the call, sibling exceptions and cancellations contained, zero hard imports.
3. **Bilingual UI (EN/IT) & UI Probe Gate (`cageskin_i18n.py`, `cageskin_ui.py`):**
   - Complete EN/IT dictionary (`91` keys per language, identical key sets and `str.format` placeholders) covering panel labels, operator tooltips, status lines and error messages.
   - `ui_probe` / `ui_probe_report` measure every visible label with `blf.dimensions` against the Sidebar budget and flag missing translations, unresolved placeholders and over-wide labels.
- **Verified:** `RISULTATO passati=160 falliti=0 totale=160` on Blender `5.2.0 LTS` and `5.3.1`; `ui_probe` `flagged=0` in EN and IT; all presets exercised on a `117,900`-triangle stress mesh inside the `1.5 s` budget.

## Phase 4 — `v1.0.0`: Production Release & Blender Extensions Launch — **DELIVERED (local)**
**Goal:** Ship `CageSkin v1.0.0` as the first free GPL AI-Mesh RigPrep add-on on `extensions.blender.org`.
1. **Full Pre-Publish Gate:** **DONE (local)**
   - GUI gate findings of `v0.4.0` fixed with one regression each (`tests/test_cageskin_v10_gate_fixes.py`, `54` checks).
   - Before/After benchmark table (`docs/benchmarks_v100.md`): `Blender Native Automatic Weights` leaves `3,610` orphans / `218` spikes / `15.64x` on `Xbot` and binds nothing on the `120k` dense mesh, while `CageSkin v1.0.0` delivers `0` orphans, `<= 4` influences, UV delta `0.0` and `0` spikes.
   - Blender `4.2.23 LTS`, `5.2.0 LTS`, `5.3.1` matrix green (`571/571`); engine round trip in glTF, FBX and Godot 4.3 headless (`tests/test_cageskin_v10_engine_roundtrip.py`, `33` checks).
2. **Distribution & Marketing:** **PENDING (maintainer)**
   - `v1.0.0` release ZIP + `SHA256.txt` built and verified locally (`dist/`); GitHub release, `PieroFra/README.md` sync, Blender Extensions submission, Blender Artists and `r/blender` showcases are maintainer actions.


