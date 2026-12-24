# Release progress - CageSkin `v1.0.0`

Handoff note so the next session can pick up without re-deriving state.
Written `2026-12-24` at the end of the local release-prep session (branch `release-1.0.0`).

## Done in this session (branch `release-1.0.0`)

| Item | State |
|---|---|
| GUI-gate discrepancies (`docs/gui_gate_v040/report.md`) | all 5 fixed, one regression each in `tests/test_cageskin_v10_gate_fixes.py` (`54` checks) |
| Engine round trip | `tests/test_cageskin_v10_engine_roundtrip.py` (`33` local / `32` on CI without Godot), glTF + FBX + Godot 4.3 `ENGINE_CHECK_OK` |
| Benchmarks | `tests/bench_cageskin_v100.py` + `docs/benchmarks_v100.md` (verbatim run output) |
| Headless matrix | `571/571`, `falliti=0` on Blender `4.2.23 LTS`, `5.2.0 LTS`, `5.3.1` with the local `1.5 s` perf budget |
| Real GUI UI probe | `flagged=0` EN and IT (`52` labels, `min_safe_width` `389` px EN / `387` px IT) |
| Extension package | `dist/cageskin-1.0.0.zip` (`70,512` bytes, sha256 `bb2d844eb371f07dfc3ff4597942dfbd48969ca4827f188d687ad160d9d98ada`), `dist/SHA256.txt` |
| Isolated install | `extension install-file` into a temporary `BLENDER_USER_RESOURCES`, `ISO_VERDICT OK` (module `bl_ext.user_default.cageskin`, `12` operators, `last_heatmap_summary` present); temp folder removed |
| CI | run `51601377083` on branch `release-1.0.0`: 5/5 jobs `success`; trigger restored to `main` only before this commit |

## Left to the maintainer (deliberately not done here)

1. Review the diff of `release-1.0.0` against `main`, then merge (fast-forward or PR).
2. Create the GitHub release `v1.0.0` and attach `dist/cageskin-1.0.0.zip` + `dist/SHA256.txt`
   (`dist/` is gitignored, so the artefact only lives locally and in CI artifacts).
3. Publish on `extensions.blender.org` (skills `publisher-extensions` / `addon-publisher`).
4. Community posts: Blender Artists thread and `r/blender` (skills `publisher-artists`,
   `publisher-reddit`), with the demo GIF/video that is still to be produced.
5. Optional: run the real 5.2 GUI gate again on the `1.0.0` ZIP to attach class-(b) evidence
   for the localized enum labels and the new heatmap box (`addon-gui-gate` skill).

## Known measurement notes

- `dist/` is gitignored: the ZIP and `SHA256.txt` are not committed by design (CI rebuilds them).
- The `real_assets_v02` / `real_assets_v03` suites print `skipped=1` and `totale=0` on CI because
  the `.glb` corpus is not in the repo; the local matrix (`571/571`) runs with it.
- `bughunt_stress` reports `16` checks on CI vs `17` locally, and `v02_islands_antibleed` `68`
  vs `69`: the extra check is the EEVEE pose render, which is skipped when no GPU is available.
- `v10_engine_roundtrip` reports `32` on CI vs `33` locally: the difference is the Godot check,
  printed as `GODOT_ROUNDTRIP NOT EXECUTED | reason=godot_import_check.py not found`.
