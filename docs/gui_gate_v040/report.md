# GUI Gate - v040_20261223_230943

Classe di evidenza: **(b)** - run scriptato nella GUI reale di Blender, cattura automatica, nessuna osservazione umana passo-passo.
Skills seguite: `addon-gui-gate` (procedura di gate) + `blender-gui-capture` (cattura Sidebar).

## Run summary

| Voce | Valore |
|---|---|
| Data/ora | 2026-12-23 23:09:52 -> 23:10:08 (16 s di runtime) |
| Add-on | CageSkin 0.4.0 (manifest `version = "0.4.0"`, `blender_version_min = "4.2.0"`) |
| Metodo di caricamento | `bpy.ops.extensions.package_install_files(filepath=dist\cageskin-0.4.0.zip, repo='user_default', enable_on_install=True)` -> modulo `bl_ext.user_default.cageskin` (`INSTALL_METHOD=extension_install_file`) |
| Blender | 5.2.0 LTS, build hash `fbe6228777e7`, GUI reale (`--factory-startup --no-window-focus`, nessun `--background`) |
| Programma esterno | nessuno |
| Profilo isolato | `%TEMP%\opencode\cageskin_gui\v040_20261223_230943` con `BLENDER_USER_RESOURCES` + `BLENDER_USER_CONFIG` + `BLENDER_USER_SCRIPTS`; repo extensions in `<base>\extensions\user_default` (la `%APPDATA%\Blender Foundation` dell'utente e' rimasta intatta) |
| Asset di scena | `Xbot.glb` (stesso asset di `tests/test_cageskin_real_assets_v02.py`), `Beta_Joints` + `Beta_Surface` uniti: 28.374 verts / 49.112 facce / 1 `UVMap` / 67 ossa deform |
| Artifact | `dist\cageskin-0.4.0.zip` sha256 `6c4afa45c284a49b98dd8881858f53db8e2e091978f7940d69400e5f4b7cb60e` |
| Driver | `gate_driver.py` sha256 `2599976e69b444ad5d9bcf3ca6c736172f1e3750224646c9a8d99aaf10a3eac9` |
| Stderr Blender | 0 byte (`gate_stderr.txt`) |
| Encoding console | UTF-8 senza BOM, terminatori misti CRLF (output C di Blender) + LF (print del driver) |
| Codice add-on | **non modificato**: `git status --porcelain` -> `?? docs/` soltanto |

## Comandi esatti

Ambiente (PowerShell 5.1, `launch.ps1` in questa cartella):

```powershell
$tag  = "v040_20261223_230943"
$base = Join-Path $env:TEMP "opencode\cageskin_gui\$tag"
$env:BLENDER_USER_CONFIG    = Join-Path $base "config"
$env:BLENDER_USER_SCRIPTS   = Join-Path $base "scripts"
$env:BLENDER_USER_RESOURCES = $base
$env:GATE_BASE     = $base
$env:GATE_EVIDENCE = Join-Path $base "evidence"
$env:GATE_SHOTS    = Join-Path $base "shots"
$env:GATE_ZIP      = "c:\Users\checc\Desktop\BLENDER ADDONS\CageSkin\dist\cageskin-0.4.0.zip"
$env:GATE_ASSET    = "c:\Users\checc\Desktop\BLENDER ADDONS\FlexForge\_esperimenti\demo_hq\dl\Xbot.glb"
$env:GATE_ROOT     = "c:\Users\checc\Desktop\BLENDER ADDONS\CageSkin"
$sha = (Get-FileHash -Algorithm SHA256 $env:GATE_ZIP).Hash.ToLower()   # 6c4afa45...
```

Lancio con finestra visibile, redirect console e PID registrato:

```powershell
$bl = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
$p = Start-Process -FilePath $bl -ArgumentList @('--factory-startup','--no-window-focus','--python',
      (Join-Path $env:BLENDER_USER_SCRIPTS 'gate_driver.py')) `
      -RedirectStandardOutput (Join-Path $env:GATE_EVIDENCE 'gate_console.txt') `
      -RedirectStandardError  (Join-Path $env:GATE_EVIDENCE 'gate_stderr.txt') -PassThru
[IO.File]::WriteAllText((Join-Path $env:GATE_EVIDENCE 'blender.pid'), "$($p.Id)")
$finished = $p.WaitForExit(240000)   # budget 4 minuti
if (-not $finished) { Stop-Process -Id $p.Id -Force }
```

Esecuzione reale: `powershell -NoProfile -ExecutionPolicy Bypass -File launch.ps1`.
Un solo driver, un solo lancio per questo run (2 avvii GUI totali nella sessione: vedi Discrepancies).

## Riga verbatim

Da `gate_console.txt` riga 250 (ASCII puro, nessun em dash):

```text
GUI_GATE_RISULTATO passati=32 falliti=0 totale=32
```

## Operatori eseguiti in GUI (dati verbatim da `gate_console.txt`)

Tutti con `temp_override` sull'area VIEW_3D, scena Xbot 28.374 verts / 67 ossa deform.

| Operatore | risultato | last_status | orphans | max influences | UV delta |
|---|---|---|---|---|---|
| `cageskin.audit_mesh` | `{'FINISHED'}` | `''` (scrive solo `last_audit_summary`) | 28374 | 0 | n/a |
| `cageskin.clean_mesh` | `{'FINISHED'}` | `Cleaned: -0 dust (0 faces), kept 93 small, -0 zero-area, -0 loose.` | 28374 | 0 | 0.000000 |
| `cageskin.proxy_skin` | `{'FINISHED'}` | `Skinned (BONE_HEAT_PROXY, proxy 5,136, rigid=51, pruned=580) \| orphans=0 \| maxW=4` | 0 | 4 | 0.000000 |
| `cageskin.weight_qa` | `{'FINISHED'}` | `Weight QA: rescued 0/0, orphans=0, maxW=4, norm=0` | 0 | 4 | 0.000000 |
| `cageskin.pose_spike_qa` | `{'FINISHED'}` | `Pose QA: spikes 1270->0, fixed 3681, stretch 2.14x` | 0 | 4 | 0.000000 |
| `cageskin.toggle_heatmap` (ON) | `{'FINISHED'}` | `Heatmap ON: orphans=0, over=0, valid=28374` | 0 | 4 | n/a |
| `cageskin.toggle_heatmap` (OFF) | `{'FINISHED'}` | `Heatmap OFF: orphans=0, over=0, valid=28374` | 0 | 4 | n/a |
| `cageskin.apply_preset` HUNYUAN_RODIN | `{'FINISHED'}` | `Preset applied: Hunyuan / Rodin Static` | 0 | 4 | n/a |
| `cageskin.apply_preset` MESHY_TRIPO | `{'FINISHED'}` | `Preset applied: Meshy / Tripo Character` | 0 | 4 | n/a |
| `cageskin.apply_preset` HIGH_DENSITY_SCULPT | `{'FINISHED'}` | `Preset applied: High-Density Sculpt (150k+)` | 0 | 4 | n/a |
| `cageskin.audit_mesh` da **EDIT_MODE** | `{'FINISHED'}` | mode `EDIT_MESH` -> `OBJECT`, nessun errore | 0 | 4 | n/a |
| `cageskin.weight_qa` da **POSE** | `{'FINISHED'}` | mode `POSE` -> `OBJECT`, nessun errore | 0 | 4 | n/a |
| `cageskin.audit_mesh` dopo 3x disable/enable | `{'FINISHED'}` | pannello ridisegnato (`items=57`) | 0 | 4 | n/a |

Stato scena a fine sequenza: `MESH_FINAL verts=28374 polys=49112 orphans=0 max_influences=4`, `UV_DELTA_TOTAL=0.000000` su 147.336 loop.

Sommari verbatim del pannello:

```text
AUDIT_SUMMARY='Verts: 28,374 | Faces: 49,112\nNon-manifold edges: 7,366 | Zero-area: 0\nIslands: 94 (dust: 0, 0 faces)\nUV layers: 1 | Materials: 2\nRisk: HIGH (Bone Heat likely fails - use CageSkin Proxy)\nProtected parts: 42 | Rigid accessories: 51\nUnapplied transforms: scale\nDeform bones: 67 (outside bbox: 67)'
POSE_QA_SUMMARY='Pose QA (10 poses, 13 bones)\nSpikes: 1270 -> 0 (fixed 3681)\nMax stretch: 32.16x -> 2.14x'
```

## Orphans

| Momento | blender.exe | Note |
|---|---|---|
| Prima del lancio | 1 (pid 24204) | processo **non mio**: `E:\AI\blender-portable\4.2.23\...\blender.exe --background --python tests/test_cageskin_real_assets_v03.py` |
| Durante il run | pid 28408 | il mio (registrato in `blender.pid`) |
| Dopo il run | 1 (pid 11828, poi 16304) | sempre il processo esterno di sopra, lasciato **non toccato** per regola di convivenza |

Il mio processo e' uscito da solo (`WAIT_FINISHED True`, `EXITCODE 0`, `BLENDER_PROCS_AFTER` non contiene il mio PID): **nessun orfano del gate**, sweep non necessario. Il run 1 (pid 30396) e' uscito allo stesso modo.

Controllo finale a fine sessione (`orphans_check.txt`, 2026-12-23 23:13:09): `BLENDER_COUNT 0`, `GATE_ORPHANS 0` - nessun `blender.exe` residuo, mio o altrui.

## Screenshot e conteggio matched/total

Checks: **32/32**. `matched/total` della riga verbatim = `passati=32` su `totale=32`.

Screenshot (tutti 3840x1925 px, area VIEW_3D massimizzata, sidebar 561 px):

| File | Contenuto | sha256 (breve) |
|---|---|---|
| `shots/sidebar_en.png` | crop Sidebar CageSkin, EN, sezioni 1-3 | `60708401cebd...` |
| `shots/sidebar_it.png` | crop Sidebar CageSkin, IT, sezioni 1-3 | `4d008a71629c...` |
| `shots/sidebar_en_scrolled.png` | crop Sidebar EN dopo 7 scroll, sezioni 1-4 | `6dd2c60a859e...` |
| `shots/sidebar_it_scrolled.png` | crop Sidebar IT dopo 7 scroll, sezioni 1-4 | `c22dcfdebb1f...` |
| `shots/view3d_en.png` / `view3d_it.png` | area View3D intera (viewport + Sidebar) | `47f0b036...` / `8bace9e8...` |
| `shots/view3d_en_scrolled.png` / `view3d_it_scrolled.png` | idem, scrollata | `74d8c59f...` / `c1b12c49...` |
| `shots/viewport_pose.png` | viewport in Pose Mode con mesh deformata | `405f9810...` |
| `shots/sidebar_viewport_pose.png` | crop Sidebar della stessa schermata (stato pannello in Pose Mode) | `a9358848f277...` |
| `shots/view3d_after_cycle.png` | View3D dopo 3x disable/enable | `47f0b036...` (identico a EN: scena statica) |
| `supplementary/render_pose_full.png` | **classe (a), supplementare**: render EEVEE headless della stessa scena+posa (armatura nascosta) | `2d3aadd6...` |

Verifica visiva eseguita leggendo i PNG (non per inferenza):

- **Label troncate: nessuna.** In EN e in IT tutte le etichette visibili sono intere; il probe misura 46 chiavi, `flagged=0`, `widest_px` 154 (EN) / 146 (IT) contro budget 186 px (label) e 150 px (prop). Unico ellipsis a schermo: il campo datablock `Mesh` che mostra `Xbot_GateM...` (nome oggetto troncato da Blender, non una label).
- **Spike: nessuno.** Il dettaglio dei bordi deformati e' verificato a macchina (`POSE_VISUAL angle=45 max_stretch=2.044 spike_vertices=0 threshold=3.0`, e a 62° `max_stretch=2.435 spike_vertices=0`) e a vista sul render supplementare: arti e giunzioni si deformano in modo continuo, nessun triangolo esploso o vertice lanciato lontano.

## VERDETTO

```text
GATE PASS - 2026-12-23 - CageSkin 0.4.0 su Blender 5.2.0 LTS - match 32/32
```

## Discrepancies

1. **Inquadratura della viewport nelle catture GUI (limite della cattura, non dell'add-on).** `viewport_pose.png` e le due `view3d_*.png` mostrano la scena occupata dalle octaedra dei bone dell'armatura: su questo asset i bone stanno in `z 2.42..23.16 m` mentre la mesh occupa `z 0.00..1.81 m` (`BONE_BBOX ... inside_mesh_bbox=0 outside=67`, `arm_mw_scale=(0.01,...)`). Per il controllo visivo degli spike ho quindi usato il render headless in `supplementary/` (classe (a), dichiarata come tale). Per README/trailer: nascondere l'armatura prima dello scatto.
2. **Sommari non localizzati in IT.** `cageskin_audit.py:42-63` (`to_summary_lines`) scrive sempre in inglese: in IT il riquadro "1. Analisi" mostra `Verts:`, `Non-manifold edges:`, `Risk: HIGH (...)`. Le label sono tradotte, i corpi dei sommari no.
3. **Enum non localizzati in IT.** `cageskin/__init__.py:164,169,172` (`rigid_island_mode`) e `:228-231` (`mirror_mode`): a schermo si legge "Isole Rigide: Auto Accessories" e "Simmetria: Average L/R". I preset (`preset.*`) sono invece localizzati.
4. **Il sommario Pose QA viene sovrascritto dalla heatmap.** `cageskin_ops.py:544` scrive in `props.last_pose_qa_summary`: dopo Heatmap ON/OFF il riquadro "4. Pose QA" mostra `Heatmap: OFF (__CageSkin_Heatmap) ...` e il risultato `Spikes: 1270 -> 0` sparisce dal pannello (resta in `last_status`).
5. **`audit_mesh` non aggiorna `last_status`.** `cageskin_ops.py:83` scrive solo `last_audit_summary`: dopo Audit il riquadro di stato resta quello precedente (nel run: `last_status=''`). Incoerenza UX rispetto a tutti gli altri operatori.
6. **Pannello molto alto.** A altezza Sidebar di default le sezioni 5 (bottoni Spike Fix/Smooth/L-R Symm/Heatmap) e il footer Suite Synergy restano sotto il bordo: servono ~3 schermate di scroll. Coperti dal probe (46/46 label, `flagged=0`), non da una cattura visiva completa.
7. **Warning di console: solo rumore del mio harness.** 51 righe `Warning: N x Draw window and swap: ... ms` provengono da `bpy.ops.wm.redraw_timer` usato dal driver per forzare il ridisegno. Il check `no_addon_console_warning` le separa: `addon_warnings=0 harness_ignored=51`. Nessun warning dell'add-on, nessun traceback (`tracebacks_in_capture=0`).
8. **Run 1 superato e sostituito** (`attempts/run1_superseded_gate_console.txt`): 29/30, unico FAIL sul check `no_console_warning` che contava le righe di timing di cui al punto 7; inoltre inquadrava con un `bound_box` locale obsoleto. Il run 2 corregge il check, rafforza la prova di disable/enable (`unregistered=True` su `Scene.cageskin` e `CAGESKIN_PT_main` a ogni ciclo) e inquadra sulla bbox valutata. Il verdetto citato e' quello del run 2.
9. **Stranezze dell'asset Xbot (non dell'add-on).** 7.366 edge non-manifold, 94 isole, 93 "small parts" protette, alcuni frammenti sottili visibili nel render; l'audit chiude `Risk: HIGH`. Coerente con il caso d'uso (mesh AI da salvare), ma il verdetto riguarda il comportamento dell'add-on, non la qualita' dell'asset.
10. **Misura UV**: `UV_DELTA_TOTAL=0.000000` su 147.336 loop, con snapshot keyed `(polygon, vertex)` come in `tests/test_cageskin_real_assets_v02.py`. Un confronto ingenuo per indice di loop dava 0.0635 per riordino dei loop (artefatto di misura, verificato e scartato in preflight).
