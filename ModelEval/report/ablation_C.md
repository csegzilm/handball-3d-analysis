# Ablation C – honnan jönnek az emberek: SAM2-trackek vagy a modell saját detektora/trackere

**Baseline:** a modell a SAM2-trackekkel (a rangsorolt beállítás). **Variáns:** a modell úgy, ahogy a szerzők kiadták, a saját detektorával vagy trackerével. Lefedettség: az összes referencia-emberen. Minőség: a rögzített közös embercsoport (a hat baseline modell közös halmaza) azon részén, amelyet a natív változat is megtalált, a baseline-t pontosan ugyanezeken a sorokon értékelve. Így a Δ csak a dobozok forrásának hatását méri. Δ = natív − SAM2, a két videó átlaga, 95%-os CI párosított blokkos bootstrappel. A **félkövér** érték azt jelzi, hogy a CI nem tartalmazza a 0-t.

*A GVHMR és az NLF párjainál a mesh-sziluetteket CPU-n, OpenCV-vel rajzoltuk ki mindkét oldalon (a GPU foglalt volt). Ez nem pixelre azonos a pytorch3d-vel (átlagos IoU egymáshoz kb. 0,91–0,94), ezért ezeknél a sorainál a sil_iou abszolút értéke nem vethető össze a többi modellével. A Δ viszont igen, mert a pár mindkét tagja ugyanúgy készült. A többi metrika nem használja a sziluettet.*

## Lefedettség, hamis emberek, költség

| Modell | lefedettség SAM2 → natív (%) | Δ [95% CI] | fő/frame SAM2 / natív | illesztetlen sorok SAM2 / natív | ID-váltás/100 frame SAM2 / natív | s/frame SAM2 (+tracker) / natív | állandósult s/frame natív |
|---|---|---|---|---|---|---|---|
| **SAM 3D Body** → SAM 3D Body (saját detektor) | 94.2 → 84.4 | -9.8 [-11.8, -7.7] | 20.1 / 17.6 | 264 / 156 | 1.1 / – | 3.75 / 3.21 | 3.13 |
| **WHAM** → WHAM (saját tracker) | 95.1 → 43.7 | -51.4 [-54.0, -48.4] | 19.7 / 8.8 | 141 / 29 | 0.0 / 3.0 | 2.32 / 0.89 | – |
| **GVHMR** → GVHMR (saját tracker) | 95.7 → 62.5 | -33.2 [-35.3, -30.8] | 19.7 / 12.5 | 116 / 18 | 0.0 / 0.5 | 2.05 / 0.88 | – |
| **NLF** → NLF (saját detektor) | 91.3 → 70.8 | -20.4 [-22.3, -18.4] | 20.1 / 14.3 | 391 / 43 | 0.8 / – | 1.63 / 0.86 | 0.17 |
| CoMotion (csak saját) | – → 46.5 | | – / 10.2 | – / 176 | – / 11.2 | – / 0.39 | 0.23 |
| PromptHMR (csak saját) | – → 72.9 | | – / 18.0 | – / 626 | – / 3.7 | – / 2.34 | – |

Az illesztetlen sorok olyan rekonstruált emberek, akiket a modell talált, de egyik referencia-emberhez sem illeszkednek: kispadon ülők, nézők, téves detekciók (frame-szám összesen, a két videó átlaga). A SAM2-trackekhez képest mért ID-váltás a SAM2-es oldalon a box-illesztés zajszintje (két közeli ember boxa felcserélődhet); a tracking nélküli képenkénti változatoknál (SAM 3D Body és NLF saját detektorral) nem értelmezhető (–).

## Minőség ugyanazokon az embereken (Δ = natív − SAM2)

| Modell | sorok (közös halmazból megtalálva) | sil_iou | pck10 | pck20 | acc2d | acc3d | acc_depth | ground_med | ground_inl | stature_std |
|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body (saját detektor) | 2877/2924 (98%) | -0.000 [-0.001, +0.000] | -0.0 [-0.1, +0.0] | -0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.1] | +0.2 [-0.4, +0.8] | +0.5 [-6.2, +6.8] | +0.3 [-0.5, +1.1] | -0.2 [-0.8, +0.2] | -0.0 [-0.1, +0.0] |
| WHAM (saját tracker) | 2126/2924 (73%) | **-0.026 [-0.030, -0.021]** | **+1.6 [+1.0, +2.1]** | +0.2 [-0.1, +0.3] | -0.1 [-0.1, +0.0] | **+1.1 [+0.3, +2.4]** | **+26.4 [+15.6, +38.1]** | -1.3 [-4.2, +1.6] | -0.6 [-2.1, +1.0] | -0.0 [-0.3, +0.1] |
| GVHMR (saját tracker) | 2686/2924 (92%) | **-0.003 [-0.004, -0.001]** | **-0.2 [-0.3, -0.1]** | -0.0 [-0.1, +0.0] | **+0.0 [+0.0, +0.0]** | **-0.2 [-0.4, -0.0]** | -1.7 [-6.0, +2.6] | -0.2 [-2.9, +2.1] | **-1.6 [-3.1, -0.0]** | -0.0 [-0.5, +0.3] |
| NLF (saját detektor) | 2747/2924 (94%) | +0.000 [-0.002, +0.002] | -0.0 [-0.2, +0.2] | -0.0 [-0.2, +0.1] | **+0.2 [+0.1, +0.3]** | **+7.2 [+5.0, +9.8]** | +5.6 [-22.2, +34.7] | +0.8 [-1.2, +3.0] | +0.2 [-1.3, +1.7] | -0.2 [-0.6, +0.3] |

Irányok: ↑ jobb: sil_iou, pck10, pck20, ground_inl; ↓ jobb: acc2d, acc3d, acc_depth, ground_med, stature_std.

## Abszolút értékek (natív változat, ugyanazokon a sorokon)

| Modell | sil_iou | pck10 | pck20 | acc2d | acc3d | acc_depth | ground_med | ground_inl | stature_std |
|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body (saját detektor) | 0.711 | 89.5 | 94.8 | 2.8 | 40.2 | 184.9 | 12.4 | 57.5 | 2.5 |
| WHAM (saját tracker) | 0.592 | 88.2 | 95.5 | 2.4 | 18.8 | 176.8 | 13.3 | 60.0 | 1.2 |
| GVHMR (saját tracker) | 0.645 | 89.0 | 95.0 | 1.8 | 12.2 | 100.1 | 14.4 | 55.9 | 1.2 |
| NLF (saját detektor) | 0.670 | 88.8 | 94.9 | 3.7 | 69.8 | 440.8 | 13.9 | 58.7 | 4.3 |
| CoMotion | 0.546 | 80.7 | 93.9 | 2.8 | 35.2 | 239.4 | 21.4 | 54.4 | 1.2 |
| PromptHMR | 0.537 | 69.4 | 92.1 | 1.6 | 9.9 | 82.4 | 21.8 | 53.4 | 0.8 |

A sebességadatok forrása: `~/ModelEval/bench/report/bench_baseline.csv` (szabad GPU, renderelés nélkül, 3 ismétlés mediánja, a két videó átlaga).
