# Modell-összehasonlítás – automatikus kiértékelés

A minőségi metrikák (2D, stabilitás, 3D) **minden modellnél ugyanazokon az embereken** számolódnak: azokon a referencia-embereken, akiket mind a hat rangsorolt modell megtalált. A lefedettség az összes emberre vonatkozik.

A metrikák leírása és a módszertan: `~/ModelEval/KIERTEKELES.md`. Referencia: a SAM2-trackek emberei, a SAM2 maszkjai és a Keypoint R-CNN 2D kulcspontjai (egyik modell sem használja bemenetként).

## Összesített rangsor

Súlyok: Lefedettség 0.15, 2D illeszkedés 0.25, Időbeli stabilitás 0.2, 3D konzisztencia 0.3, Sebesség 0.1

| # | Modell | Pontszám (0–1) | Lefedettség | 2D illeszkedés | Időbeli stabilitás | 3D konzisztencia | Sebesség |
|---|---|---|---|---|---|---|---|
| 1 | **SAM 3D Body** | **0.84** | 0.97 | 0.97 | 0.54 | 0.86 | nan |
| 2 | **GVHMR** | **0.78** | 1.00 | 0.93 | 0.95 | 0.68 | 0.00 |
| 3 | **WHAM** | **0.61** | 0.99 | 0.65 | 0.73 | 0.47 | 0.10 |
| 4 | **NLF** | **0.54** | 0.91 | 0.93 | 0.00 | 0.55 | 0.04 |
| 5 | **PromptHMR** | **0.47** | 0.53 | 0.00 | 0.99 | 0.49 | nan |
| 6 | **CoMotion** | **0.44** | 0.00 | 0.43 | 0.51 | 0.43 | 1.00 |

A csoportpontszám a csoport metrikáinak átlaga; egy metrika pontszáma videónként min–max normált a hat modell között (1 = legjobb, 0 = leggyengébb), majd a két videóra átlagolva.

## Metrikák – teszt_video_5mp

| Modell | coverage (%) | sil_iou | pck10 (%) | pck20 (%) | acc2d (%h/f²) | acc3d (mm/f²) | acc_depth (mm/f²) | ground_med (cm) | ground_inl (%) | stature_ok (%) | stature_std (cm) | személy/frame | ID-váltás/100 frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body | 99.3 | 0.696 | 92.4 | 96.0 | 1.5 | 28.8 | 166.2 | 12.2 | 57.4 | 100.0 | 2.5 | 18.8 | 1.2 |
| WHAM | 99.9 | 0.605 | 85.5 | 95.6 | 1.3 | 11.6 | 121.0 | 23.8 | 52.4 | 93.8 | 1.6 | 18.8 | 0.0 |
| GVHMR | 100.0 | 0.666 | 92.1 | 96.3 | 0.9 | 8.2 | 75.0 | 15.3 | 55.3 | 56.2 | 1.5 | 18.8 | 0.0 |
| NLF | 98.2 | 0.682 | 91.9 | 96.3 | 2.1 | 46.7 | 385.5 | 15.8 | 55.1 | 93.8 | 4.1 | 18.8 | 1.2 |
| CoMotion | 49.6 | 0.546 | 81.1 | 94.6 | 1.7 | 24.9 | 184.8 | 22.3 | 53.8 | 25.0 | 1.3 | 10.2 | 15.4 |
| PromptHMR | 92.7 | 0.527 | 71.6 | 92.6 | 0.9 | 8.1 | 61.5 | 27.9 | 50.8 | 87.5 | 0.7 | 23.0 | 5.6 |
| *WHAM (saját tracker)* | 48.7 | 0.603 | 91.5 | 96.7 | 1.3 | 13.2 | 120.4 | 17.7 | 56.5 | 100.0 | 0.9 | 9.1 | 3.7 |
| *SAM 3D Body (saját detektor)* | 91.7 | 0.698 | 92.5 | 96.1 | 1.5 | 28.7 | 157.4 | 12.7 | 56.0 | 100.0 | 2.5 | 17.5 | 0.0 |

## Metrikák – teszt_video_mozgo

| Modell | coverage (%) | sil_iou | pck10 (%) | pck20 (%) | acc2d (%h/f²) | acc3d (mm/f²) | acc_depth (mm/f²) | ground_med (cm) | ground_inl (%) | stature_ok (%) | stature_std (cm) | személy/frame | ID-váltás/100 frame |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body | 89.0 | 0.724 | 86.6 | 93.6 | 4.0 | 51.1 | 207.8 | 13.5 | 58.7 | 94.1 | 2.7 | 21.4 | 0.9 |
| WHAM | 90.3 | 0.596 | 80.9 | 93.7 | 3.9 | 25.9 | 213.9 | 19.1 | 55.6 | 94.1 | 1.3 | 20.6 | 0.0 |
| GVHMR | 91.4 | 0.684 | 86.7 | 93.8 | 2.6 | 16.0 | 135.2 | 15.8 | 54.9 | 82.4 | 1.0 | 20.6 | 0.0 |
| NLF | 84.3 | 0.709 | 85.4 | 93.4 | 5.2 | 86.1 | 554.2 | 14.3 | 58.7 | 94.1 | 7.0 | 21.4 | 3.2 |
| CoMotion | 43.5 | 0.546 | 80.3 | 93.3 | 3.9 | 45.5 | 294.1 | 22.7 | 54.6 | 41.2 | 1.2 | 10.3 | 6.9 |
| PromptHMR | 53.1 | 0.548 | 67.2 | 91.5 | 2.2 | 11.7 | 103.3 | 17.1 | 56.1 | 100.0 | 0.9 | 12.9 | 1.8 |
| *WHAM (saját tracker)* | 38.7 | 0.581 | 84.9 | 94.4 | 3.5 | 24.4 | 233.2 | 8.9 | 63.3 | 100.0 | 1.5 | 8.5 | 2.3 |
| *SAM 3D Body (saját detektor)* | 77.0 | 0.723 | 86.6 | 93.6 | 4.1 | 51.6 | 212.3 | 12.7 | 58.7 | 88.2 | 2.6 | 17.7 | 0.0 |

## Metrikák jelentése

| Metrika | Irány | Csoport | Leírás |
|---|---|---|---|
| coverage | ↑ | Lefedettség | a referencia-emberek hány %-át rekonstruálja |
| sil_iou | ↑ | 2D illeszkedés | mesh-sziluett és SAM2-maszk IoU |
| pck10 | ↑ | 2D illeszkedés | PCK@0.1 a Keypoint R-CNN-hez képest |
| pck20 | ↑ | 2D illeszkedés | PCK@0.2 a Keypoint R-CNN-hez képest |
| acc2d | ↓ | Időbeli stabilitás | 2D kulcspont-gyorsulás, box-magasság %-ában |
| acc3d | ↓ | Időbeli stabilitás | gyökér-relatív 3D ízületgyorsulás |
| acc_depth | ↓ | Időbeli stabilitás | a gyökér mélységének gyorsulása |
| ground_med | ↓ | 3D konzisztencia | a bokák medián távolsága a közös talajsíktól |
| ground_inl | ↑ | 3D konzisztencia | a bokák hány %-a van a síktól 15 cm-en belül |
| stature_ok | ↑ | 3D konzisztencia | a testmagasságok hány %-a esik 1,55–2,10 m közé (nem pontozott, lásd NOT_SCORED) |
| stature_std | ↓ | 3D konzisztencia | egy ember becsült magasságának szórása időben |

## Modellek közötti egyezés (PA-MPJPE, mm; a közösen illesztett embereken)

| | SAM 3D Body | WHAM | WHAM (saját tracker) | SAM 3D Body (saját detektor) | GVHMR | NLF | PromptHMR | CoMotion |
|---|---|---|---|---|---|---|---|---|
| SAM 3D Body | – | 51 | 47 | 7 | 54 | 56 | 128 | 65 |
| WHAM | 51 | – | 17 | 49 | 48 | 63 | 124 | 60 |
| WHAM (saját tracker) | 47 | 17 | – | 47 | 44 | 56 | 101 | 56 |
| SAM 3D Body (saját detektor) | 7 | 49 | 47 | – | 52 | 55 | 123 | 64 |
| GVHMR | 54 | 48 | 44 | 52 | – | 64 | 114 | 66 |
| NLF | 56 | 63 | 56 | 55 | 64 | – | 114 | 63 |
| PromptHMR | 128 | 124 | 101 | 123 | 114 | 114 | – | 92 |
| CoMotion | 65 | 60 | 56 | 64 | 66 | 63 | 92 | – |

## Sebesség (s/frame, inferencia renderelés nélkül)

Inferencia renderelés nélkül, a két videó átlaga. A SAM2-trackeket használó modelleknél a SAM2 tracking ideje (0,87 s/frame) hozzá van adva, mert a CoMotion és a PromptHMR a saját trackingjét is tartalmazza. CoMotion és WHAM: szabad GPU-n mérve. GVHMR és NLF: egy párhuzamos, más felhasználó által indított GPU-tanítás mellett mérve, ezért túlbecsült. SAM 3D Body és PromptHMR: nincs külön inferenciaidő-mérés, ezért kimaradnak a sebességpontszámból. Tiszta összevetéshez szabad GPU-n újra kell mérni.

| Modell | s/frame |
|---|---|
| CoMotion | 0.22 |
| WHAM | 2.57 |
| GVHMR | 3.40 |
| NLF | 3.02 |
