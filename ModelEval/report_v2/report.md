# Modell-összehasonlítás – 2. verzió

Hat 3D emberrekonstrukciós modell kézilabdás videókon (`teszt_video_5mp`: álló kamera, 162 frame; `teszt_video_mozgo`: mozgó kamera, 217 frame). Ugyanazok a metrikák és ugyanaz a pontozási séma, mint az 1. verzióban (`report/report.md`), a futásidő-mérés és az ablation study tanulságaival kiegészítve. A szöveges összefoglaló: `~/ModelEval/OSSZEFOGLALO_v2.md`.

**Változások az 1. verzióhoz képest:**
- **Sebesség:** tiszta mérés szabad GPU-n, 3 ismétlés, renderelés nélkül, mind a hat modellre (`bench/report/bench_baseline.md`). A SAM2-trackeket használó modelleknél a tracker ideje is benne van. Az 1. verzióban két modell sebessége hiányzott, kettőé zavart volt.
- **Talajsík:** a RANSAC frame-enként rögzített seeddel fut. Az 1. verzióban egyetlen közös véletlengenerátort használt, így az eredmény a kiértékelés sorrendjétől is függött (±0,3–0,7 cm).
- **Bizonytalanság:** minden metrika mellett 95%-os intervallum, a rangsor mellett az, hogy egy modell a videók újramintavételezésekor milyen gyakran lenne első (10 frame-es blokkos bootstrap).
- **Két kimenet:** a modellek nyers kimenete, és minden modell ugyanazzal az utólagos simítással (Savitzky–Golay, 9 frame, kb. 133 ms késleltetés; lásd `report/ablation_B.md`).
- **Natív változatok:** a modellek saját detektorral vagy trackerrel, rangsoron kívül (`report/ablation_C.md`).

Súlyok (`config.json`): Lefedettség 0.15, 2D illeszkedés 0.25, Időbeli stabilitás 0.2, 3D konzisztencia 0.3, Sebesség 0.1. A metrikák a hat modell közös embercsoportján számolódnak (teszt_video_5mp: 1451 (frame, ember) pár, teszt_video_mozgo: 1473 (frame, ember) pár); a lefedettség az összes referencia-emberen. Egy metrika pontszáma videónként min–max normált a hat modell között (1 = legjobb, 0 = leggyengébb), a sebesség logaritmikus skálán.

## 1. Rangsor

### A modellek nyers kimenete, sebességgel (fő rangsor)

| # | Modell | Pontszám | Lefedettség | 2D illeszkedés | Időbeli stabilitás | 3D konzisztencia | Sebesség | 1. hely (bootstrap) | helyezés 95% |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **GVHMR** | **0.80** | 1.00 | 0.93 | 0.95 | 0.66 | 0.27 | 98% | 1–1 |
| 2 | **SAM 3D Body** | **0.75** | 0.97 | 0.97 | 0.54 | 0.85 | 0.00 | 2% | 2–2 |
| 3 | **WHAM** | **0.61** | 0.99 | 0.65 | 0.73 | 0.44 | 0.21 | 0% | 3–3 |
| 4 | **NLF** | **0.56** | 0.91 | 0.93 | 0.00 | 0.51 | 0.37 | 0% | 4–4 |
| 5 | **PromptHMR** | **0.44** | 0.53 | 0.00 | 0.99 | 0.47 | 0.21 | 0% | 5–6 |
| 6 | **CoMotion** | **0.44** | 0.00 | 0.43 | 0.51 | 0.43 | 1.00 | 0% | 5–6 |

### Nyers kimenet, sebesség nélkül

| # | Modell | Pontszám | Lefedettség | 2D illeszkedés | Időbeli stabilitás | 3D konzisztencia | 1. hely (bootstrap) | helyezés 95% |
|---|---|---|---|---|---|---|---|---|
| 1 | **GVHMR** | **0.86** | 1.00 | 0.93 | 0.95 | 0.66 | 84% | 1–2 |
| 2 | **SAM 3D Body** | **0.84** | 0.97 | 0.97 | 0.54 | 0.85 | 16% | 1–2 |
| 3 | **WHAM** | **0.65** | 0.99 | 0.65 | 0.73 | 0.44 | 0% | 3–3 |
| 4 | **NLF** | **0.58** | 0.91 | 0.93 | 0.00 | 0.51 | 0% | 4–4 |
| 5 | **PromptHMR** | **0.47** | 0.53 | 0.00 | 0.99 | 0.47 | 0% | 5–5 |
| 6 | **CoMotion** | **0.37** | 0.00 | 0.43 | 0.51 | 0.43 | 0% | 6–6 |

### Mindenki SG9 simítással, sebességgel

| # | Modell | Pontszám | Lefedettség | 2D illeszkedés | Időbeli stabilitás | 3D konzisztencia | Sebesség | 1. hely (bootstrap) | helyezés 95% |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **SAM 3D Body** | **0.78** | 0.97 | 0.98 | 0.63 | 0.87 | 0.00 | 47% | 1–2 |
| 2 | **GVHMR** | **0.77** | 1.00 | 0.93 | 0.86 | 0.61 | 0.27 | 53% | 1–2 |
| 3 | **WHAM** | **0.60** | 0.99 | 0.65 | 0.62 | 0.46 | 0.21 | 0% | 3–4 |
| 4 | **NLF** | **0.57** | 0.91 | 0.93 | 0.05 | 0.51 | 0.37 | 0% | 3–4 |
| 5 | **PromptHMR** | **0.43** | 0.53 | 0.00 | 1.00 | 0.43 | 0.21 | 0% | 5–6 |
| 6 | **CoMotion** | **0.42** | 0.00 | 0.43 | 0.36 | 0.46 | 1.00 | 0% | 5–6 |

### Mindenki SG9 simítással, sebesség nélkül

| # | Modell | Pontszám | Lefedettség | 2D illeszkedés | Időbeli stabilitás | 3D konzisztencia | 1. hely (bootstrap) | helyezés 95% |
|---|---|---|---|---|---|---|---|---|
| 1 | **SAM 3D Body** | **0.86** | 0.97 | 0.98 | 0.63 | 0.87 | 82% | 1–2 |
| 2 | **GVHMR** | **0.82** | 1.00 | 0.93 | 0.86 | 0.61 | 18% | 1–2 |
| 3 | **WHAM** | **0.64** | 0.99 | 0.65 | 0.62 | 0.46 | 0% | 3–4 |
| 4 | **NLF** | **0.59** | 0.91 | 0.93 | 0.05 | 0.51 | 0% | 3–4 |
| 5 | **PromptHMR** | **0.45** | 0.53 | 0.00 | 1.00 | 0.43 | 0% | 5–5 |
| 6 | **CoMotion** | **0.35** | 0.00 | 0.43 | 0.36 | 0.46 | 0% | 6–6 |

## 2. Sebesség és erőforrás

Szabad GPU (GRID A100-20C), renderelés nélkül, a két videó átlaga. Offline s/frame = a teljes futás a betöltés nélkül, a bemelegítéssel együtt (a pontozás ezt használja). Állandósult = a frame-enkénti idők mediánja (élő használat; csak a képenkénti / online modelleknél). RT = hányszor lassabb a valós időnél (30 fps).

| Modell | offline s/frame (+SAM2) | ebből a modell | állandósult s/frame | RT offline | RT állandósult | GPU-csúcs (GB) |
|---|---|---|---|---|---|---|
| SAM 3D Body | 3.75 | 2.95 | 2.90 | 113× | 87× | 10.8 |
| WHAM | 2.32 | 1.51 | – | 70× | – | 9.6 |
| GVHMR | 2.05 | 1.24 | – | 61× | – | 6.9 |
| NLF | 1.63 | 0.83 | 0.17 | 49× | 5× | 4.4 |
| CoMotion | 0.39 | 0.39 | 0.23 | 12× | 7× | 3.2 |
| PromptHMR | 2.34 | 2.34 | – | 70× | – | 14.1 |
| SAM 3D Body (saját detektor) | 3.21 | 3.21 | 3.13 | 96× | 94× | 11.6 |
| WHAM (saját tracker) | 0.89 | 0.89 | – | 27× | – | 9.0 |
| GVHMR (saját tracker) | 0.88 | 0.88 | – | 26× | – | 7.1 |
| NLF (saját detektor) | 0.86 | 0.86 | 0.17 | 26× | 5× | 3.1 |

A SAM2-tracker önmagában kb. 0,8 s/frame (kb. 25× a valós időnél). A natív változatok nem használják.

## 3. Metrikák (két videó átlaga, 95%-os intervallum)

### Nyers kimenet

| Modell | coverage (%) | sil_iou | pck10 (%) | pck20 (%) | acc2d (%h/f²) | acc3d (mm/f²) | acc_depth (mm/f²) | ground_med (cm) | ground_inl (%) | stature_std (cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body | 94.2 <sub>[91.6–96.3]</sub> | 0.710 <sub>[0.705–0.714]</sub> | 89.5 <sub>[88.5–90.5]</sub> | 94.8 <sub>[94.1–95.4]</sub> | 2.8 <sub>[2.5–3.0]</sub> | 39.9 <sub>[37.6–42.4]</sub> | 187.0 <sub>[175.7–198.6]</sub> | 11.9 <sub>[10.5–13.6]</sub> | 58.0 <sub>[56.2–59.8]</sub> | 2.6 <sub>[2.2–3.0]</sub> |
| WHAM | 95.1 <sub>[92.8–97.1]</sub> | 0.600 <sub>[0.594–0.606]</sub> | 83.2 <sub>[81.5–84.8]</sub> | 94.7 <sub>[94.1–95.2]</sub> | 2.6 <sub>[2.3–2.9]</sub> | 18.8 <sub>[17.3–20.3]</sub> | 167.5 <sub>[153.5–182.2]</sub> | 20.9 <sub>[16.7–25.7]</sub> | 54.1 <sub>[52.4–55.9]</sub> | 1.5 <sub>[1.1–1.9]</sub> |
| GVHMR | 95.7 <sub>[93.3–97.6]</sub> | 0.675 <sub>[0.670–0.680]</sub> | 89.4 <sub>[88.4–90.4]</sub> | 95.0 <sub>[94.4–95.7]</sub> | 1.7 <sub>[1.5–1.9]</sub> | 12.1 <sub>[10.9–13.6]</sub> | 105.1 <sub>[94.9–115.6]</sub> | 15.2 <sub>[13.2–17.5]</sub> | 55.1 <sub>[53.7–56.6]</sub> | 1.2 <sub>[0.9–1.7]</sub> |
| NLF | 91.3 <sub>[88.7–93.5]</sub> | 0.696 <sub>[0.690–0.701]</sub> | 88.6 <sub>[87.7–89.6]</sub> | 94.8 <sub>[94.2–95.5]</sub> | 3.7 <sub>[3.3–4.0]</sub> | 66.4 <sub>[61.9–71.0]</sub> | 469.8 <sub>[424.1–515.2]</sub> | 15.4 <sub>[13.0–17.8]</sub> | 56.7 <sub>[54.8–58.5]</sub> | 5.5 <sub>[4.5–6.9]</sub> |
| CoMotion | 46.5 <sub>[43.8–49.4]</sub> | 0.546 <sub>[0.534–0.558]</sub> | 80.7 <sub>[78.6–83.0]</sub> | 93.9 <sub>[93.1–94.7]</sub> | 2.8 <sub>[2.6–3.1]</sub> | 35.2 <sub>[32.8–37.8]</sub> | 239.4 <sub>[219.9–259.2]</sub> | 21.4 <sub>[17.6–25.4]</sub> | 54.4 <sub>[52.2–56.7]</sub> | 1.2 <sub>[1.0–1.6]</sub> |
| PromptHMR | 72.9 <sub>[69.0–76.6]</sub> | 0.537 <sub>[0.530–0.544]</sub> | 69.4 <sub>[68.2–70.7]</sub> | 92.1 <sub>[91.4–92.8]</sub> | 1.6 <sub>[1.4–1.7]</sub> | 9.9 <sub>[9.3–10.5]</sub> | 82.4 <sub>[74.7–90.0]</sub> | 21.8 <sub>[17.2–26.5]</sub> | 53.4 <sub>[51.7–55.2]</sub> | 0.8 <sub>[0.6–0.9]</sub> |

### SG9 simítással

A simítás csak a kulcspontokat érinti, a mesh-t nem: a `sil_iou` és a lefedettség nem változik.

| Modell | coverage (%) | sil_iou | pck10 (%) | pck20 (%) | acc2d (%h/f²) | acc3d (mm/f²) | acc_depth (mm/f²) | ground_med (cm) | ground_inl (%) | stature_std (cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body | 94.2 <sub>[91.6–96.3]</sub> | 0.710 <sub>[0.705–0.714]</sub> | 89.2 <sub>[88.2–90.3]</sub> | 94.9 <sub>[94.2–95.5]</sub> | 0.7 <sub>[0.7–0.8]</sub> | 10.6 <sub>[10.0–11.2]</sub> | 42.2 <sub>[39.7–44.8]</sub> | 11.7 <sub>[10.1–13.6]</sub> | 58.1 <sub>[56.3–60.0]</sub> | 2.7 <sub>[2.3–3.2]</sub> |
| WHAM | 95.1 <sub>[92.8–97.1]</sub> | 0.600 <sub>[0.594–0.606]</sub> | 82.9 <sub>[81.2–84.5]</sub> | 94.7 <sub>[94.1–95.2]</sub> | 0.8 <sub>[0.7–0.8]</sub> | 8.6 <sub>[8.0–9.2]</sub> | 56.7 <sub>[51.5–63.0]</sub> | 20.2 <sub>[16.2–24.5]</sub> | 54.2 <sub>[52.7–55.9]</sub> | 1.6 <sub>[1.2–2.1]</sub> |
| GVHMR | 95.7 <sub>[93.3–97.6]</sub> | 0.675 <sub>[0.670–0.680]</sub> | 89.0 <sub>[87.9–90.0]</sub> | 95.0 <sub>[94.4–95.6]</sub> | 0.6 <sub>[0.6–0.7]</sub> | 7.1 <sub>[6.6–7.7]</sub> | 31.2 <sub>[28.4–34.2]</sub> | 15.6 <sub>[13.2–18.3]</sub> | 54.9 <sub>[53.5–56.3]</sub> | 1.4 <sub>[1.0–1.9]</sub> |
| NLF | 91.3 <sub>[88.7–93.5]</sub> | 0.696 <sub>[0.690–0.701]</sub> | 88.3 <sub>[87.2–89.3]</sub> | 94.8 <sub>[94.2–95.5]</sub> | 1.0 <sub>[0.9–1.1]</sub> | 16.2 <sub>[14.9–17.4]</sub> | 111.3 <sub>[92.1–134.5]</sub> | 14.8 <sub>[12.5–17.4]</sub> | 56.8 <sub>[54.6–58.9]</sub> | 6.0 <sub>[4.8–7.4]</sub> |
| CoMotion | 46.5 <sub>[43.8–49.4]</sub> | 0.546 <sub>[0.534–0.558]</sub> | 80.5 <sub>[78.3–82.7]</sub> | 93.9 <sub>[93.1–94.7]</sub> | 0.9 <sub>[0.8–1.0]</sub> | 10.9 <sub>[9.9–12.0]</sub> | 69.1 <sub>[61.1–78.1]</sub> | 20.6 <sub>[16.6–24.7]</sub> | 54.5 <sub>[52.4–56.9]</sub> | 1.4 <sub>[1.2–1.7]</sub> |
| PromptHMR | 72.9 <sub>[69.0–76.6]</sub> | 0.537 <sub>[0.530–0.544]</sub> | 69.0 <sub>[67.8–70.2]</sub> | 91.9 <sub>[91.2–92.6]</sub> | 0.5 <sub>[0.5–0.6]</sub> | 3.9 <sub>[3.4–4.3]</sub> | 28.8 <sub>[24.0–34.6]</sub> | 22.3 <sub>[17.6–27.1]</sub> | 53.2 <sub>[51.4–54.9]</sub> | 0.8 <sub>[0.6–0.9]</sub> |

### Natív változatok (rangsoron kívül)

Lefedettség: az összes referencia-emberen. A többi metrika a közös embercsoport azon részén, amelyet a változat megtalált, ezért nem pontosan ugyanaz a halmaz, mint fent. A GVHMR és az NLF natív sziluettjei CPU-n, OpenCV-vel készültek (a GPU foglalt volt), az ő `sil_iou` értékük ezért nem vethető össze a többiekével. A párosított összevetés: `report/ablation_C.md`.

| Modell | coverage (%) | sil_iou | pck10 (%) | pck20 (%) | acc2d (%h/f²) | acc3d (mm/f²) | acc_depth (mm/f²) | ground_med (cm) | ground_inl (%) | stature_std (cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body (saját detektor) | 84.4 <sub>[81.7–87.1]</sub> | 0.711 <sub>[0.706–0.715]</sub> | 89.5 <sub>[88.5–90.6]</sub> | 94.8 <sub>[94.2–95.5]</sub> | 2.8 <sub>[2.5–3.1]</sub> | 40.2 <sub>[37.8–42.8]</sub> | 184.9 <sub>[172.4–197.9]</sub> | 12.4 <sub>[10.9–14.1]</sub> | 57.5 <sub>[55.7–59.2]</sub> | 2.5 <sub>[2.1–3.0]</sub> |
| WHAM (saját tracker) | 43.7 <sub>[40.9–46.6]</sub> | 0.592 <sub>[0.584–0.600]</sub> | 88.2 <sub>[86.6–89.7]</sub> | 95.5 <sub>[94.8–96.2]</sub> | 2.4 <sub>[2.1–2.7]</sub> | 18.8 <sub>[17.0–20.9]</sub> | 176.8 <sub>[158.5–196.6]</sub> | 13.3 <sub>[10.3–16.7]</sub> | 60.0 <sub>[57.5–62.4]</sub> | 1.2 <sub>[0.9–1.5]</sub> |
| GVHMR (saját tracker) | 62.5 <sub>[60.4–64.6]</sub> | 0.645 <sub>[0.640–0.650]</sub> | 89.0 <sub>[88.0–90.0]</sub> | 95.0 <sub>[94.3–95.6]</sub> | 1.8 <sub>[1.6–1.9]</sub> | 12.2 <sub>[11.0–13.7]</sub> | 100.1 <sub>[92.8–108.0]</sub> | 14.4 <sub>[12.4–16.7]</sub> | 55.9 <sub>[54.2–57.5]</sub> | 1.2 <sub>[0.9–1.5]</sub> |
| NLF (saját detektor) | 70.8 <sub>[68.5–73.2]</sub> | 0.670 <sub>[0.665–0.674]</sub> | 88.8 <sub>[87.8–89.8]</sub> | 94.9 <sub>[94.2–95.6]</sub> | 3.7 <sub>[3.3–4.0]</sub> | 69.8 <sub>[65.4–74.6]</sub> | 440.8 <sub>[405.8–476.4]</sub> | 13.9 <sub>[11.4–16.8]</sub> | 58.7 <sub>[57.1–60.4]</sub> | 4.3 <sub>[3.8–4.8]</sub> |

## 4. Metrikák jelentése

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
| stature_std | ↓ | 3D konzisztencia | egy ember becsült magasságának szórása időben |

## 5. Ismert korlátok

- **Nincs ground truth:** a referencia (SAM2-maszk, Keypoint R-CNN) is téved; a mérés relatív.
- **PromptHMR:** még mindig a saját, 660 px-es fókuszával fut (a többiek a közös MoGe-2 fókusszal); ez a mélységet, a talajsíkot és a magasságot érinti. Igazságos összevetéshez újra kell futtatni (A tengely).
- **Két rövid videó:** a különbségek egy része zajszintű; a bootstrap-intervallumok ezt mutatják.
- A pontszám relatív (min–max), egy kis nyers különbség is nagy pontkülönbséget adhat; a nyers metrikák a 3. pontban vannak.
