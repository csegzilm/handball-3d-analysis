# Modell-kiértékelés – 2. verzió (2026-10-22)

Ez az 1. verzió (`OSSZEFOGLALO_pontozas_es_modellek.md`, 2026-10-15) frissítése a futásidő-mérés és az ablation study eredményeivel.

Kapcsolódó anyagok:
- a számszerű riport, minden táblázattal és intervallummal: `~/ModelEval/report_v2/report.md` (+ `metrics.csv`, `metrics.json`); script: `evaluate_v2.py`
- a futásidő-mérés: `~/ModelEval/bench/report/bench_baseline.md`
- az ablationök: `~/ModelEval/report/ablation_{B,C,F}.md`
- a munkamenet összefoglalója: `~/ModelEval/OSSZEFOGLALO_ablation_session.md`

---

## 1. Mi változott az 1. verzióhoz képest

| | 1. verzió | 2. verzió |
|---|---|---|
| **Sebesség** | vegyes mérés: két modell párhuzamos tanítás mellett futott (túlbecsült), kettőnek nem volt adata (kimaradt a sebességpontból) | tiszta mérés mind a hat modellre: szabad GPU, 3 ismétlés, renderelés nélkül, a SAM2-tracker idejével együtt |
| **Talajsík-metrika** | a RANSAC közös véletlengenerátora miatt a kiértékelés sorrendjétől is függött (±0,3–0,7 cm) | frame-enként rögzített seed, sorrendfüggetlen |
| **Bizonytalanság** | nem volt | minden metrikához 95%-os intervallum; a rangsorhoz az, hogy egy modell milyen gyakran lenne első |
| **Utófeldolgozás** | csak a nyers kimenet | a nyers kimenet és **mindenki ugyanazzal a simítással** (Savitzky–Golay, 9 frame) |
| **Natív változatok** | kettő (WHAM saját tracker, SAM 3D Body saját detektor) | négy, sebességadattal (+ GVHMR saját tracker, NLF saját detektor) |

A metrikák, a súlyok (`config.json`: lefedettség 0,15; 2D 0,25; stabilitás 0,20; 3D 0,30; sebesség 0,10) és a pontozási séma (videónkénti min–max a hat modell között) **változatlanok**, így a két verzió összevethető.

---

## 2. Az új rangsor

### Fő rangsor: a modellek nyers kimenete, sebességgel

| # | Modell | Pontszám | 1. verzió | 1. hely (bootstrap) |
|---|---|---|---|---|
| 1 | **GVHMR** | **0,80** | 0,78 (2.) | 98% |
| 2 | **SAM 3D Body** | **0,75** | 0,84 (1.) | 2% |
| 3 | WHAM | 0,61 | 0,61 | – |
| 4 | NLF | 0,56 | 0,54 | – |
| 5 | PromptHMR | 0,44 | 0,47 | – |
| 6 | CoMotion | 0,44 | 0,44 | – |

**Az első két hely helyet cserélt, és ennek oka a sebesség.** Az 1. verzióban a SAM 3D Bodynak nem volt sebességmérése, ezért kimaradt a sebességpontból, és nem kapott büntetést. A GVHMR viszont terhelt GPU-n mért, túlbecsült idővel 0 pontot kapott. A tiszta méréssel a SAM 3D Body a leglassabb (3,75 s/frame a SAM2-vel együtt), így 0 sebességpontot kap. A GVHMR (2,05 s/frame) 0,27-et. Ez pontosan az az igazságtalanság, amelyet az 1. verzió összefoglalója is jelzett („az első hely a sebesség kezelésén múlt”). Most már tiszta adat dönt.

### A rangsor a beállítások szerint

| Változat | Sorrend | 1. hely (bootstrap) |
|---|---|---|
| nyers, sebességgel | **GVHMR** > SAM 3D Body > WHAM > NLF > PromptHMR ≈ CoMotion | GVHMR 98% |
| nyers, sebesség nélkül | **GVHMR** > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | GVHMR 84%, SAM 3D Body 16% |
| SG9 simítással, sebességgel | **SAM 3D Body** ≈ GVHMR > WHAM > NLF > PromptHMR ≈ CoMotion | SAM 3D Body 47%, GVHMR 53% (holtverseny) |
| SG9 simítással, sebesség nélkül | **SAM 3D Body** > GVHMR > WHAM > NLF > PromptHMR > CoMotion | SAM 3D Body 82% |

**Tanulságok:**
- **A 3–6. hely minden változatban ugyanaz:** WHAM, NLF, PromptHMR, CoMotion. Ezen a súlyok, a simítás és a mintavétel sem változtat.
- **Az első hely a GVHMR és a SAM 3D Body között dől el, attól függően, mi a fontos:**
  - Nyers kimenetnél a GVHMR nyer: jóval simább, gyorsabb, és 2D-ben majdnem ugyanolyan pontos.
  - Ha minden modell kap egy egyszerű utólagos simítást, a SAM 3D Body remegése nagyrészt eltűnik, és a jobb 2D illeszkedése és 3D konzisztenciája miatt előre kerül.
  - Ha a sebesség is számít, a simított változatban is holtverseny van.
- A simítás olcsó (ezredmásodpercek), és kb. 133 ms késleltetéssel jár. **Ezért a simított rangsor a reálisabb kép arról, mit érdemes használni.** A nyers rangsor azt mutatja, mit ad a modell önmagában.

---

## 3. Sebesség (tiszta mérés)

| Modell | s/frame offline (+SAM2) | állandósult (élő) s/frame | hányszor lassabb a valós időnél (élő) | GPU-csúcs |
|---|---|---|---|---|
| CoMotion | 0,39 | 0,23 | 7× | 3,2 GB |
| NLF | 1,63 (ebből a modell 0,83) | **0,17** | **5×** | 4,4 GB |
| GVHMR | 2,05 (1,24) | – (videós modell) | – | 6,9 GB |
| WHAM | 2,32 (1,51) | – (videós modell) | – | 9,6 GB |
| PromptHMR | 2,34 | – (videós modell) | – | 14,1 GB |
| SAM 3D Body | 3,75 (2,95) | 2,90 | 87× | 10,8 GB |

- A SAM2-tracker önmagában kb. 0,8 s/frame. Élő használatnál ez a szűk keresztmetszet.
- A korábbi NLF-sebesség (kb. 2,1 s/frame) félrevezető volt: nagy részét az első frame-ek TorchScript-bemelegítése tette ki (kb. 110 s).
- A videós modelleknél az idő kb. 85–90%-a a ViTPose és a jellemzőkinyerés, maga a modell csak 5–7%.

---

## 4. A hat modell – frissített kép

A számok a két videó átlagai, a hat modell közös embercsoportján.

### GVHMR (ZJU, SIGGRAPH Asia 2024) – **1. a nyers rangsorban**
- **Erőssége:** a legjobb összkép nyers kimenetként. Lefedettség 96%, PCK@0.1 89,4% (egy szinten a SAM 3D Bodyval), a SAM2-es modellek közül a legsimább (acc3d 12,1), 2,05 s/frame.
- **Gyengesége:** a talajsík-illeszkedése (15,2 cm) gyengébb a SAM 3D Bodyénál (11,9 cm). Kissé alacsonyabbnak becsüli az embereket.
- **Natív tracker nélkül** (YOLO): a lefedettség 63%-ra esik, a minőség ugyanazokon az embereken változatlan.

### SAM 3D Body (Meta, 2025) – **1. a simított rangsorban**
- **Erőssége:** a legjobb 2D illeszkedés (sziluett-IoU 0,71, PCK@0.1 89,5%) és a legjobb 3D konzisztencia (talajsík 11,9 cm, 58% inlier).
- **Gyengesége:** nyersen remeg (acc3d 39,9, mélység 187). **SG9 simítással ez 10,6-ra és 42-re csökken**, ami jobb a nyers GVHMR-nél. A leglassabb: kb. 145 ms játékosonként.
- **Saját detektorral** (ViTDet): a lefedettség 94%-ról 84%-ra esik, a minőség változatlan.

### WHAM (CVPR 2024) – 3.
- Stabil, de 2D-ben (PCK@0.1 83,2%, sziluett 0,60) és a talajsíkban (20,9 cm) gyengébb a GVHMR-nél.
- **A saját trackerével a játékosok több mint felét elveszti** (lefedettség 44%). SAM2 nélkül nem használható ilyen jelenetekhez.

### NLF (NeurIPS 2024) – 4.
- **Erőssége:** jó 2D illeszkedés (PCK@0.1 88,6%), és élőben **a leggyorsabb pontos modell** (0,17 s/frame bemelegítés után).
- **Gyengesége:** a legjobban remeg (acc3d 66, mélység 470), és **simítva is** gyengébb a GVHMR-nél (acc3d 16 a 12 ellen). A testmagasság-becslése a legkevésbé stabil (5,5 cm szórás).

### PromptHMR (CVPR 2025) – 5.
- **Erőssége:** a legsimább (acc3d 9,9) az utóoptimalizálás miatt.
- **Gyengesége:** a leggyengébb 2D illeszkedés (PCK@0.1 69%), a lefedettsége 73%.
- ⚠ **Még mindig a saját, 660 px-es fókuszával fut**, a többiek a közös MoGe-2 fókusszal. Ez a 3D metrikáit torzítja. A kiértékelt kamerakoordinátás kimenete az utóoptimalizálás előtti eredmény. Igazságos összevetéshez újra kell futtatni (A és E ablation).

### CoMotion (Apple, ICLR 2025) – 6.
- **Erőssége:** messze a leggyorsabb végponttól végpontig (0,39 s/frame; élőben 0,23), saját trackinggel.
- **Gyengesége:** a játékosok kb. felét nem találja meg (lefedettség 47%), és a 2D illeszkedése gyenge.

---

## 5. Mit mire – frissítve

| Ha ez a fontos… | …akkor ez a jó választás |
|---|---|
| a legjobb minőség offline | **SAM 3D Body + SAM2 + SG9 simítás** (vagy GVHMR + SAM2, ha a sebesség is számít: holtverseny) |
| jó minőség utófeldolgozás nélkül | **GVHMR + SAM2** |
| közel valós idejű elemzés | **NLF** gyors trackerrel a SAM2 helyett (a modell maga 5× a valós időnél) |
| a lehető leggyorsabb, kompromisszummal | **CoMotion** (a játékosok felét elveszti) |
| minden egy dobozban (tracking, világkoordináta) | **PromptHMR**, a gyengébb 2D pontosság árán |

---

## 6. A módszer korlátai (változatlanok és újak)

1. **Nincs ground truth.** A referencia (SAM2-maszk, Keypoint R-CNN) is téved, a mérés relatív.
2. **Két rövid videó.** A bootstrap-intervallumok azt mutatják, hogy az 1–2. hely közti különbség (GVHMR vagy SAM 3D Body) a beállításoktól függően zajszintű lehet. A 3–6. hely egyértelmű.
3. **A pontszám relatív (min–max):** egy kis nyers különbség nagy pontkülönbséget adhat. A nyers metrikák intervallummal: `report_v2/report.md` 3. pont.
4. **PromptHMR:** más fókusszal fut, lásd fent.
5. **Simítás:** csak a kulcspontokat simítjuk, a mesh-t nem, ezért a sziluett-IoU a simított változatban nem változik.
6. **A GVHMR és az NLF natív változatának** sziluettjei CPU-n, más módszerrel készültek, mert a GPU foglalt volt. Az ő sziluett-IoU-juk nem vethető össze közvetlenül a többiekével.

---

## 7. Ami még hiányzik a teljes képhez

- **E** – a modellek saját komponensei be/ki (pl. a PromptHMR utóoptimalizálása, a SAM 3D Body kézdekódere). Szabad GPU kell hozzá.
- **A** – a közös fókusz a PromptHMR-nek is (igazságos 3D összevetés).
- **G/H** – a hosszú videó (53 s) és a valós idejű vizsgálat.
- **Kézi ground truth** (`KIERTEKELES.md` 5. fejezet), amely abszolút, méterben mért pályapozíció-hibát adna.

Újrafuttatás (CPU, kb. 15 perc):
```bash
cd ~/ModelEval && ~/miniconda3/envs/sam_3d_body/bin/python evaluate_v2.py
```
