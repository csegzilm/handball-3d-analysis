# Összefoglaló: futásidő-mérés és ablation study (C, F, B)

Munkamenet: 2026-10-21 – 2026-10-22

Kapcsolódó anyagok:
- a modellek és a pontozás korábbi összefoglalója: `~/ModelEval/OSSZEFOGLALO_pontozas_es_modellek.md`
- a kiértékelés módszertana: `~/ModelEval/KIERTEKELES.md`
- a futásidő-mérő leírása: `~/ModelEval/bench/README.md`
- az ablation-kód leírása: `~/ModelEval/ablation/README.md`
- **a modell-kiértékelés 2. verziója** (ezek eredményeivel frissítve): `~/ModelEval/OSSZEFOGLALO_v2.md`, `~/ModelEval/report_v2/report.md`

---

## 1. Mi volt a cél

A hat 3D emberrekonstrukciós modellt (SAM 3D Body, GVHMR, WHAM, NLF, PromptHMR, CoMotion) már összehasonlítottuk a kézilabdás tesztvideókon. Ebben a munkamenetben az összehasonlítást **ablation studyvá** bővítettük. A kérdések:

- **Mi okozza a különbségeket?** Melyik komponens mennyit ér: a tracking, a simítás, a modell saját részei?
- **Mennyire megbízható a rangsor?** Nem a súlyokon vagy a mérési részleteken múlik-e?
- **Mennyibe kerül futásidőben?** Közel valós időben is használható-e valamelyik modell?
- Tervben: **hosszú videó** (skálázás, drift) és **valós idejű alkalmasság**.

Az ablation alapelvei: minden változatot **a saját baseline-jához** mérünk (nyers Δ, nem min–max pont). Mindig **ugyanazokon az embereken** mérünk. A Δ mellé **95%-os konfidenciaintervallum** kerül (párosított, 10 frame-es blokkos bootstrap).

### Mi számít ablationnek ebből

| Rész | Típus |
|---|---|
| Futásidő-mérés (baseline) | benchmark és profilozás, a kiindulópont |
| **C** – SAM2 kontra saját detektor/tracker | **ablation** (komponenscsere) |
| **B** – utólagos simítás | **ablation** (be/ki); a szűrőerősség-pásztázás érzékenységi vizsgálat |
| **F** – a kiértékelés robusztussága | érzékenységi vizsgálat (a mérőeszközt teszteli, nem a modelleket) |

Szakdolgozatban javasolt tagolás: (1) kísérleti környezet és baseline, (2) ablation study: C, B, később A, D, E, H, (3) érzékenységi és robusztussági elemzés: F és a szűrőerősség.

---

## 2. Futásidő-mérés (baseline)

### Mit csináltunk
- Elkészült egy **egységes időmérő rendszer** (`~/ModelEval/bench/`):
  - `bench_run.py`: kívülről mér. Falióra-idő, GPU-memória és -kihasználtság, RAM (PSS), valamint a zavarás észlelése: más GPU-s folyamat az indításkor vagy futás közben.
  - `stagetimer.py`: a futtató scriptekben mér. Szakaszidők (betöltés, detektálás, tracking, kamera, modell stb.) és frame-enkénti késleltetés. Kikapcsolva semmit nem csinál, így a scriptek ugyanúgy működnek, mint előtte.
  - `run_bench.py`: sorban futtat mindent renderelés nélkül, és minden futás előtt szabad GPU-ra vár. A `--resume` kapcsolóval csak a hiányzó vagy zavart futásokat ismétli.
  - `summarize.py`: riportot és CSV-t készít.
- **11 változat** mérése: a hat modell, és ezek közül négy két módban is:
  - **SAM2-vel:** a mi beállításunk; a SAM2-tracker idejét külön mérjük és hozzáadjuk.
  - **natívan:** a modell saját detektorával vagy trackerével, ahogy a szerzők kiadták.
- **2 videó × 3 ismétlés = 66 futás**, szabad GPU-n, egyik sem volt zavart. Ez kiváltja a korábbi, zavart sebességméréseket.

### Fő eredmények (állandósult, élő sebesség, 17–21 fős jelenet)

| Modell | s/frame | Lassabb a valós időnél (30 fps) | Megjegyzés |
|---|---|---|---|
| NLF | 0,16–0,18 | kb. 5× | a leggyorsabb, de kb. 110 s TorchScript-bemelegítés kell előtte |
| CoMotion | 0,23 | kb. 7× | csak kb. 10 embert talál a 19–21-ből |
| SAM2-tracker | 0,75–0,86 | kb. 25× | ennyi kerül a SAM2-t használó modellek idejéhez |
| GVHMR | 1,2–1,3 | kb. 35–40× | az idő 85%-a ViTPose és jellemzőkinyerés, a modell csak 6% |
| WHAM | 1,4–1,6 | kb. 45× | hasonló: HMR2-jellemzők és ViTPose |
| PromptHMR | 1,9–2,7 | kb. 60–80× | |
| SAM 3D Body | 2,7–3,1 | kb. 90× | kb. 145 ms játékosonként |

**Tanulságok:**
- A korábbi NLF-sebesség (kb. 2,1 s/frame) félrevezető volt, mert nagy részét a bemelegítés tette ki.
- A videós modelleknél nem a modell a lassú, hanem a körítés (ViTPose, jellemzőkinyerés). Gyorsításnál ott kell kezdeni.
- Élő használatnál a SAM2-tracker a szűk keresztmetszet.

Riport: `~/ModelEval/bench/report/bench_baseline.md` (+ `.csv`), nyers adatok: `~/ModelEval/bench/results/`.

**Mire lesz jó:** tiszta, összevethető sebességadat minden modellre, natív és SAM2-es módban is. Ez a valós idejű vizsgálat (H) és minden további ablation alapja, és a pontozás sebesség-részét is igazságossá teszi.

---

## 3. Ablation C – SAM2-trackek vagy a modell saját detektora/trackere

Riport: `~/ModelEval/report/ablation_C.md`

| Modell | Lefedettség SAM2 → saját | s/frame SAM2-vel (+tracker) → saját |
|---|---|---|
| WHAM | 95% → **44%** | 2,32 → 0,89 |
| GVHMR | 96% → **63%** | 2,05 → 0,88 |
| NLF | 91% → **71%** | 1,63 → 0,86 |
| SAM 3D Body | 94% → **84%** | 3,75 → 3,21 |

- **A SAM2 nem pontosabb dobozokat ad, hanem több embert.** Ugyanazokon az embereken a minőség gyakorlatilag azonos. Kivétel a WHAM, amelynél a saját trackerrel jobban remeg a mélység.
- A saját detektorok viszont **sokkal kevesebb hamis embert** adnak (nézők, kispad).
- **Mire lesz jó:** eldönti, megéri-e a SAM2 kb. 25× valós idő alatti költsége. Offline igen, mert sokkal több játékos kerül be. Élő használathoz olcsóbb tracker kell.

---

## 4. Ablation B – utólagos időbeli simítás

Riport: `~/ModelEval/report/ablation_B.md`, ábra: `ablation_B_tradeoff.png`

- Minden modell ugyanazokat a szűrőket kapta a saját trackjein:
  - Savitzky–Golay: offline, 5–25 frame-es ablak;
  - One-Euro: kauzális, élőben is használható.
- **A 9 frame-es Savitzky–Golay (SG9)** minden modellnél a remegés 40–80%-át eltünteti, kb. 0,3–0,4 pontnyi PCK@0.1 árán.
- **A simított SAM 3D Body megveri a nyers GVHMR-t:** kisebb a remegése, jobb a talajsík-illeszkedése, és ugyanolyan pontos 2D-ben. Ha mindenki ugyanazt a simítást kapja, **a SAM 3D Body lesz az első** (0,86 a GVHMR 0,82-je ellen).
- Az NLF simítva is gyengébb a GVHMR-nél.
- **A kauzális One-Euro** a gyors kézilabdás mozgásnál késik, ezért egyik beállítása sem fért bele a 0,5 pontos PCK-veszteségbe. Élő használatra jobb a rövid előretekintésű SG9, amelynek kb. 133 ms a késleltetése.
- **Mire lesz jó:** eldönti a korábbi fő kérdést, vagyis hogy a képenkénti modell remegése utófeldolgozással megoldható-e. Megoldható, és olcsón.

---

## 5. F – mennyire megbízható a rangsor?

Riport: `~/ModelEval/report/ablation_F.md`

- Sebességpont nélkül **GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion**. A 3–6. hely szinte minden változatban stabil.
- Az első hely szoros. A frame-ek újramintavételezésekor a GVHMR 84%-ban, a SAM 3D Body 16%-ban első. Véletlen súlyokkal ez 65% és 35%.
- A rangsort az változtatja meg a legjobban, ha minden modellt a saját emberein értékelünk a közös embercsoport helyett. Ilyenkor a CoMotion feljön a 3. helyre, mert csak a könnyű embereket találja meg. **Ez megerősíti, hogy a közös embercsoport helyes döntés.**
- A tiszta sebességmérés nem változtat a sorrenden. A régi, zavart sebességmérés tette a SAM 3D Bodyt elsővé.
- **Hibát találtunk az `evaluate.py`-ban:** a talajsík-metrika RANSAC-ja egyetlen közös véletlengenerátort használ, ezért az eredmény a kiértékelés sorrendjétől is függ (±0,3–0,7 cm). A rangsort nem fordítja meg, de javítani érdemes.
- **Mire lesz jó:** megmutatja, hogy a következtetések nem a mérés részletein múlnak. Ez minden ablation-eredmény hitelességét alátámasztja.

---

## 6. Összkép: melyik modellt mire

| Cél | Javaslat |
|---|---|
| offline, a legjobb minőség | **SAM 3D Body + SAM2 + SG9 simítás** |
| gyorsabb, majdnem ugyanolyan jó | **GVHMR + SAM2** |
| élő elemzés | **NLF** (0,17 s/frame), gyorsabb trackerrel a SAM2 helyett |

---

## 7. Új vagy módosított fájlok

**Új:**
- `~/ModelEval/bench/`: `stagetimer.py`, `bench_run.py`, `run_bench.py`, `summarize.py`, `bench_prompthmr.py`, `README.md`, valamint az `inputs/`, `results/`, `runs/` és `report/` mappák.
- `~/ModelEval/ablation/`: `lib.py`, `ablation_C.py`, `ablation_F.py`, `ablation_B.py`, `run_all.sh`, `README.md`.
- `~/ModelEval/common_cv/`: a GVHMR és az NLF mindkét változatának OpenCV-vel, CPU-n kirajzolt sziluettjei a C-hez. A GPU foglalt volt, ezért nem a pytorch3d-vel készültek.
- `~/ModelEval/report/ablation_{C,F,B}.md` (+ `.json`, `ablation_B_tradeoff.png`).

**Módosított** (minden eredeti mentve ide: `~/ModelEval/bench/orig_scripts/`):
- A hat futtató script (`run_video.py`, `sam2_track.py`): időmérő szakaszok, `--no_render` / `--no_vis`.
- `GVHMR/GVHMR/run_video.py`: `--tracker yolo` (saját tracker, minden track).
- `NLF/nlf/run_video.py`: `--own_detector`.
- `~/ModelEval/models.py`: két új, nem rangsorolt változat: `GVHMR (saját tracker)`, `NLF (saját detektor)`.
- `~/ModelEval/make_common.py`: `--batch`, `--device`, `--raster opencv`. Az alapértelmezés változatlan.

**Újrafuttatás:**
```bash
cd ~/ModelEval/bench && ./run_bench.py --models all --reps 3 --tag baseline --resume && ./summarize.py --tag baseline
~/ModelEval/ablation/run_all.sh        # C, F, B
```

---

## 8. Ami közben kiderült (buktatók)

- A vGPU nem ad folyamatonkénti GPU-memóriát, ezért a teljes eszköz memóriáját mérjük az üresjárathoz képest.
- A folyamatfa RSS-ének összeadása kétszer számolja a megosztott könyvtárakat (a WHAM-nél 20 GB jött ki). Ezért PSS-t mérünk.
- A PromptHMR az `ffprobe`-ot a saját env-jéből hívja, és ha a kimeneti mappában talál korábbi `results.pkl`-t, csendben azt használja.
- A szerver közös: egy másik felhasználó tanítása az indításkor és reggel is foglalta a GPU-t. A mérő ezt már észleli.
- Saját hibáim:
  - Egy `pgrep`/`pkill` a saját parancssorát is megtalálta, ezért az éjszakai automatikus ablation-indítás nem működött; reggel kézzel indult el, kb. 1 óra késéssel.
  - Az F-ben egy, a ViTPose-ról tett feltételezésem tévesnek bizonyult; a szöveget javítottam.

---

## 9. Hátralévő lépések

| Lépés | Mit ad | Idő |
|---|---|---|
| **E** – a modellek saját komponensei be/ki (SAM 3D Body kézdekóder és maszk-prompt, WHAM flip-augmentáció, GVHMR `static_cam`, NLF `num_aug`, PromptHMR utóoptimalizálás) | a „klasszikus” ablation, ahogy egy cikkben szokás | kb. 3–4 óra gépidő + 2–3 óra munka; **szabad GPU kell** |
| **A** – kamera-fókusz; **D** – bemeneti felbontás | érzékenység a bemenetre; a PromptHMR igazságos újrafuttatása | modellenként 2–3 futás |
| **G** – hosszú videó (53 s, `~/resources/teszt_video_short.mp4`) | skálázás, memória, drift | előtte kb. 1 óra a referencia elkészítése |
| **H** – valós idejű alkalmasság (frame-ráta, játékosszám, streaming) | élőben melyik modell és milyen beállítás | éjszakai futtatás |
| Videók (B: simítás előtte/utána; C: SAM2 kontra saját tracker) | szemléltetés | a B-hez GPU nem kell, kb. 15 perc |
| Az `evaluate.py` RANSAC-hibájának javítása | sorrendfüggetlen talajsík-metrika | pár perc |
