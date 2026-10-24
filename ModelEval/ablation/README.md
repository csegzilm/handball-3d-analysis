# Ablation study – C, F, B (`~/ModelEval/ablation/`)

Mindhárom vizsgálat a meglévő modellkimenetekből dolgozik, a modelleket nem kell újrafuttatni. A C-hez két natív változat közös formátumú kimenete kell (`make_common.py`, GPU-n), az F és a B csak CPU-t használ.

| Vizsgálat | Kérdés | Script | Riport |
|---|---|---|---|
| **C** – az emberek forrása | Mennyit ér a SAM2-tracking a modell saját detektorához/trackeréhez képest, minőségben és időben? | `ablation_C.py` | `~/ModelEval/report/ablation_C.md` |
| **F** – a kiértékelés robusztussága | Mennyire függ a rangsor a mérés módjától (IoU, embercsoport, talajsík-becslő, 2D referencia, súlyok, normálás, mintavétel)? | `ablation_F.py` | `~/ModelEval/report/ablation_F.md` |
| **B** – utólagos simítás | Mennyit javít egy egyszerű szűrő a remegésen, mennyibe kerül a pontosságban, és megveri-e a simított képenkénti modell a GVHMR-t? | `ablation_B.py` | `~/ModelEval/report/ablation_B.md` (+ `_tradeoff.png`) |

Futtatás, mindhárom egyben, a futásidő-összesítővel együtt:
```bash
~/ModelEval/ablation/run_all.sh      # napló: run_all.log
```

## Közös elvek (`lib.py`)

- **Saját baseline-hoz mért Δ.** Minden változatot a saját kiindulópontjához hasonlítunk, nyers metrikakülönbséggel. A modellek közötti min–max pont relatív, egy új változat a többiek pontját is elmozdítaná, ezért itt nem azt használjuk.
- **Rögzített embercsoport.** A minőségi metrikák a hat baseline modell közös halmazán számolódnak (azokon a referencia-embereken, akiket mind a hat megtalált), mint az `evaluate.py`-ban. Ha egy változat nem minden embert talál meg, a változatot és a baseline-t **ugyanazokon a sorokon** értékeljük.
- **Bizonytalanság.** Párosított, 10 frame-es blokkos bootstrap a frame-eken (2000 ismétlés). Mindkét oldal ugyanazokat a mintavételezett frame-eket kapja. A szomszédos frame-ek nem függetlenek, ezért a blokkos mintavétel kell: egyenkénti mintavétellel az intervallum túl szűk lenne.
- **Ellenőrzés.** A `lib.items()` + `lib.aggregate()` pontosan visszaadja az `evaluate.evaluate()` eredményét (`check_against_evaluate`). Kivétel a talajsík: ott az `evaluate.py` RANSAC-ja egyetlen közös véletlengenerátort használ minden hívásnál, ami miatt az eredmény a kiértékelés sorrendjétől is függ. Az ablation-kód minden frame-nek saját, rögzített seedet ad. A különbség kicsi, de nem nulla, lásd az F 5. pontját.

## Részletek

### C
- Párok: SAM 3D Body / WHAM / GVHMR / NLF a SAM2-trackekkel, illetve a saját detektorukkal vagy trackerükkel. A CoMotion és a PromptHMR csak saját trackerrel fut, ők tájékoztatásként szerepelnek.
- A GVHMR és az NLF natív kimenete a futásidő-mérés futásaiból jön (`~/ModelEval/bench/runs/`), így a minőség és a sebesség **ugyanabból a futásból** származik. A SAM 3D Body és a WHAM natív kimenete a korábbi, azonos beállítású futásokból jön.
- A sebesség forrása: `~/ModelEval/bench/report/bench_baseline.csv`.

### F
- ViTPose-referencia: a WHAM a SAM2-boxokon futtatta a ViTPose-H-t (`~/WHAM/WHAM/output/videos_sam2/`), ezeket használjuk 0,3-as megbízhatósági küszöbbel. Ez a referencia **szándékosan elfogult**, mert a WHAM, a GVHMR és a PromptHMR a ViTPose-t bemenetként kapja. A vizsgálat ezt a torzítást teszi láthatóvá.
- A tiszta sebességmérés (`bench_baseline.csv`) a régi, zavart sebességadatok helyére is bekerül egy pontozási változatban.

### B
- A szűrők a modell saját trackjein, az összefüggő frame-szakaszokon futnak, a 3D kulcspontokra, kamerakoordinátában. A 2D kulcspontok ugyanazt a változást kapják a kamerán át vetítve. A mesh és a sziluett nem változik.
- Savitzky–Golay (offline, 5–25 frame-es ablak) és One-Euro (kauzális, élőben is használható; fc 0,5–4 Hz, β 0 vagy 1).
- A választott szűrőerősség szabálya előre rögzített: a legerősebb beállítás, amelynél a PCK@0.1 legfeljebb 0,5 százalékponttal romlik.

## A repóban végzett módosítás

`~/ModelEval/models.py`: két új, nem rangsorolt változat (`GVHMR (saját tracker)`, `NLF (saját detektor)`), a bench futásainak kimenetére mutatva. Az eredeti fájl mentése: `~/ModelEval/bench/orig_scripts/ModelEval_models.py`.
