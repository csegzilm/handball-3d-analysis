# Futásidő-mérő (`~/ModelEval/bench/`)

Egységes időmérés a hat modellre. Ez az ablation study alapja: a baseline mérése mellett ugyanez a rendszer méri a későbbi variánsokat is (fókusz, felbontás, frame-ráta, hosszú videó, gyorsítások), mindegyiket ugyanúgy.

## Mit mér

| Mit | Honnan |
|---|---|
| teljes falióra-idő, kilépési kód | `bench_run.py` (kívülről) |
| GPU-memória (teljes eszköz, az indítás előtti üresjárathoz képest) és GPU-kihasználtság, 0,25 s-onként | `nvidia-smi -lms` (kívülről) |
| RAM: a folyamatfa PSS-e (a megosztott lapokat arányosan osztja, így a WHAM DPVO-olvasó alfolyamata nem duplázza a torch-könyvtárakat) | `/proc/<pid>/smaps_rollup` (kívülről) |
| zavarás: foglalt GPU az indításkor → `contended` jelölés | kívülről |
| szakaszidők (betöltés, detektálás, tracking, kamera, modell, utófeldolgozás, renderelés) | `stagetimer.py` (a futtató scriptekben) |
| frame-enkénti késleltetés és játékosszám (képenkénti és online modellek) | `stagetimer.py` |
| torch saját GPU-memóriacsúcsa | `stagetimer.py` |

Minden szakaszhatáron `torch.cuda.synchronize()` fut, így a GPU-munka ahhoz a szakaszhoz számít, amelyik elindította.

A `stagetimer.py` **csak akkor aktív, ha a `BENCH_OUT` környezeti változó be van állítva** (ezt a `bench_run.py` teszi meg). Nélküle minden hívás üres, így a futtató scriptek pontosan úgy működnek, mint előtte.

## Fogalmak a riportban

- **s/frame:** (a script teljes ideje − modellbetöltés − renderelés) / frame-szám. Ez az offline futtatás költsége, a bemelegítéssel együtt.
- **állandósult s/frame:** a frame-enkénti idők mediánja. A bemelegítés nélküli érték, élő használatnál ez számít. Csak a képenkénti és online modelleknél (SAM 3D Body, NLF, CoMotion) van, mert a videós modellek nem frame-enként dolgoznak.
- **bemelegítés:** a frame-ek összideje mínusz állandósult s/frame × frame-szám. Ide tartozik például az NLF TorchScript-optimalizálása, ami az első két frame-en kb. 50 s-ig tart, és új dobozszámnál újra lefut.
- **RT-faktor:** s/frame × 30. Az 1,0 a valós idő, a 10 azt jelenti, hogy tízszer lassabb nála.
- **+SAM2:** a SAM2-trackeket használó modelleknél (SAM 3D Body, WHAM, GVHMR, NLF) a modell ideje plusz a SAM2-tracker külön mért ideje.

## Változatok

| Kulcs | Név | Emberek forrása |
|---|---|---|
| `sam2_tracker` | SAM2 tracker | ViTDet-H 10 frame-enként + SAM2.1-L (a négy modell közös bemenete) |
| `sam3dbody`, `wham`, `gvhmr`, `nlf` | SAM 3D Body, WHAM, GVHMR, NLF | a SAM2-trackek (`inputs/tracks`) |
| `sam3dbody_native` | SAM 3D Body (saját detektor) | ViTDet-H képenként, tracking nélkül (a gyári demó) |
| `wham_native` | WHAM (saját tracker) | YOLOv8 + IoU tracker (a gyári demó) |
| `gvhmr_native` | GVHMR (saját tracker) | YOLOv8x + ultralytics tracker, **minden track** (a gyári demó csak a legnagyobbat használja) |
| `nlf_native` | NLF (saját detektor) | az NLF beépített detektora (`detect_smpl_batched`), tracking nélkül |
| `comotion` | CoMotion | saját, beépített detektálás és tracking |
| `prompthmr` | PromptHMR | saját SAM2-pipeline (a gyári `Pipeline`, alapbeállításokkal) |

A kamera mindenkinél a közös MoGe-2 fókusz (`inputs/calib`). Ez alól két kivétel van: a SAM 3D Body maga becsli ugyanezt a MoGe-2-vel (ez a `fov_moge2` szakasz), a PromptHMR pedig a sajátját használja.

## Futtatás

```bash
cd ~/ModelEval/bench
./run_bench.py --list                                    # a változatok
./run_bench.py --models all --videos teszt_video_5mp teszt_video_mozgo --reps 3 --tag baseline
./summarize.py --tag baseline                            # -> report/bench_baseline.md, .csv
```

- A `run_bench.py` minden futtatás előtt megvárja, hogy a GPU szabad legyen (legfeljebb `--max_wait_s`): kevés foglalt memória, alacsony kihasználtság, és ne legyen más saját folyamat, amely nyitva tartja a `/dev/nvidia*`-t. Ismétlésenként halad végig az összes modellen, így a gép állapotának lassú változása nem csak egy modellt érint.
- **Zavarás:** egy futás `contended` jelölést kap, ha az indításkor foglalt volt a GPU, vagy ha futás közben (kb. 2 s-onként ellenőrizve) más GPU-s folyamat jelent meg. Ezek parancssora a JSON `foreign_gpu_procs` mezőjébe kerül. Más felhasználók folyamatai nem láthatók, azokat csak az indításkori ellenőrzés fogja meg.
- **Folytatás és újrafuttatás:** a `--resume` átugorja azokat a futásokat, amelyekhez már van sikeres, nem zavart eredmény, a hiányzókat, a zavartakat és a hibásakat pedig újrafuttatja. Megszakított mérés így ugyanazzal a paranccsal és a `--resume` kapcsolóval folytatható.
- A modellek kimenete a `runs/<változat>/<tag>/` mappába kerül, a repók saját `output/` mappája érintetlen marad. Ezek a kimenetek az értékeléshez is felhasználhatók.
- A mérések helye: `results/<modell>/<videó>__<tag>__rep<k>.json` (mellette a futás naplója `.log`-ként).
- Új videóhoz három fájl kell azonos névvel: `inputs/videos/<név>.mp4`, `inputs/calib/<név>.txt` (`fx fy cx cy`) és `inputs/tracks/<név>.npz` (a `~/WHAM/WHAM/sam2_track.py` kimenete).

## A repókban végzett módosítások

Minden módosítás előtt mentés készült: `orig_scripts/`.

- Mind a hat futtató script (`run_video.py`, illetve `sam2_track.py`): `stagetimer` szakaszok, inaktív állapotban hatás nélkül.
- `Sam3DBody/sam-3d-body/run_video.py`, `WHAM/WHAM/run_video.py`: `--no_render` kapcsoló, csak a `_results.pkl` készül.
- `WHAM/WHAM/sam2_track.py`: `--no_vis` kapcsoló (a `_sam2.mp4` nélkül).
- `GVHMR/GVHMR/run_video.py`: `--tracker yolo`, a GVHMR saját trackere, minden track.
- `NLF/nlf/run_video.py`: `--own_detector`, az NLF beépített detektora.
- A PromptHMR-t a repó módosítása nélkül a `bench_prompthmr.py` futtatja. A pipeline a hálózatait a lépéseken belül tölti be, ezért nála a betöltési idő a szakaszokba számít, és a s/frame kissé felülbecsült.
