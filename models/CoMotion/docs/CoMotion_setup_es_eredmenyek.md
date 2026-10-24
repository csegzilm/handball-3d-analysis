# CoMotion – telepítés és futtatás kézilabdás videókon

Ez a dokumentum leírja, hogyan lett beállítva a CoMotion a szerveren, és mit mutatnak az eredmények. A felépítés a `~/Sam3DBody/SAM3DBody_setup_es_eredmenyek.md` és a `~/WHAM/WHAM_setup_es_eredmenyek.md` mintáját követi. A kimenetek formátuma megegyezik a WHAM-ével, így a modellek közvetlenül összevethetők.

Repo: https://github.com/apple-aiml-research/ml-comotion (cikk: [arXiv 2504.12186](https://arxiv.org/abs/2504.12186), ICLR 2025)
Helye: `~/CoMotion/ml-comotion`

---

## 1. A CoMotion röviden

A CoMotion egy **online, sokszemélyes** 3D pózbecslő és tracker, egyetlen modellben. Kimenete **SMPL** (6890 vertex, 24 ízület, 10 alakparaméter), **kamerakoordinátában**. Kéz és arc nincs benne.

Frame-enként két lépés fut:
1. **Detektálás:** a teljes kép **512×512-re kicsinyítve és kitöltve** (padding) megy be egy ConvNeXt-alapú hálózatba. Ez minden emberre közvetlenül SMPL-jelöltet ad.
2. **Frissítés (update):** a meglévő trackek pózát a hálózat **közvetlenül az új képből frissíti**, nem detekciókat párosít össze. Így a takarásokon át is követni tud. Az új detekciókból új trackek indulnak.

Ezen felül:
- egy jelenetváltás-detektor (scenedetect) vágásnál újraindítja a trackeket;
- a futás végén a demó törli azokat a trackeket, amelyeket egyszer sem sikerült detekcióhoz illeszteni.

**Különbségek a többi modellhez képest:**

| | SAM 3D Body | WHAM | CoMotion |
|---|---|---|---|
| Bemenet | kép (frame-enként) | track-sorozatok | videó, online |
| Tracking | nincs (vagy külső: SAM2) | külső (YOLO+IoU vagy SAM2) | **beépített, tanult** |
| Testmodell | MHR (18 439 vertex, kéz, arc) | SMPL | SMPL |
| Koordináta | kamera | kamera + trackenkénti világ | kamera |
| Kamera | MoGe-2 fókusz | átadott fókusz + DPVO | átadott fókusz (alapból 2·max(W, H)) |

---

## 2. Telepítés

### 2.1 Env
Új conda env: **`comotion`** (Python 3.10).

| # | Lépés | Megjegyzés |
|---|-------|-----------|
| 1 | `git clone` a `~/CoMotion/ml-comotion` mappába | |
| 2 | `torch==2.5.1`, `torchvision==0.20.1` a **cu124** indexről | a repó a torch 2.5.1-et pineli. A cu12x-es build a CUDA minor-verzió kompatibilitás miatt fut a 525-ös driveren (CUDA 12.0) |
| 3 | függőségek: `click coremltools einops ffmpeg-python opencv-python pypose scenedetect tensordict timm==1.0.13 transformers==4.48.0 tqdm smplx scipy`, a torchot constraint fájllal rögzítve (`~/CoMotion/setup/constraints.txt`) | |
| 4 | `chumpy` a repó által megadott commitról, `--no-build-isolation` | a setup.py-ja `pip`-et importál |
| 5 | `pip install --no-deps -e .` | maga a `comotion_demo` csomag |
| 6 | **`scenedetect<0.7`** (0.6.7.1) | a 0.7-es API timecode objektumot vár, a CoMotion viszont int frame-számot ad át (`AttributeError: 'int' object has no attribute 'frame_rate'`) |
| 7 | súlyok: `bash get_pretrained_models.sh` (Apple CDN, regisztráció nélkül) | `comotion_detection_checkpoint.pt` (1,0 GB), `comotion_refine_checkpoint.pt` (0,4 GB) |
| 8 | SMPL neutral modell: `src/comotion_demo/data/smpl/SMPL_NEUTRAL.pkl`, **átmásolva a PromptHMR-ből** | |

Az `aitviewer`-t (a gyári vizualizációt) **nem telepítettük**: OpenGL kell neki, ami ezen a vGPU-n nem működik (lásd a SAM 3D Body EGL/OSMesa tapasztalatait).

**Licenc:** a súlyok az Apple Machine Learning Research Model License alá esnek, ami **csak nem kereskedelmi kutatási célra** használható.

### 2.2 Futtató scriptek
A gyári `demo.py` helyett két saját script készült, egy wrapperrel:

- **`run_video.py`** (`comotion` env): a CoMotion futtatása.
  - **Ugyanaz a kamera, mint a többi modellnél:** `calib/<videó>.txt` (a SAM 3D Body futásból vett MoGe-2 fókusz: 1255 px, illetve 1242 px). A CoMotion alapértéke `2·max(W, H)` = 3840 px lenne, ami kb. 28°-os látószög, jóval szűkebb a valódinál.
  - Ugyanaz az utófeldolgozás, mint a demóban (`cleanup_tracks`, `min_matched_frames=1`).
  - Videónként új tracker és jelenetváltás-detektor.
  - Kimenet: `output/videos/work/<videó>_comotion.npz` (soronként egy (frame, track) pár: SMPL `pose`/`trans`/`betas`, mesh, `K`; csak numpy) és `<videó>_mot.txt` (MOTChallenge formátum).
- **`render_video.py`** (`wham` env): a WHAM `run_video.py`-jének rendererét (pytorch3d, CUDA-raszterizáló), oldalnézetét és kulcspont-rajzolóját használja.
  - A COCO-17 kulcspontok ugyanazzal a regresszorral (`J_regressor_coco.npy`) készülnek, mint a WHAM-nél, így a két SMPL-modell kulcspontjai pontosan összevethetők.
  - Kimenet: `_vis.mp4`, `_overlay.mp4`, `_results.pkl`, a WHAM-mel azonos szerkezetben. A mesh-ek ID szerint színezettek (`--mesh_color blue` a világoskék kinézethez).
- **`run_video.sh`:** a kettőt futtatja egymás után.

```bash
cd ~/CoMotion/ml-comotion
./run_video.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 --output_folder ./output/videos
# opció: --max_frames N
```

**A CoMotion track-ID-i a saját trackeréből jönnek, nem a SAM2-ből.** Ezért a színek és ID-k **nem** egyeznek a WHAM és SAM 3D Body SAM2-es futásaival. Személyenkénti összevetéshez a trackeket box-átfedés alapján párosítani kell.

---

## 3. Eredmények

| Videó | Frame | Fókusz | Trackek | Személy/frame (min / átlag / max) | Inferencia | Render |
|---|---|---|---|---|---|---|
| teszt_video_5mp | 162 | 1255 px | 30 | 7 / 10,2 / 13 | 36 s (**0,22 s/frame**) | 277 s |
| teszt_video_mozgo | 217 | 1242 px | 46 | 6 / 10,3 / 16 | 45 s (0,21 s/frame) | 367 s |

### 3.1 Összevetés a SAM2 trackekkel (`compare_to_sam2.py`)
Frame-enként párosítjuk a CoMotion boxait (a vetített SMPL mesh kiterjedése) a SAM2 trackek boxaival (Hungarian, IoU ≥ 0,5). A SAM2 trackek itt referenciaként szolgálnak, nem ground truth-ként.

| | 5mp | mozgo |
|---|---|---|
| SAM2 személy/frame | 18,8 | 21,4 |
| CoMotion személy/frame | 10,2 | 10,3 |
| **SAM2-vel követett emberekből a CoMotion által is megtalált** | **47%** | **43%** |
| CoMotion boxok SAM2-párja nélkül | 13% | 11% |
| Medián box-magasság: megtalált vs. kihagyott | 136 px vs. 97 px | 125 px vs. 89 px |

### 3.2 Értékelés
- **Messze a leggyorsabb:** kb. 4,7 fps 1080p-n, online. A többi modell 2,5–7 s/frame (rendereléssel együtt).
- **A játékosok több mint felét kihagyja.** A kihagyottak jellemzően a kisebb, távolabbi emberek. A kép 512×512-re kicsinyítve megy be, így egy 90 px magas játékosból kb. 24 px lesz. A videón az is látszik, hogy a világos padlón álló fehér mezes játékosok közül sokat nem talál meg.
- **A tracking beépített,** és amit megtalál, azt jellemzően stabilan követi. A track-ID-k azonban **nem** egyeznek a SAM2-vel, ezért a WHAM és a SAM 3D Body SAM2-es futásaival box-párosítással lehet összevetni (ahogy a `compare_to_sam2.py` teszi).
- **Lehetséges javítás:**
  - a kép átfedő darabokban (tile) futtatva a játékosok nagyobbak lennének a hálózat bemenetén, de a trackeket utána össze kellene fésülni;
  - vagy csak a pályát tartalmazó kivágás futtatása.

  Mindkettő eltér a CoMotion gyári használatától.

---

## 4. A repóban végzett módosítások
- **Új:** `run_video.py`, `run_video.sh`, `render_video.py`, `compare_to_sam2.py`, `calib/` (a WHAM-ből másolva)
- **Letöltve:** `src/comotion_demo/data/` (súlyok)
- **Másolva:** `src/comotion_demo/data/smpl/SMPL_NEUTRAL.pkl` (a PromptHMR-ből)
- A CoMotion forráskódjához nem nyúltam.
