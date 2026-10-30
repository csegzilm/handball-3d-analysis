# SAM 3D Body – telepítés és futtatás kézilabdás videókon

Ez a dokumentum leírja, hogyan lett beállítva a SAM 3D Body (3DB) a szerveren, mi történt közben, és mit mutatnak az output videók.

Repo: https://github.com/facebookresearch/sam-3d-body
Helye: `~/Sam3DBody/sam-3d-body`

---

## 1. A SAM 3D Body röviden

A SAM 3D Body egyetlen képből állítja elő a rajta látható emberek teljes 3D testmodelljét. Ebbe beletartozik a test, a kéz és a láb is. Paraméteres testmodellként a Meta **MHR**-jét (Momentum Human Rig) használja, ami külön kezeli a csontváz szerkezetét és a test alakját. Az SMPL-t, amit a PromptHMR használ, itt nem.

A futás lépései egy képen:

1. **Emberdetektálás:** a ViTDet-H (Cascade Mask R-CNN, COCO-n tanítva, detectron2) bounding boxokat ad.
2. **Kamera-látószög becslése:** a MoGe-2 megbecsüli a kamera belső paramétereit, főleg a fókusztávolságot.
3. **3DB modell:** DINOv3 enkóder és dekóder. Minden bounding boxra kiadja a következőket:
   - MHR paraméterek: póz, alak, skála, kézpóz, arckifejezés
   - mesh vertexek (18 439 vertex/fő)
   - 70 kulcspont 3D-ben és 2D-ben
   - a kamera-transzláció
4. **Opcionális lépés (most nem használtuk):** SAM2 maszk promptként.

**Fontos különbség a PromptHMR-hez képest:** a 3DB *képenként* dolgozik. Nincs benne:
- személykövetés (tracking) a frame-ek között,
- időbeli simítás,
- világkoordinátás rekonstrukció és kameramozgás-becslés.

Ezért a videón a frame-ek között lehet remegés, és ugyanaz a játékos más-más frame-en más indexet kaphat.

---

## 2. Mit csináltunk a munkamenetben

### 2.1 Kiinduló állapot
- GPU: **NVIDIA GRID A100-20C** (virtuális GPU, 20 GB), a driver 525.147, ami **legfeljebb CUDA 12.0**-t támogat.
- Volt már egy `sam_3d_body` conda env (Python 3.11), a függőségek nagy része fent volt benne. A torch viszont **2.14.1+cu130** volt, ami ezzel a driverrel **nem látta a GPU-t** (`torch.cuda.is_available() == False`).
- A PromptHMR env-ben (`phmr_pt2.6`) a `torch 2.6.0+cu126` működött. A CUDA 12.x minor-verzió kompatibilitás miatt a cu126-os buildek mennek a 12.0-s driveren is.

### 2.2 Telepítési lépések

| # | Lépés | Miért kellett |
|---|-------|---------------|
| 1 | `git clone` a repóba, `~/Sam3DBody/sam-3d-body` | – |
| 2 | torch lecserélése: `torch==2.6.0 torchvision==0.21.0` (cu126 index), a cu13-as `nvidia-*` csomagok törlése | a cu130-as build nem fut a 525-ös driveren |
| 3 | `cuda-nvcc`, `cuda-cudart-dev`, `cuda-libraries-dev` conda-ból az env-be | a gépen nem volt nvcc, és a detectron2-nek CUDA-s C++ kiterjesztést kell fordítani |
| 4 | detectron2 (`@a1ce2f9`) buildelése: `CUDA_HOME=<env>`, `FORCE_CUDA=1`, `TORCH_CUDA_ARCH_LIST=8.0` | az INSTALL.md is ezt a commitot írja. Ellenőrzés: a ROIAlign lefut GPU-n |
| 5 | MoGe (`pip install git+https://github.com/microsoft/MoGe.git`) | ez becsüli a FOV-ot (a demo alapértelmezése) |
| 6 | Checkpoint: `facebook/sam-3d-body-dinov3` (`model.ckpt` 2,1 GB, `assets/mhr_model.pt` 0,7 GB) | **gated** repo, hozzáférési kérelem és `hf auth login` kellett hozzá |
| 7 | Detektor súlyok (ViTDet-H, 2,8 GB) és MoGe-2 súlyok előtöltése | nyilvánosak, csak a futtatást gyorsítja |
| 8 | Renderelés beállítása (lásd 2.3) | a pyrender headless módja nem indult |
| 9 | `setuptools<81` | a detectron2 `model_zoo` a `pkg_resources`-t importálja, ami az új setuptoolsból már kikerült |

### 2.3 A renderelés (ez vitte a legtöbb időt)

A mesh-eket a `pyrender` rajzolja. Szerveren nincs kijelző, ezért offscreen kell renderelni. Ennek két módja van: EGL (GPU) és OSMesa (CPU, szoftveres).

1. **pyglet 2.x:** a pyrender importkor betölti a viewerét, ami a pyglet 1.x API-t várja. **Javítás:** `pyglet<2`.
2. **Hiányzó libGLU:** a pyglet 1.5 nem találta. **Javítás:** `conda install -c conda-forge libglu`.
3. **PyOpenGL 3.1.0 EGL hiba** (bytes/str típushiba). **Javítás:** `PyOpenGL==3.1.9`. (A pip jelez egy függőségi ütközést, mert a pyrender 3.1.0-t pinnel, de működik.)
4. **Az EGL ezen a vGPU-n nem használható:** a kontextus létrejön, de nem válik aktívvá (`GL_RENDERER = None`), és az első buffer-feltöltésnél segfault jön. Ez valószínűleg a GRID vGPU OpenGL/EGL támogatásának korlátja.
5. **Megoldás: OSMesa (szoftveres, llvmpipe).**
   - `conda install -c conda-forge "mesalib<25"`. A Mesa 25-ből kivették az OSMesát, ezért kell a régebbi verzió.
   - A conda csomag `libOSMesa32.so` néven teszi fel a libet, a PyOpenGL viszont `libOSMesa`-t keres. Kellett hozzá egy symlink: `libOSMesa.so -> libOSMesa32.so.8` (az env `lib/` mappájában).
   - Futtatáskor kell: `LD_LIBRARY_PATH=<env>/lib` és `PYOPENGL_PLATFORM=osmesa`. Ezt a `run_video.sh` beállítja.
6. **Alpha csatorna:** OSMesa alatt a pyrender figyelmen kívül hagyja az RGBA kérést, és 3 csatornás képet ad. A repo renderere (`sam_3d_body/visualization/renderer.py`) az utolsó csatornát alphaként használta, ami ilyenkor a kék csatorna. Emiatt a mesh-overlay panelen fehér háttér lett a videókép helyett. **Javítás (a repóban módosítva):** ha 3 csatornás a kimenet, az alpha a mélységtérképből jön (`depth > 0`).

### 2.4 Videós futtató script

A repo `demo.py`-ja képmappára készült. Ehhez írtam a `run_video.py`-t és a `run_video.sh` wrappert. A gyári demóhoz képest ezekben tér el:

- **A videót közvetlenül olvassa** (OpenCV), és frame-enként futtatja a teljes pipeline-t.
- **Egyetlen kamera-intrinzika a teljes videóra.** A MoGe-2 öt, egyenletesen kiválasztott frame-en becsül, a script ezek mediánját veszi, és ezt adja át minden frame-hez (`cam_int`). Ha frame-enként külön becsülne, a fókusztávolság ugrálna, és vele együtt a mélység és a mesh mérete is.
  - Becsült fókusz: `teszt_video_5mp`: **1255 px**, `teszt_video_mozgo`: **1242 px**. 1920 px széles képnél ez kb. 75°-os vízszintes látószög.
- **Detekciós küszöb: 0,5** (a demóban 0,8). Így a távolabbi, kisebb játékosokat is jobban megtalálja.
- **Üres frame kezelése:** a script tartalmaz védelmet arra az esetre, ha egy frame-re üres eredmény jönne. A gyakorlatban azonban ez nem fordul elő: ha a ViTDet senkit sem talál, a `tools/build_detector.py` az **egész képet** adja vissza egyetlen bounding boxként, és arra is lefut a 3DB. Ilyenkor a kimenetben megjelenik egy hamis, „teljes képes” személy. A 17 fős jeleneteinkben ez nem fordult elő.
- **SAM2 maszk nélkül** fut (`human_segmentor=None`). A maszk-prompt opcionális, és külön SAM2 telepítést igényelne.

Futtatás:
```bash
cd ~/Sam3DBody/sam-3d-body
./run_video.sh --videos ../teszt_video_5mp.mp4 ../teszt_video_mozgo.mp4 --output_folder ./output/videos
# opciók: --bbox_thresh 0.5  --max_frames N (0 = mind)
```

**Sebesség:** kb. **6 s/frame** 15–20 fős jeleneten. Ennek nagy részét a CPU-s (OSMesa) renderelés viszi: frame-enként két 1080p-s render sok mesh-sel. A modell inferenciája ehhez képest gyors. Ha csak adat kell, videó nem, a renderelés kihagyásával ez többszörösen gyorsulna.

---

## 3. Az output fájlok

Hely: `~/Sam3DBody/sam-3d-body/output/videos/`. Futási napló: `output/run_log.txt`.

### 3.1 `<video>_vis.mp4` – négypaneles összehasonlító videó
Felbontás: **3840×540**. Ez négy darab 1920×1080-as panel egymás mellett, fele méretre kicsinyítve. Az fps megegyezik az eredetivel.

| Panel | Tartalom |
|-------|----------|
| 1. | **Eredeti frame** |
| 2. | **2D kulcspontok és csontváz:** a modell által kiadott 70 MHR kulcspont (test, láb, kéz) a képre vetítve, minden detektált személyre |
| 3. | **Mesh overlay:** az összes személy 3D mesh-e (világoskék) a becsült kamerával visszavetítve az eredeti képre |
| 4. | **Oldalnézet:** ugyanazok a mesh-ek a függőleges tengely körül 90°-kal elforgatva, fehér háttéren |

Az egyes panelek részletei:

- **2. panel:** a pontokat a modell becsüli a 3D-s testből, ezek nem egy külön 2D-s pózdetektor eredményei. A takart végtagokra is ad pontot.
- **3. panel:**
  - Ez mutatja a legjobban, mennyire illeszkedik a rekonstrukció a képhez: a póz, a végtagok helyzete és a test mérete.
  - Minden ember egy közös jelenetben renderelődik, így a mélységi takarások (ki áll ki előtt) is látszanak.
  - Egy személy mélysége (`pred_cam_t` z komponense) a test látszó méretéből és a fókusztávolságból adódik. A 3DB nem tud a pályáról és nem tud közös talajsíkot, ezért a játékosok egymáshoz viszonyított mélysége közelítés.
- **4. panel:**
  - A forgatás középpontja a repo vizualizációjában a jelenet „utolsó két" mesh-ének közepe. A meshek mélység szerint vannak rendezve, így ez a kamerához **két legközelebbi ember**.
  - Ezért ez a nézet a közeli játékosokra fókuszál, a távoli emberek kilóghatnak a képből vagy a szélére kerülhetnek.
  - Arra jó, hogy lássuk a mélységbecslés minőségét: ugyanannak az embernek a testtartása oldalról is értelmes-e, és nincs-e „kilapulva" vagy a kamera felé dőlve.

### 3.2 `<video>_overlay.mp4` – mesh overlay teljes felbontásban
**1920×1080**, ugyanaz, mint a `_vis` 3. panele, csak kicsinyítés nélkül. Részletes vizuális ellenőrzéshez vagy prezentációhoz ez a legjobb.

### 3.3 `<video>_results.pkl` – nyers predikciók
Python `pickle`, szerkezete:
```python
{
  "fps": float,
  "cam_int": np.ndarray (3x3),      # a használt kamera-intrinzika
  "frames": [                       # frame-enként egy lista
     [ {személy 0 adatai}, {személy 1 adatai}, ... ],
     ...
  ]
}
```

Egy személy fontosabb mezői:

| Kulcs | Jelentés |
|-------|----------|
| `bbox` | detektor bounding box `[x1, y1, x2, y2]` pixelben |
| `pred_vertices` | (18439, 3) mesh vertexek, kamera-koordinátarendszerben, a személy gyökeréhez képest |
| `pred_cam_t` | (3,) a személy transzlációja a kamerához képest (méter). A kamerakoordinátás mesh: `pred_vertices + pred_cam_t` |
| `pred_keypoints_3d` | (70, 3) 3D kulcspontok |
| `pred_keypoints_2d` | (70, 2) kulcspontok a képen (pixel) |
| `pred_joint_coords`, `pred_global_rots` | az MHR csontváz ízületeinek pozíciói és globális forgatásai |
| `body_pose_params`, `hand_pose_params`, `shape_params`, `scale_params`, `expr_params`, `global_rot` | MHR paraméterek (póz, kéz, alak, skála, arc, globális orientáció) |
| `mhr_model_params` | a teljes MHR paramétervektor |
| `focal_length` | a használt fókusztávolság |
| `lhand_bbox`, `rhand_bbox` | a kézdekóderhez használt kéz-bounding boxok |

Betöltés:
```python
import pickle
d = pickle.load(open("output/videos/teszt_video_5mp_results.pkl", "rb"))
frame0 = d["frames"][0]           # lista a 0. frame személyeiről
verts_cam = frame0[0]["pred_vertices"] + frame0[0]["pred_cam_t"]
```

**A személyek indexe nem játékosazonosító.** A detektor minden frame-en külön sorba rendezi a bounding boxokat: a bal felső sarok x koordinátája szerint, egyezés esetén y szerint (`tools/build_detector.py:132-136`). Az index így lényegében a balról jobbra vett sorrend az adott frame-en. Ha valaki elhalad egy másik játékos mellett, vagy új ember jelenik meg a képen, az indexek elcsúsznak. A videókon sincs ID: minden mesh egyforma világoskék. A tracking lehetőségeiről a 7. fejezet szól.

---

## 4. Eredmények számokban

| Videó | Frame | Felbontás / fps | Becsült fókusz | Személy/frame (min / átlag / max) | Futásidő |
|-------|-------|-----------------|----------------|-----------------------------------|----------|
| teszt_video_5mp | 162 | 1920×1080 @ 30 | 1255 px | 15 / 17,5 / 20 | ~16 perc |
| teszt_video_mozgo | 217 | 1920×1080 @ 30 | 1242 px | 11 / 17,7 / 24 | ~22 perc |

A detektor a pályán lévő játékosokon kívül a kispadon ülőket, a zsűriasztalnál ülőket és a háttérben állókat is megtalálja, ezért ilyen magas a személyszám. A teljes futás (379 frame) kb. 39 perc volt.

Fájlméretek: a `_results.pkl` nagy, 660 MB, illetve 895 MB, mert minden személyre és frame-re benne van a teljes mesh (18 439 × 3 float). A videók 15–29 MB-osak.

---

## 5. Tanulságok

1. **Driver és CUDA verzió:** a 525-ös driverrel (CUDA 12.0) csak `cu12x`-es torch build működik. A friss alapértelmezett pip torch (cu13) csendben CPU-ra esik vissza. Új env-nél mindig a `cu126`-os indexről érdemes telepíteni, és ellenőrizni a `torch.cuda.is_available()`-t.
2. **A detectron2-t mindig a végleges torch mellé kell buildelni.** Torch-csere után újra kell fordítani. Ehhez nvcc kell, ami conda-ból az env-be telepíthető (nem kell hozzá rendszer-CUDA).
3. **Ezen a vGPU-n a GPU-s OpenGL/EGL renderelés nem működik.** A pyrenderes vizualizációhoz OSMesa kell (Mesa < 25, symlink, `LD_LIBRARY_PATH`). Ez más projekteknél is így lesz (pl. PromptHMR vagy WHAM vizualizáció).
4. **A régi pyrender (0.1.45) és a modern csomagok ütköznek:** pyglet 2, PyOpenGL 3.1.0, valamint az alpha csatorna OSMesa alatt. Ezekre célzott pinek és egy kis javítás kellett.
5. **A setuptools ≥ 81 nem tartalmazza a `pkg_resources`-t,** amire régebbi csomagok (pl. a detectron2) még építenek.
6. **A HF gated modellekhez előre kell hozzáférést kérni,** és a gépen be kell jelentkezni (`hf auth login`).
7. **Módszertani tanulság:** a 3DB nagyon jó egyképes rekonstrukciót ad, sok emberre egyszerre. Videós elemzéshez (játékos-trajektória, időben konzisztens mozgás) viszont még kell köré:
   - tracking,
   - időbeli simítás,
   - közös világkoordináta-rendszer, pl. a pálya síkjára illesztve.

   Ezeket a PromptHMR (vagy a GVHMR, TRAM) beépítve tartalmazza. Összehasonlításnál ezt érdemes figyelembe venni.

---

## 6. A repóban végzett módosítások

- **Új:** `run_video.py`, `run_video.sh`
- **Módosítva:** `sam_3d_body/visualization/renderer.py`. Ha a render 3 csatornás (OSMesa), az alpha a mélységből jön.
- **Módosítva (SAM2 tracking):**
  - `renderer.py`: új `vertex_colors` paraméter (személyenkénti szín, egy render menetben, `pyrender.Primitive` `color_0`-val);
  - `run_video.py`: új `--tracks_dir` és `--mesh_color` kapcsoló.
- **Új:** `tools/id_colors.py` (ugyanaz, mint `~/WHAM/WHAM/id_colors.py`)
- **Env:** a `sam_3d_body` env-be bekerült a SAM2 (`sam2-1.5`, `--no-deps`, a PromptHMR wheel-jéből)
- **Letöltve:** `checkpoints/sam-3d-body-dinov3/`
- **Cache-ben:** a ViTDet súlyok (`~/.torch/iopath_cache/...`) és a MoGe-2 (`~/.cache/huggingface/`)

---

## 7. Tracking (játékos-azonosítás) – lehetőségek a SAM 3D Body-hoz

> Állapot: **a 3. lehetőség egy változata megvalósult**, SAM2-alapú trackinggel (`sam-3d-body/sam2_track.py`; 2026-10-27-ig a `~/WHAM/WHAM` alatt volt, ott most szimlink mutat ide). A trackfájlokat a WHAM és a SAM 3D Body is használja. Részletek: `~/WHAM/WHAM_setup_es_eredmenyek.md`, 7. fejezet. Röviden:
> - futtatás: `./run_video.sh --videos ... --tracks_dir ./tracks --output_folder ./output/videos_sam2`;
> - ilyenkor a saját detektor nem fut, a 3DB a SAM2 boxait kapja (`process_one_image(bboxes=...)`), és minden személy kap egy `track_id`-t a pkl-ben;
> - a mesh-ek és a skeletonok ID szerint színezettek, egy ID ugyanolyan színű, mint a WHAM videóján;
> - személy/frame: 5mp 18,8, mozgo 21,4. Futásidő: kb. 16, illetve 24 perc.
>
> A fejezet többi része az eredeti áttekintés a lehetőségekről.

### 7.1 Miért nehéz ez kézilabdában

- **Egyforma mezek:** egy csapaton belül a megjelenés alapján (ReID) alig lehet megkülönböztetni a játékosokat. A két csapatot és a kapusokat viszont könnyű szétválasztani.
- **Gyakori takarás és ütközés:** a támadás–védekezés helyzeteiben a játékosok egymás mögé kerülnek, ez a klasszikus ID-csere helyzet.
- **Gyors irányváltások:** az egyszerű, egyenes vonalú mozgást feltételező (konstans sebességű) predikció könnyen téved.
- **Mozgó kamera (`teszt_video_mozgo`):** a képen mért elmozdulás a kamera mozgását is tartalmazza, ezt kompenzálni kell.
- **Nem játékos emberek:** a detektor a kispadon ülőket, a bírókat, a nézőket és a stábot is megtalálja (frame-enként 15–20 ember). Őket ki kell szűrni, vagy külön kategóriába kell tenni.
- **Kilépés a képből:** ha egy játékos kimegy a képből, majd visszajön, a tisztán geometriai trackerek **új ID-t** adnak neki. Ugyanazt az ID-t csak akkor kaphatja vissza, ha van valamilyen azonosító jel (pl. mezszám).

### 7.2 Hová lehet bekötni a trackinget

A `SAM3DBodyEstimator.process_one_image()` elfogad **kész bounding boxokat** (`bboxes=`) és **maszkokat** (`masks=`, `use_mask=True`). Ha ezeket megkapja, a saját detektorát nem futtatja. Ezért két csatlakozási pont van:

| | **A) Utólag (post-hoc)** | **B) Előre (tracking-first)** |
|---|---|---|
| Folyamat | 3DB fut, majd a `_results.pkl` bounding boxait/3D adatait összekapcsoljuk | detektálás + tracking, majd a 3DB track-enként kapja a boxot (és maszkot) |
| Újrafuttatás | nem kell | kell (~6 s/frame a jelenlegi beállítással) |
| Előny | gyors kísérletezés, a meglévő eredményekre is működik | a 3D adatok (`pred_cam_t`, alak, magasság) is bevonhatók a párosításba; a kimenet már eleve ID szerint rendezett; a tracker interpolált boxaival a kiesett frame-ek is kitölthetők; a maszkok segítenek takarásnál |
| Hátrány | a pkl-ben **nincs detektor-konfidencia**, így a ByteTrack-féle kétküszöbös logika csak akkor használható, ha a scoret is elmentjük; az alacsony konfidenciájú detekciók elvesznek | a 3DB minősége a tracker boxain múlik |

A két megközelítés kombinálható: a tracker a B) úton adja a boxokat, a 3D jellemzőkből pedig utólag javítjuk az ID-cseréket.

### 7.3 Lehetőségek

#### 1. Egyszerű IoU + Hungarian (SORT-szerű, Kalman-szűrővel)
- **Működés:**
  - A szomszédos frame-ek boxait átfedés (IoU) alapján párosítja, optimális hozzárendeléssel (Hungarian).
  - Egy Kalman-szűrő megjósolja, hol lesz a box a következő frame-en.
  - Rövid kiesés után a track újra felvehető.
- **Előny:** néhány tucat sor kód, nincs új függőség. Utólag (A) is ráhúzható a meglévő pkl-re, azonnal.
- **Hátrány:** ütközéseknél és keresztezéseknél ID-csere, mozgó kameránál pedig sok hiba.
- **Mire jó:** gyors baseline és vizualizáció (színes ID-k), ehhez képest lehet mérni a többi módszert.

#### 2. ByteTrack / OC-SORT / BoT-SORT (kész trackerek)
- **Elérhetőség:**
  - `supervision` (`sv.ByteTrack`, a PromptHMR is ezt használja),
  - `ultralytics` (`model.track(tracker="bytetrack.yaml" | "botsort.yaml")`),
  - `boxmot` (BoT-SORT, OC-SORT, DeepOCSORT, StrongSORT egy csomagban).
- **ByteTrack:** az alacsony konfidenciájú detekciókat is felhasználja a meglévő trackek folytatásához, így takarásnál ritkábban szakad meg a track.
- **OC-SORT:** jobban bírja a nemlineáris mozgást és a rövid kieséseket.
- **BoT-SORT:**
  - Van benne **kameramozgás-kompenzáció** (CMC): a háttér elmozdulását leveszi a mozgásból. A `teszt_video_mozgo`-hoz ez fontos.
  - Opcionális ReID-et is használ. Kézilabdában ennek korlátozott a haszna (egyforma mezek), de a két csapat összekeverését csökkenti.
- **Bekötés:** B) módon. A ViTDet detekciói (score-ral együtt) mennek a trackerbe, a tracker boxai a 3DB-be. Ultralytics esetén akár a YOLO11 is lehet a detektor.
- **Megjegyzés:** az ultralytics **AGPL-3.0** licencű. A `supervision` és a `boxmot` engedékenyebb, de licencet ezeknél is érdemes ellenőrizni, ha a kód publikus lesz.

#### 3. A PromptHMR trackjeinek újrahasznosítása
- **Ami már megvan:** a `~/PromptHMR/results/teszt_video_5mp/results.pkl` 23 tracket tartalmaz (`people[track_id]`). Mindegyikben:
  - `bboxes` (162×4),
  - `detected` (162; ebből látszik, melyik frame-en volt valódi detekció és melyiken interpolált box),
  - `frames`.

  A PromptHMR konfigja (`pipeline/config.yaml`) szerint ez **SAM2-alapú** tracking: detektálás, majd SAM2 videós maszk-propagálás. A ByteTrack is választható (`tracker: bytetrack`).
- **Bekötés:** a PromptHMR track boxait frame-enként átadjuk a 3DB-nek (`process_one_image(bboxes=...)`). Két külön conda env van, ezért köztes fájllal (npz/pkl) dolgoznánk, nem közös Python-folyamatban.
- **Nagy előny – összehasonlíthatóság:**
  - **A két módszer azonos ID-kkal** dolgozna, így játékosonként, frame-enként közvetlenül összevethető a PromptHMR (SMPL-X) és a 3DB (MHR) rekonstrukció. A szakdolgozati vagy önlabos kiértékeléshez ez valószínűleg a legértékesebb.
  - A PromptHMR **kamerapályáját** (`camera_world`, SLAM) is felhasználhatjuk, hogy a 3DB eredményei közös világkoordinátába kerüljenek.
- **Hátrány:**
  - A tracking minősége a PromptHMR-éval egyezik meg, nem lesz jobb.
  - A `teszt_video_mozgo`-ra előbb a PromptHMR-t is le kell futtatni.
  - A mentett eredményből a maszkok törlődnek (`pipeline.py:368`). Ha maszk is kell, a PromptHMR-t úgy kell módosítani, hogy elmentse őket.

#### 4. SAM 3 videós szegmentálás és követés
- **Működés:** a SAM 3 szöveges prompttal (`"person"`) minden embert megtalál és szegmentál, a videós prediktora pedig **saját ID-val követi** az objektumokat (masklet-eket). Így egyszerre kapunk azonosítót, maszkot és boxot.
- **Kapcsolat a repóval:**
  - A 3DB repo már támogatja a SAM3-at **képenkénti detektorként** (`--detector_name sam3`, `tools/build_detector.py`). Az INSTALL.md 6. pontja leírja a telepítést.
  - A videós követéshez a SAM 3 video predictorát kell használni.
- **Bekötés:** B) módon, és a **maszkokat is átadjuk** a 3DB-nek (`masks=`, `use_mask=True`). A 3DB-t maszk-promptra is tanították, ez takarásnál (egymásba kapaszkodó játékosok) javíthatja a mesh minőségét.
- **Előny:** maszk-szintű követés, ami tömörülésben általában robusztusabb a box-alapú trackereknél. Egy modell adja a detektálást, a szegmentálást és a követést.
- **Hátrány:**
  - Új telepítés, és a `facebook/sam3` HF repo is **gated**.
  - Nagyobb GPU-memóriaigény: 20+ objektum, több száz frame, mindez a 20 GB-os vGPU-n. Lehet, hogy szakaszokra kell bontani.
  - Lassabb.
  - A kilépő/visszatérő játékost ez sem azonosítja újra megbízhatóan.

#### 5. 3D- és pálya-alapú tracking (a 3DB kimenetére építve)
- **Ötlet:** a 3DB minden emberre ad 3D helyzetet (`pred_cam_t`) és testalkatot (`shape_params`, `scale_params`). A követést a **pálya síkján, méterben** végezzük, nem a képen.
- **Lépések:**
  1. **Homográfia a képről a pályára.** A kézilabdapálya mérete szabványos (40×20 m), a vonalai (6 m-es, 9 m-es, 7 m-es jel, félpálya) ismertek. 4+ megfeleltetett pontból kiszámolható a kép → pálya homográfia.
     - Álló kamera (`teszt_video_5mp`): egyszer kell kézzel megjelölni a pontokat.
     - Mozgó kamera: frame-enként kell számolni. Ehhez vonaldetektálás vagy keypoint-alapú pályaregisztráció kell, vagy az első frame homográfiájának továbbvitele a kameramozgás-becsléssel (pl. a PromptHMR kamerapályájával).
  2. Minden játékos **talppontját** (a 3D mesh legalsó pontját vagy a két boka kulcspontot visszavetítve) a pályára képezzük. Ez stabilabb, mint a box alsó éle.
  3. Kalman-szűrő pályakoordinátákban, fizikailag értelmes korlátokkal: maximális sebesség ~9 m/s, gyorsulás. A Hungarian költségbe bekerülhet a **testmagasság/alkat** hasonlósága is (MHR `scale`/`shape`), ami egy track életében állandó.
  4. **Szűrés:** ami a pálya poligonján kívül van (kispad, nézők), az nem játékos, vagy külön kategória.
- **Előny:**
  - A perspektíva nem torzít.
  - Az ütközéseknél a 3D mélység segít szétválasztani azokat, akik a képen átfedik egymást.
  - **Melléktermékként kész sportanalitikai adatot ad:** pozíciót, sebességet, megtett távot, heatmapet.
- **Hátrány:**
  - Ez a legtöbb munka, főleg a mozgó kamerás homográfia.
  - A 3DB mélysége képenkénti becslés, zajos lehet. A homográfia talppontjai ezért megbízhatóbbak, mint a nyers `pred_cam_t`.
- **Rokon irodalom:** a 4DHumans/PHALP ugyanígy kombinálja a 3D helyzetet, a pózt és a megjelenést a követéshez (HMR2 mesh-ekkel). Ennek a 3DB-s megfelelőjét kapnánk.

#### 6. Kiegészítő azonosítási jelek (bármelyik fenti mellé)
- **Csapat-klaszterezés mezszín alapján:** a törzs régiójának színéből (maszk vagy a csípő–váll kulcspontok közötti terület) k-means 3–5 klaszterrel: két csapat, két kapus, bírók. A párosításnál két különböző csapatú detekció nem kaphatja ugyanazt az ID-t. Olcsó, és sok ID-cserét megelőz.
- **Mezszám-felismerés:** szövegfelismerés (OCR) vagy erre tanított modell a hát vagy a mell régióján. A mezszám **valódi, tartós azonosító**: egy track szavazással felcímkézhető, és a kilépő/visszatérő játékos is újra összeköthető. Nehézség: a szám csak néhány frame-en olvasható, és erős elmosódás van a felvételeken.
- **Szerepszűrés:** a pálya poligonja és a csapat-klaszter együtt kiszűri a nem játékosokat.

### 7.4 A tracking után: időbeli simítás

Ha megvannak a stabil ID-k, a 3DB képenkénti remegése csökkenthető:

- **Mit simítunk:** a `pred_cam_t`, a kulcspontok és az MHR pózparaméterek idősorát. Forgatásoknál nem a mátrixokat közvetlenül, hanem 6D vagy kvaternió reprezentációban.
- **Hogyan:** **One-Euro szűrővel** (a PromptHMR repóban van implementáció: `pipeline/detector/ViTPose/easy_vitpose/vit_utils/post_processing/one_euro_filter.py`) vagy Savitzky–Golay szűrővel.
- **Alak és skála:** a `shape_params` és a `scale_params` egy játékosnál időben állandó. Ezeket **track-szinten átlagolhatjuk**, és rögzített értékkel újraszámolhatjuk a mesh-t. Ez a méret-ugrálást is megszünteti.
- **Kiesések:** a track rövid kimaradásait a paraméterek interpolálásával tölthetjük ki.

### 7.5 Javasolt sorrend

1. **Gyors baseline (kb. fél nap):**
   - A ViTDet detekciós konfidenciáját is elmentjük.
   - ByteTrack (`supervision`) vagy BoT-SORT (`boxmot`, mozgó kamerára CMC-vel) B) módon bekötve.
   - Track-színek és ID-feliratok a videón, `track_id` a pkl-ben.

   Ebből gyorsan látszik, hol vannak a gyakori hibák.
2. **PromptHMR–3DB összevetés (kb. fél–egy nap):** a PromptHMR trackjeit átadjuk a 3DB-nek. Azonos ID-kkal közvetlenül összehasonlítható a két módszer, és ez a jelenlegi célhoz, a módszerek összevetéséhez, a leginkább illik.
3. **Csapat-klaszterezés és pályaszűrés** a trackelés mellé: olcsó, sokat javít.
4. **Pálya-homográfia és 3D/pálya-alapú tracking:** ha a cél sportanalitika (pozíció, sebesség, táv). Álló kamerán kezdve.
5. **SAM 3 videós követés:** ha a box-alapú trackerek a tömörülésekben elfogadhatatlanul sok ID-cserét produkálnak.
6. **Mezszám-felismerés:** ha tartós, mérkőzésszintű azonosítás kell.

### 7.6 Hogyan mérjük, melyik a jobb

- **Ground truth:** egy rövid szakaszt (pl. 5–10 s) kézzel annotálunk. Egy videós annotáló eszközzel (pl. CVAT) minden játékosra boxot rajzolunk tartós ID-vel.
- **Metrikák:**
  - **IDF1**: mennyire tartósan helyes az azonosítás;
  - **HOTA**: a detektálás és az asszociáció kiegyensúlyozott mértéke;
  - **ID-cserék száma**.

  Kiszámításukra a `TrackEval` csomag való.
- **Annotáció nélkül:** gyors, szubjektív ellenőrzésnek elég megszámolni az ID-cseréket az ID-feliratos videón.
- **3D-s minőség track-szinten:** a simítás hatása mérhető a kulcspontok frame-ek közötti gyorsulásával (jitter): minél kisebb, annál simább a mozgás.
