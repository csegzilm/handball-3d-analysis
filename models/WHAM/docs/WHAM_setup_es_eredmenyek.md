# WHAM – telepítés és futtatás kézilabdás videókon

Ez a dokumentum leírja, hogyan lett beállítva a WHAM a szerveren, mi történt közben, és mit mutatnak az output videók. A felépítés a `~/Sam3DBody/SAM3DBody_setup_es_eredmenyek.md` mintáját követi, hogy a két módszer könnyen összevethető legyen.

Repo: https://github.com/yohanshin/WHAM (cikk: [arXiv 2312.07531](https://arxiv.org/abs/2312.07531), CVPR 2024)
Helye: `~/WHAM/WHAM`

---

## 1. A WHAM röviden

A WHAM (World-grounded Humans with Accurate Motion) **videóból** állítja elő az emberek 3D mozgását, **SMPL** testmodellel (6890 vertex, 24 ízület, 10 alakparaméter). Kéz- és arcmodell nincs benne.

A futás lépései egy videón:

1. **Emberdetektálás:** YOLOv8x (ultralytics), frame-enként, csak a „person” osztály.
2. **2D kulcspontok:** ViTPose-H (COCO, 17 pont) minden bounding boxra.
3. **Tracking:** az mmpose `get_track_id` (IoU-alapú párosítás a szomszédos frame-ek között, One-Euro simítással). A **30 frame-nél rövidebb trackeket a WHAM eldobja**, a megmaradók bounding boxait medián szűrővel simítja.
4. **Kameramozgás:** DPVO (Deep Patch Visual Odometry) a teljes képen. A kamera forgását (szögsebességét) használja fel a világkoordinátás mozgáshoz.
5. **Képjellemzők:** HMR 2.0 ViT-enkóder minden track minden frame-jén (a vízszintesen tükrözött képen is).
6. **WHAM hálózat:** trackenként egy időbeli (RNN-alapú) modell. A 2D kulcspontok mozgásából és a képjellemzőkből becsli:
   - az SMPL pózt és alakot,
   - a kamerakoordinátás transzlációt,
   - a talaj-kontaktust (lábak),
   - a **világkoordinátás** gyökérpályát (gravitációhoz igazítva, a kamera forgását kompenzálva).
7. A demóhoz hasonlóan a tükrözött és az eredeti bemenet eredményét átlagoljuk (`FLIP_EVAL`). Temporal SMPLify utófinomítás nincs.

**Fontos különbség a SAM 3D Body-hoz képest:**
- a WHAM **videós** modell: van benne tracking és időbeli konzisztencia, a remegés jóval kisebb;
- **SMPL** (nem MHR), kéz és arc nélkül, kevesebb vertexszel;
- van **világkoordinátás** kimenet is, de ez **trackenként külön** koordináta-rendszer (minden track a saját első frame-jéből indul), így a játékosok nincsenek egy közös világban;
- a rövid vagy széttöredezett trackek kiesnek, ezért frame-enként kevesebb ember kap mesh-t.

---

## 2. Mit csináltunk a munkamenetben

### 2.1 Kiinduló állapot
- GPU: **NVIDIA GRID A100-20C** (vGPU, 20 GB), driver 525.147, ami **legfeljebb CUDA 12.0**-t támogat.
- A régebbi CUDA-k (pl. 11.3) a driverrel visszafelé kompatibilisek, ezért a WHAM **eredeti receptje** (Python 3.9, torch 1.11 + cu113) módosítás nélkül futhat. Ezt választottuk, nem a PromptHMR-es cu126-os vonalat.

### 2.2 Telepítési lépések

Új conda env: **`wham`** (Python 3.9).

| # | Lépés | Miért kellett / megjegyzés |
|---|-------|---------------|
| 1 | `git clone --recursive` a `~/WHAM/WHAM` mappába | almodulok: DPVO, ViTPose |
| 2 | `torch==1.11.0+cu113`, `torchvision==0.12.0+cu113` (pip, a pytorch cu113 indexről) | ez a WHAM által tesztelt verzió. GPU-teszt: OK |
| 3 | `requirements.txt` **constraint fájllal**: `numpy==1.22.3`, `ultralytics==8.0.238`, `opencv-python<4.9`, `scikit-image<0.22`, `matplotlib<3.8`, `scipy<1.12`, `pandas<2.1` | a requirements nagy része nincs pinelve, a mai legfrissebb verziók pedig numpy 2-t vagy újabb Pythont kérnének |
| 4 | Előbb `setuptools==59.5.0`, utána a csomagok **`--no-build-isolation`** módban | a `mmcv==1.3.9` és a `chumpy` setup.py-ja `pkg_resources`-t és `pip`-et importál, ami build isolationben nincs meg |
| 5 | `yapf==0.40.1` | a mmcv 1.3.9 a `FormatCode(verify=...)` régi API-t hívja, ami a yapf 0.40.2-ből kikerült |
| 6 | ViTPose: `python setup.py develop --no-deps`, plusz `json_tricks` | a setuptools 59 nem tud PEP 660-as editable installt |
| 7 | `torch-scatter==2.0.9` (előre buildelt wheel, `data.pyg.org/whl/torch-1.11.0+cu113.html`) | verzió nélkül pip forrásból próbálta buildelni |
| 8 | CUDA 11.3 fordító az env-be: `conda install --override-channels -c nvidia/label/cuda-11.3.1 cuda-nvcc cuda-cudart cuda-libraries-dev cuda-thrust libcublas libcusparse libcusolver libcurand libcufft` | **az `--override-channels` kell!** Nélküle a conda a `cuda-cudart`-ot 12.9-ből húzta be. A `cuda-libraries-dev` metapackage sem hozta a cuBLAS/cuSPARSE fejléceket, ezért kellettek külön |
| 9 | `gcc/gxx 9.5` (conda-forge) és **`sysroot_linux-64=2.17` + `kernel-headers_linux-64=3.10`** | az nvcc 11.3 legfeljebb 10-es gcc-t támogat (a rendszeren 11.4 van). A conda gcc alapból 2.34-es sysroottal jön, aminek a kernel-fejlécében lévő `__s128` típust az nvcc 11.3 nem tudja értelmezni |
| 10 | DPVO build: Eigen 3.4.0 a `thirdparty/` alá, majd `CUDA_HOME=<env> CC/CXX=<conda gcc 9.5> TORCH_CUDA_ARCH_LIST=8.0 pip install --no-build-isolation .` | ellenőrzés: `cuda_corr`, `cuda_ba`, `lietorch_backends` importálható, és a WHAM `SLAMModel` betölt |
| 11 | `pytorch3d==0.7.2` (előre buildelt wheel, `py39_cu113_pyt1110`), `fvcore`, `iopath` | renderelés. **CUDA-s raszterizáló, nem OpenGL**, ezért a SAM 3D Body-nál látott EGL/OSMesa probléma itt nem jön elő |
| 12 | Súlyok (`fetch_demo_data.sh` Google Drive linkjei, `gdown`): `wham_vit_bedlam_w_3dpw.pth.tar`, `wham_vit_w_3dpw.pth.tar`, `hmr2a.ckpt` (2,7 GB), `vitpose-h-multi-coco.pth` (2,5 GB), `yolov8x.pt`, `dpvo.pth`, plusz a `dataset/body_models` segédfájlok | nyilvánosak, regisztráció nélkül letölthetők |
| 13 | SMPL modellek (`SMPL_NEUTRAL/MALE/FEMALE.pkl`) **átmásolva a PromptHMR-ből** (`~/PromptHMR/data/body_models/smpl/`) a `dataset/body_models/smpl/` alá | az SMPL regisztrációhoz kötött, a `fetch_demo_data.sh` felhasználónevet és jelszót kérne |

### 2.3 Videós futtató script

A repo `demo.py`-ja egy videót dolgoz fel, és a saját vizualizációja (`output.mp4`) mindenkit egyenként, átfedések kezelése nélkül renderel, a világnézetben pedig csak a leghosszabb tracket mutatja. Ehhez írtam a `run_video.py`-t és a `run_video.sh` wrappert. **Kimenetük formátuma megegyezik a SAM 3D Body-s scriptével.** A demóhoz képest ezekben tér el:

- **Ugyanaz a kamera-intrinzika, mint a SAM 3D Body futásnál.** A MoGe-2-es fókuszt (`teszt_video_5mp`: 1255 px, `teszt_video_mozgo`: 1242 px) kiolvastam a SAM 3D Body `_results.pkl`-jéből, és `calib/<videó>.txt`-be írtam (`fx fy cx cy`). A script ezt adja át **a DPVO-nak és a WHAM hálózatnak is**. A WHAM alapból a kép átlóját használná fókusznak (1920×1080-nál 2203 px, ~47° látószög), ami ennél a nagylátószögű felvételnél jóval kisebb látószöget feltételezne. Ha nincs calib fájl, a script a WHAM alapértelmezését használja.
- **Detekciós küszöb: 0,5** (`--bbox_thresh`). Ez megegyezik a WHAM alapértékével és a SAM 3D Body futásnál használttal.
- **Minimális track-hossz:** a WHAM alapértéke (30 frame) maradt, de kapcsolóval állítható (`--min_track_frames`).
- **Közös jelenetben renderel** (pytorch3d, teljes frame, z-bufferrel), így az emberek közti takarások helyesek. A színek és a panelek megegyeznek a SAM 3D Body vizualizációjával.
- A demóval egyezően a teljes előfeldolgozás `torch.no_grad()` alatt fut. Enélkül a DPVO és a ViTPose autograd-gráfot halmoz fel (kb. 250 MB/frame), és 30 frame után elfogy a GPU-memória.

Futtatás:
```bash
cd ~/WHAM/WHAM
./run_video.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 --output_folder ./output/videos
# opciók: --bbox_thresh 0.5  --min_track_frames 30  --max_frames N (0 = mind)  --calib_dir ./calib
```

**Sebesség:**
- Előfeldolgozás (detektálás, ViTPose, tracking, DPVO, HMR2-jellemzők): kb. **0,7 s/frame**.
- Maga a WHAM hálózat: néhány másodperc a teljes videóra.
- A renderelés a leglassabb, kb. **1,7 s/frame** (pytorch3d, két 1080p-s render frame-enként). Ennek nagy része a Phong-árnyalás. Ha csak adat kell, videó nem, ez a lépés kihagyható.
- A teljes futás így kb. **2,5 s/frame**, szemben a SAM 3D Body kb. 6 s/frame-ével.

---

## 3. Az output fájlok

Hely: `~/WHAM/WHAM/output/videos/`. Futási napló: `output/run_log.txt`. A köztes adatok (tracking, DPVO kamerapálya, calib) helye `output/videos/work/<videó>/`.

### 3.1 `<video>_vis.mp4` – négypaneles összehasonlító videó
Felbontás: **3840×540** (négy 1920×1080-as panel egymás mellett, fele méretre kicsinyítve), ugyanaz a felépítés, mint a SAM 3D Body-nál:

| Panel | Tartalom |
|-------|----------|
| 1. | **Eredeti frame** |
| 2. | **2D kulcspontok és csontváz:** a WHAM mesh-éből regresszált 17 COCO kulcspont a képre vetítve. **Trackenként saját szín és ID-felirat** |
| 3. | **Mesh overlay:** az összes követett személy SMPL mesh-e (világoskék) a képre vetítve |
| 4. | **Oldalnézet:** ugyanaz, 90°-kal elforgatva a kamerához legközelebbi két ember középpontja körül (a SAM 3D Body-val azonos szabály), fehér háttéren |

- **2. panel:** a SAM 3D Body-hoz hasonlóan ezek **a modell által becsült** pontok (a mesh-ből), nem a ViTPose detekciói. A ViTPose pontjai a pkl-ben külön megvannak. Az ID-feliratokból és a színekből követhető a tracking: ahol egy játékos színe vagy száma megváltozik, ott ID-csere vagy új track van.
- **3–4. panel:** csak azok az emberek látszanak, akik egy legalább 30 frame-es trackhez tartoznak (lásd 4. fejezet).

### 3.2 `<video>_overlay.mp4` – mesh overlay teljes felbontásban
**1920×1080**, ugyanaz, mint a `_vis` 3. panele.

### 3.3 `<video>_results.pkl` – nyers predikciók
Python `pickle` (numpy 1.x-szel írva, numpy 2-vel is olvasható):
```python
{
  "fps": float,
  "cam_int": np.ndarray (3x3),      # a használt kamera-intrinzika
  "calib_source": str,              # honnan jött (calib fájl vagy WHAM default)
  "timing": {"preprocess_s", "wham_s", "render_s"},
  "frames": [                       # frame-enként egy lista, mint a SAM 3D Body pkl-ben
     [ {személy adatai}, ... ],
     ...
  ],
  "tracks": {track_id: {...}},      # a WHAM eredeti, trackenkénti kimenete (lásd lent)
  "slam_results": np.ndarray (N, 7) # DPVO kamerapálya: tx, ty, tz, qx, qy, qz, qw
}
```

Egy személy (`frames[i][j]`) mezői:

| Kulcs | Jelentés |
|-------|----------|
| `track_id` | **tartós azonosító** a videón belül (a SAM 3D Body-nál ilyen nincs) |
| `bbox` | a simított, kulcspont-alapú box `[x1, y1, x2, y2]` pixelben (négyzetes) |
| `pred_vertices` | (6890, 3) SMPL mesh, **kamera-koordinátában, abszolút** (méter). A SAM 3D Body-val ellentétben **nem kell hozzáadni** a transzlációt |
| `pred_keypoints_3d` | (17, 3) COCO kulcspontok a mesh-ből, kamera-koordinátában |
| `pred_keypoints_2d` | (17, 2) ugyanezek a képre vetítve (pixel) |
| `vitpose_keypoints_2d` | (17, 3) a ViTPose detekciója (x, y, konfidencia). Ez volt a WHAM bemenete, és jó 2D referencia is |
| `global_orient`, `body_pose`, `betas`, `transl` | SMPL paraméterek kamera-koordinátában (axis-angle: 3 + 69, alak: 10) |
| `global_orient_world`, `transl_world` | a gyökér orientációja és helyzete a track **saját** világkoordináta-rendszerében (y felfelé) |
| `focal_length` | a használt fókusztávolság |

A `tracks[track_id]` a WHAM demó formátuma: `pose` (T×72), `trans`, `pose_world`, `trans_world`, `betas`, `verts` (T×6890×3), `frame_ids`.

Betöltés:
```python
import pickle
d = pickle.load(open("output/videos/teszt_video_5mp_results.pkl", "rb"))
p = d["frames"][0][0]
print(p["track_id"], p["pred_vertices"].shape)
```

---

## 4. Eredmények számokban

| Videó | Frame | Fókusz | Személy/frame (min / átlag / max) | Trackek (≥ 30 frame) | Teljes hosszú track | Futásidő (előfeld. + WHAM + render) |
|-------|-------|--------|-----------------------------------|----------------------|---------------------|-------------------------------------|
| teszt_video_5mp | 162 | 1255 px | 8 / 9,1 / 11 | 24 | 3 | 122 + 7 + 268 s ≈ 6,6 perc |
| teszt_video_mozgo | 217 | 1242 px | 5 / 8,5 / 12 | 28 | 0 | 150 + 7 + 396 s ≈ 9,2 perc |

Összehasonlításként a SAM 3D Body ugyanezeken a videókon frame-enként átlagosan 17,5, illetve 17,7 embert rekonstruált.

### 4.1 Hol vesznek el az emberek

A detektálást és a trackinget külön is lefuttattam (`detstats.py`). Személy/frame átlagosan:

| Lépés | 5mp | mozgo |
|---|---|---|
| SAM 3D Body (ViTDet-H detektor), összehasonlításként | 17,5 | 17,7 |
| YOLOv8x detekciók (konfidencia ≥ 0,5) | 13,3 | 11,9 |
| legalább 6 látható ViTPose ízület | 13,3 | 11,9 |
| csak a ≥ 30 frame-es trackek (WHAM alapérték) | **9,1** | **8,5** |
| ha a minimális track-hossz 20 lenne | 10,4 | 9,3 |
| ha a minimális track-hossz 10 lenne | 11,8 | 10,2 |

A trackek száma szűrés előtt 137, illetve 196, holott a képen kb. 15–20 ember van. Az 5 frame-nél rövidebb trackek száma 70, illetve 119.

**Következtetés:** a hiányzó játékosok **nem a WHAM hálózat hibái**. Két ok van:
- a YOLOv8x kevesebb embert talál, mint a ViTDet-H;
- az IoU-alapú tracker (mmpose `get_track_id`) a sűrű, keresztező mozgásnál szétszabdalja a trackeket, a WHAM pedig eldobja a rövideket.

A mozgó kameránál a tracker még rosszabb, mert a box-átfedés a kamera mozgásával is változik. A tracking ugyanakkor ad tartós `track_id`-t, de egy játékos a videó során **több ID-t is kap**: teljes hosszú track az 5mp-n 3 van, a mozgón egy sem.

### 4.2 Javítási lehetőségek
- **A detektor és a tracker cseréje,** a WHAM hálózat változatlan:
  - a SAM 3D Body-val azonos ViTDet-H detektor,
  - ByteTrack vagy BoT-SORT (kameramozgás-kompenzációval),
  - vagy egy már meglévő, jobb tracker kimenete.

  Bekötés: a `DetectionModel` helyére egy betöltő kerül, amely a kész trackek boxain futtatja a ViTPose-t. Rövid kiesésnél interpolál, hosszabbnál kettévágja a tracket.
- A `--min_track_frames` csökkentése gyors, de csak részleges javítás: a rövid trackeken a WHAM időbeli modellje kevesebb kontextust kap.

---

## 5. Tanulságok

1. **A régi CUDA-s receptek is működnek ezen a driveren,** ha a torch a saját CUDA runtime-ját hozza (cu113 wheel). A 525-ös driver csak felfelé (12.0 fölé) korlátoz.
2. **Régi CUDA-s extension buildhez a teljes toolchain egyezzen:** az nvcc 11.3 mellé conda-s gcc ≤ 10, **régi sysroot (2.17)** és a CUDA-csomagok **egy csatornából** (`--override-channels`). Különben vegyes verziójú CUDA vagy fejléchibák jönnek.
3. **2021-es pip-csomagoknál** (mmcv 1.x, chumpy) a build isolationt ki kell kapcsolni, és régi setuptools kell. A nem pinelt függőségeket constraint fájllal érdemes rögzíteni.
4. **A pytorch3d-alapú renderelés megkerüli az OpenGL-problémát** ezen a vGPU-n. Ez más projekteknél is jó kerülőút lehet.
5. **Módszertani tanulság:** a WHAM az időbeli konzisztenciát és a trackinget beépítve hozza, de:
   - a tracking egyszerű (IoU), és a rövid trackek eldobása miatt a sűrű, sok takarásos jelenetekben **sok ember kiesik**;
   - a világkoordináta trackenként külön van, ezért közös pályakép (játékosok egymáshoz viszonyított helyzete) csak a kamerakoordinátás kimenetből vagy pályakalibrációval áll elő;
   - a DPVO a teljes képet használja, a mozgó játékosokat nem maszkolja ki. Sok mozgó emberrel ez ronthatja a kamerabecslést (a TRAM pl. kimaszkolja őket).

---

## 6. A repóban végzett módosítások

- **Új:** `run_video.py`, `run_video.sh`, `detstats.py` (detektálási/tracking statisztika), `calib/teszt_video_5mp.txt`, `calib/teszt_video_mozgo.txt`
- **Új (SAM2 tracking, 7. fejezet):** `sam2_track.py`, `sam2_track.sh`, `id_colors.py`, `checkpoints/sam2/sam2.1_hiera_large.pt`, `tracks/`
- **Letöltve:** `checkpoints/` (6 fájl, ~6,5 GB), `dataset/body_models/`
- **Másolva:** `dataset/body_models/smpl/SMPL_*.pkl` (a PromptHMR-ből)
- **Buildelve:** `third-party/DPVO` (az env-be telepítve), `third-party/ViTPose` (develop módban)
- A WHAM forráskódjához nem nyúltam.

---

## 7. SAM2-alapú tracking (a WHAM és a SAM 3D Body közös bemenete)

A 4. fejezet szerint a játékosok nagy része nem a WHAM hálózat miatt esett ki, hanem a gyenge tracking miatt. Ezért a WHAM elé egy **saját SAM2-es trackert** építettünk. Ugyanezeket a trackfájlokat kapja a SAM 3D Body is, így a két modell **azonos emberekkel és azonos ID-kkal** dolgozik.

### 7.1 Működés (`sam2_track.py`)
- **Detektor:** ViTDet-H, 0,5-ös küszöbbel, **ugyanaz, mint a SAM 3D Body futásnál**. 10 frame-enként fut (`--det_every`).
- **Követés:** SAM2.1 Hiera-Large maszk-propagálás a detekciók között.
- A SAM2 a propagálás indítása után nem tud új objektumot felvenni, ezért a videót **10 frame-es szakaszokban** dolgozzuk fel. Minden szakasz elején:
  1. a friss detekciókat Hungarian-párosítással (box IoU ≥ 0,3) a SAM2 maszkjaihoz rendeljük. Az egyezők **a régi ID-val** kapják meg a friss boxot promptként;
  2. akit a detektor most nem talált meg (takarás), az a saját propagált maszkjával megy tovább;
  3. a **nemrég elveszett** trackeket (≤ 60 frame) a detekciók az utolsó ismert boxuk alapján újra felvehetik;
  4. a maradék detekciók **új ID-t** kapnak, kivéve, ha a boxuk több mint felét már egy követett maszk fedi;
  5. ha két ID maszkja 0,7 IoU fölött összeolvad, a régebbi ID marad.
- **Env:** `sam_3d_body` (torch 2.6, ViTDet). A PromptHMR előre buildelt SAM2 wheel-jét (`sam2-1.5-cp311`) telepítettük `--no-deps` módon. A wheel `_C.so` kiterjesztése nem illik ehhez a torch buildhez. Emiatt csak a maszkok lyukkitöltése (opcionális utófeldolgozás) marad ki, a SAM2 figyelmeztetést ad, de fut.
- **Kimenet** (`tracks/`):
  - `<videó>.npz`: `frame`, `track_id`, `bbox` (x1, y1, x2, y2), `det_score` (−1, ha nem detekciós frame), `area`;
  - `<videó>_mot.txt`: ugyanez MOTChallenge formátumban (TrackEval-hez);
  - `<videó>_sam2.mp4`: ID-színű maszkok, boxok és ID-k.

Futtatás:
```bash
cd ~/WHAM/WHAM
./sam2_track.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4
./run_video.sh  --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 \
                --tracker sam2 --tracks_dir ./tracks --output_folder ./output/videos_sam2
# SAM 3D Body ugyanezekkel a trackekkel:
cd ~/Sam3DBody/sam-3d-body
./run_video.sh --videos ../teszt_video_5mp.mp4 ../teszt_video_mozgo.mp4 \
               --tracks_dir ~/WHAM/WHAM/tracks --output_folder ./output/videos_sam2
```

### 7.2 Bekötés a WHAM-be (`run_video.py --tracker sam2`)
- Az `ExternalTracks` osztály a WHAM `DetectionModel`-jének helyére lép. A SAM2 boxokon ViTPose fut, a kimenet pedig ugyanolyan formátumú, mint a WHAM saját trackeréé.
- A WHAM-féle bbox: négyzetes, a box 1,2-szerese, medián szűrővel simítva, ugyanúgy, mint az eredetiben.
- **Hézagok:** legfeljebb 10 frame-es kiesésnél a boxot interpoláljuk (`--max_gap`). Hosszabb kiesésnél a track kettéválik. Ilyenkor a pkl-ben a `track_id` az eredeti ID, a `segment_key` = `track_id` + 10000 × szakaszindex.
- A 30 frame-nél rövidebb trackeket a WHAM továbbra is eldobja (`--min_track_frames`).
- A ViTPose, a DPVO és a HMR2 változatlanul fut.

### 7.3 ID szerinti színezés
- A `id_colors.py` minden ID-hoz stabil, jól elkülönülő színt rendel (aranymetszés-lépésű színárnyalat). Ugyanez a fájl van a SAM 3D Body repóban is (`tools/id_colors.py`), így **egy ID mindkét modell videóján és a SAM2 trackvideón is ugyanolyan színű**.
- Színes a skeleton, a mesh és az oldalnézet is. A korábbi világoskék kinézet a `--mesh_color blue` kapcsolóval kérhető vissza.

### 7.4 Eredmények (személy/frame átlag, trackek)

| | 5mp (álló kamera) | mozgo (mozgó kamera) |
|---|---|---|
| SAM2 trackek | 19 (ebből 17 végig tart) | 51 (ebből 6 végig tart) |
| SAM2 tracking ideje | 135 s | 196 s |
| **WHAM, saját tracker** (4. fejezet) | 9,1 | 8,5 |
| **WHAM, SAM2 trackek** | **18,8** | **20,6** |
| **SAM 3D Body, SAM2 trackek** | 18,8 | 21,4 |
| SAM 3D Body, saját detektor (korábbi) | 17,5 | 17,7 |

- **A WHAM ugyanazokkal a ViTDet-detekciókkal kb. kétszer annyi embert rekonstruál.** Ez megerősíti, hogy a korábbi veszteség a trackelésből jött.
- A `mozgo` videón a WHAM kicsit kevesebb embert ad, mint a SAM 3D Body (20,6 vs. 21,4). Ennek az az oka, hogy a 30 frame-nél rövidebb SAM2 trackeket (11 db) a WHAM eldobja.
- A SAM2 trackek álló kamerán szinte tökéletesek. Mozgó kamerán több a szakadás: be- és kilépő emberek, gyors kamerapásztázás. Ezen a sűrűbb újradetektálás (`--det_every 5`) vagy a hosszabb újra-azonosítási ablak (`--max_lost`) segíthet.
- **Futásidő (WHAM, SAM2 trackekkel):**
  - 5mp: 241 s előfeldolgozás + 17 s WHAM + 316 s render;
  - mozgo: 362 s + 23 s + 397 s.

  Az előfeldolgozás lassabb, mint korábban, mert kétszer annyi trackre fut a ViTPose és a HMR2.
- **Kimenetek:**
  - WHAM: `~/WHAM/WHAM/output/videos_sam2/`
  - SAM 3D Body: `~/Sam3DBody/sam-3d-body/output/videos_sam2/`
  - A korábbi, saját trackeres eredmények a `videos/` mappákban maradtak.

