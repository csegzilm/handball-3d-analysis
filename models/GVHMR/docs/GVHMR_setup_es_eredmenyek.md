# GVHMR – telepítés és futtatás kézilabdás videókon

Ez a dokumentum leírja, hogyan lett beállítva a GVHMR a szerveren, és mit mutatnak az eredmények. A felépítés a többi modell leírását követi (`~/Sam3DBody/`, `~/WHAM/`, `~/CoMotion/`). A kimenetek formátuma megegyezik a WHAM-ével, így a modellek közvetlenül összevethetők.

Repo: https://github.com/zju3dv/GVHMR (cikk: [arXiv 2409.06662](https://arxiv.org/abs/2409.06662), SIGGRAPH Asia 2024)
Helye: `~/GVHMR/GVHMR`

---

## 1. A GVHMR röviden

A GVHMR (World-Grounded Human Motion Recovery via **Gravity-View** Coordinates) videóból becsli egy ember mozgását **SMPL-X** testmodellel, **kamera- és világkoordinátában** is.

- **Bemenet trackenként** (ugyanaz a felépítés, mint a WHAM-nél):
  - bounding box sorozat,
  - ViTPose COCO-17 kulcspontok,
  - HMR2.0 képjellemzők,
  - kamera-intrinzika,
  - a kamera szögsebessége.
- **Hálózat:** relatív pozíciókódolású transzformer, a teljes sorozatot egyszerre dolgozza fel.
- **Gravity-View koordináták:** a világkoordinátát frame-enként a gravitáció iránya és a kamera nézőiránya határozza meg. Ezért kevésbé sodródik, mint a WHAM integrált pályája.
- **Kameraforgás:** a demó alapból **SimpleVO**-t használ (SIFT-párosítás és relatív póz, minden 8. frame-en). DPVO opcionális.

**A gyári demó egyszemélyes:** a saját trackeréből (YOLO + track) csak a leghosszabb tracket dolgozza fel. Ezért itt is a SAM2-trackeket kapja, mint a WHAM.

---

## 2. Telepítés

Új conda env: **`gvhmr`** (Python 3.10).

| # | Lépés | Megjegyzés |
|---|-------|-----------|
| 1 | `git clone --recursive` a `~/GVHMR/GVHMR` mappába | |
| 2 | `pip install -r requirements.txt`, a `chumpy` nélkül | torch 2.3.0 + **cu121** (fut a 525-ös driveren), pytorch3d 0.7.6 előre buildelt wheel, ultralytics, pycolmap stb. |
| 3 | `chumpy` külön, `--no-build-isolation` | a setup.py-ja `pip`-et importál (ugyanaz a hiba, mint a WHAM-nél) |
| 4 | `pip install -e .` | |
| 5 | Súlyok: a hivatalos Google Drive mappa **kvótahibát adott** („Too many users have viewed or downloaded this file recently”) | |
| 6 | `hmr2`, `vitpose`, `yolo`, `dpvo` súlyok **a WHAM-ből másolva** | a fájlméretek byte-ra egyeznek a GVHMR-ével |
| 7 | `gvhmr_siga24_release.ckpt` a **`camenduru/GVHMR` Hugging Face-tükörből** | nem hivatalos forrás, ezért **előbb ellenőriztük**: `torch.load(..., weights_only=True)` alatt betölt, csak tenzorokat tartalmaz (247 tenzor, 40,9 M paraméter, `pipeline.denoiser3d.*` kulcsok). Ha a Drive kvóta helyreáll, érdemes a hivatalos fájllal összevetni |
| 8 | SMPL (`SMPL_*.pkl`) és SMPL-X (`SMPLX_*.npz`) **a PromptHMR-ből másolva** az `inputs/checkpoints/body_models/` alá | |

A DPVO-t nem buildeltük, mert a demó alapértelmezése a SimpleVO.

**Licenc:** a GVHMR kódja és súlyai, valamint az SMPL/SMPL-X modellek is csak nem kereskedelmi kutatásra használhatók.

---

## 3. Futtatás (`run_video.py`, `render_video.py`, `run_video.sh`)

- **`run_video.py`** (`gvhmr` env): **többszemélyes GVHMR**. Minden SAM2 trackre (`~/WHAM/WHAM/tracks/<videó>.npz`) külön GVHMR-sorozat fut.
  - **Boxok:** legfeljebb 10 frame-es hézagnál interpolálunk, hosszabbnál a track kettéválik. A simítás olyan, mint a demó trackerénél (kétszer 5-ös mozgóátlag), majd 1,2-szeres nagyítás következik (`get_bbx_xys_from_xyxy`).
  - A videót egyszer olvassuk be fél felbontásban (a demó is ebből vág ki), és trackenként csak a kivágások mennek a ViTPose-ba és a HMR2-be.
  - **Kamera:** `calib/<videó>.txt`, vagyis ugyanaz a MoGe-2 fókusz, mint a többi modellnél (1255 px, illetve 1242 px). A SimpleVO is ezzel kapja meg, kb. 24,7 mm-es egyenértékes fókuszként. A GVHMR alapértéke a kép átlója (2203 px) lenne.
  - **Minimális track-hossz: 30 frame,** ugyanaz, mint a WHAM-nél. Így a két videós modell pontosan ugyanazokat az embereket rekonstruálja.
  - A SMPL-X kimenetet a GVHMR saját `smplx2smpl_sparse` mátrixával **6890 vertexes SMPL mesh-sé** alakítjuk. Így a renderelés és a COCO-17 kulcspontok ugyanúgy készülnek, mint a WHAM-nél és a CoMotionnél.
  - Kimenet: `output/videos/work/<videó>_gvhmr.npz`.
- **`render_video.py`** (`wham` env): ugyanaz a renderer, panelek és pkl-szerkezet, mint a WHAM-nél. A WHAM-hez képest a pkl plusz mezői: `segment_key`, `global_orient_world`, `transl_world` (a GVHMR világkoordinátája, trackenként).
- **`run_video.sh`:** a kettőt futtatja egymás után.

```bash
cd ~/GVHMR/GVHMR
./run_video.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 --output_folder ./output/videos
# run_video.py opciók: --tracks_dir --min_track_frames 30 --max_gap 10 --max_frames N
```

Az ID-k és a színek **megegyeznek** a WHAM, a SAM 3D Body és az NLF SAM2-es futásaiéval.

---

## 4. Eredmények

| Videó | Frame | Track-szakaszok (≥ 30 frame) | Személy/frame (min / átlag / max) | SimpleVO | ViTPose + HMR2 + GVHMR | Render |
|---|---|---|---|---|---|---|
| teszt_video_5mp | 162 | 19 | 17 / 18,8 / 19 | 9 s | 376 s | 5221 s* |
| teszt_video_mozgo | 217 | 39 | 15 / 20,6 / 26 | 11 s | 562 s | 1353 s* |

\* Egy másik felhasználó párhuzamos GPU-tanítása és CPU-terhelése mellett mérve. Szabad gépen a render kb. 1,7 s/frame (lásd a WHAM-et), az inferencia is gyorsabb.

- **Pontosan ugyanazokat az embereket rekonstruálja, mint a WHAM** (18,8 és 20,6 személy/frame), mert ugyanazokat a SAM2-trackeket és ugyanazt a 30 frame-es küszöböt kapják.
- **Kiértékelés** (`~/ModelEval/report/report.md`): **2. hely a hat modell közül (0,78)**, a legjobb videós modell.
  - **2D illeszkedés:** szinte annyira pontos, mint a SAM 3D Body (PCK@0.1 92,1 / 86,7%; sziluett-IoU 0,666 / 0,684).
  - **Időbeli stabilitás:** a SAM2-trackeket kapó modellek közül a legjobb. A póz gyorsulása 8,2 / 16,0 mm/frame² (WHAM: 11,6 / 25,9), a mélységé 75 / 135 mm/frame² (WHAM: 121 / 214).
  - **3D konzisztencia:** jobb, mint a WHAM-é. A bokák medián távolsága a közös talajsíktól 15,3 / 15,8 cm (WHAM: 23,8 / 19,1 cm).
  - **Gyengeség:** a többi modellnél kicsit kisebbnek becsüli az embereket (medián 1,57 m a többiek 1,61–1,65 m-ével szemben).

---

## 5. A repóban végzett módosítások
- **Új:** `run_video.py`, `render_video.py`, `run_video.sh`, `calib/`
- **Letöltve / másolva:** `inputs/checkpoints/` (a GVHMR-checkpoint HF-tükörből, a többi a WHAM-ből és a PromptHMR-ből)
- A GVHMR forráskódjához nem nyúltam.
