# NLF – telepítés és futtatás kézilabdás videókon

Ez a dokumentum leírja, hogyan lett beállítva az NLF a szerveren, és mit mutatnak az eredmények. A felépítés a többi modell leírását követi. A kimenetek formátuma megegyezik a WHAM-ével.

Repo: https://github.com/isarandi/nlf (cikk: [arXiv 2407.07532](https://arxiv.org/abs/2407.07532), NeurIPS 2024)
Helye: `~/NLF/nlf`

---

## 1. Az NLF röviden

Az NLF (Neural Localizer Fields) **képenként** becsli az emberek 3D testét. A modell egy tetszőleges testpontra (bármely testmodell bármely vertexére vagy ízületére) képes 3D helyet jósolni („localizer field”), majd erre SMPL/SMPL-X paramétereket illeszt.

- **Kimenet emberenként:**
  - SMPL paraméterek (`pose` 72, `betas` 10, `trans`),
  - a paraméteres mesh (6890 vertex) és ízületek,
  - a **nem paraméteres** pontok és bizonytalanságuk.
- **Bemenet:** a kép és a boxok, vagy a beépített detektor.
- **Koordináta:** kamerakoordináta, mm-ben.
- **Nincs benne időbeli modell vagy tracking.** Ebben a SAM 3D Body párja.

A modellt egyetlen TorchScript-fájlként adják ki (`nlf_l_multi_0.3.2.torchscript`, 470 MB). A detektor és a testmodellek is benne vannak, más függőség nem kell hozzá.

---

## 2. Telepítés

| # | Lépés | Megjegyzés |
|---|-------|-----------|
| 1 | `git clone` a `~/NLF/nlf` mappába | |
| 2 | Új env: **`nlf`** (Python 3.10), `torch==2.5.1`, `torchvision==0.20.1` (cu124), `opencv-python`, `tqdm`, `scipy`, `numpy<2.3` | a TorchScript modellhez csak torch és torchvision kell. A torchvision importja kötelező, különben nem tölt be a modell |
| 3 | Modell: `models/nlf_l_multi_0.3.2.torchscript` a GitHub Releases-ből (v0.3.2) | regisztráció nélkül letölthető |

**Licenc:** csak nem kereskedelmi kutatásra használható.

---

## 3. Futtatás (`run_video.py`, `render_video.py`, `run_video.sh`)

- **`run_video.py`** (`nlf` env): frame-enként fut.
  - Az emberek a **SAM2 trackek boxai** (`~/WHAM/WHAM/tracks/<videó>.npz`), az `estimate_smpl_batched` kapja meg őket. Ugyanígy fut a SAM 3D Body `--tracks_dir` módban, így **a két képenkénti modell ugyanazokat az embereket, ugyanazzal az ID-val** kapja.
  - Az NLF saját detektorát (`detect_smpl_batched`) nem használjuk.
  - **Kamera:** `calib/<videó>.txt`, a közös MoGe-2 fókusz. Az NLF alapértéke 55°-os látószög lenne.
  - A paraméteres SMPL mesh-t használjuk (ez illeszthető a többi modellhez), mm → m átváltással.
  - Kimenet: `output/videos/work/<videó>_nlf.npz`.
- **`render_video.py`** (`wham` env): ugyanaz a renderer, panelek, COCO-17 regresszor és pkl-szerkezet, mint a WHAM-nél. Az SMPL face-eket a WHAM SMPL-másolatából veszi, mert az `nlf` env-ben nincs chumpy a pkl kibontásához.
- **`run_video.sh`:** a kettőt futtatja egymás után.

```bash
cd ~/NLF/nlf
./run_video.sh --videos ../../Sam3DBody/teszt_video_5mp.mp4 ../../Sam3DBody/teszt_video_mozgo.mp4 --output_folder ./output/videos
```

---

## 4. Eredmények

| Videó | Frame | Személy/frame (min / átlag / max) | Inferencia | Render |
|---|---|---|---|---|
| teszt_video_5mp | 162 | 17 / 18,8 / 19 | 453 s (2,80 s/frame)* | 587 s |
| teszt_video_mozgo | 217 | 15 / 21,4 / 29 | 361 s (1,66 s/frame)* | 808 s |

\* Egy másik felhasználó párhuzamos GPU-tanítása mellett mérve. Az első videóban a TorchScript-modell első hívásainak bemelegítése (JIT-optimalizálás) is benne van.

- **Ugyanazokat az embereket kapja, mint a SAM 3D Body** (18,8 és 21,4 személy/frame).
- **Kiértékelés** (`~/ModelEval/report/report.md`): **4. hely a hat modell közül (0,54)**.
  - **2D illeszkedés:** kiváló, a SAM 3D Bodyval egy szinten (PCK@0.1 91,9 / 85,4%; sziluett-IoU 0,682 / 0,709).
  - **3D konzisztencia:** jó (talajsík: 15,8 / 14,3 cm).
  - **Időbeli stabilitás:** **a leggyengébb.** Képenkénti modellként frame-ről frame-re a legjobban remeg. A póz gyorsulása 46,7 / 86,1 mm/frame², a mélységé 385 / 554 mm/frame², kb. kétszer annyi, mint a SAM 3D Bodyé. Egy ember becsült magassága időben 4–7 cm-t ingadozik.
  - **Javítási lehetőség:** a trackenkénti időbeli simítás (pl. One-Euro szűrő a 3D kulcspontokra és a mélységre) valószínűleg sokat javítana. Ehhez a SAM2-trackek ID-i adottak.

---

## 5. A repóban végzett módosítások
- **Új:** `run_video.py`, `render_video.py`, `run_video.sh`, `calib/`, `models/`
- Az NLF forráskódjához nem nyúltam.
