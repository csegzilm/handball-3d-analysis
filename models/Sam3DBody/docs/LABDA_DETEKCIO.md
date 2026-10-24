# Labdadetekció – terv

Állapot: 2026-10-24. **Még nincs megvalósítva**, később csináljuk.

## Cél
Első lépésként zero-shot kipróbálás: mennyire találja meg a **SAM 3** szöveges vagy képpélda-prompttal a labdát a kézilabda-felvételeinken, annotáció nélkül. Ez adja a kiindulási szintet, mielőtt finomhangolásba kezdenénk.

## Miért SAM 3 és nem SAM 2
- **SAM 2:** csak vizuális promptot fogad (pont, box, maszk), és promptonként egy objektumot követ. Szöveget nem ért, saját detektora nincs. Ha a labda eltűnik (kézben van, takarja valaki), újra kell promptolni.
- **SAM 3** (Promptable Concept Segmentation):
  - a prompt rövid szöveg („handball”) vagy képpélda (egy bekeretezett labda);
  - egy fogalom **összes** példányát adja vissza, ID-val;
  - beépített DETR-szerű detektor, egy SAM 2-szerű tracker és egy „presence head” van benne;
  - videóban minden frame-en újradetektál, így takarás után magától visszatalál.

## Előfeltételek (felmérve)
- A `handball` env `transformers` 5.20.2 már tartalmazza a SAM 3-at (`Sam3Model`, `Sam3Processor`, `Sam3VideoModel`, `Sam3VideoProcessor`). **Nem kell telepíteni semmit**, és a `sam_3d_body` envhez sem nyúlunk.
- **Blokkoló:** a `facebook/sam3` HF repo gated. A `csegzilm` HF fiók (a token megvan) még nincs engedélyezve (403). Hozzáférést itt kell kérni: https://huggingface.co/facebook/sam3
- GPU: A100-20C. A SAM 3 (~0,85 milliárd paraméter, bf16) belefér.

## Megvalósítás (új, különálló fájlok; a `run_video.py`-hoz nem nyúlunk)
1. `sam-3d-body/ball_sam3.py`
   - Videó beolvasása cv2-vel, `--start`, `--frames`, `--stride` opciókkal (első körben ~300 frame).
   - **Képkockánkénti mód:** `Sam3Processor(images=frame, text=prompt)`, majd `Sam3Model`, utána `post_process_instance_segmentation`. Minden jelölt mentése (box, score, maszk középpontja, terület) alacsony küszöbbel (~0,2).
   - **`--video` mód:** `Sam3VideoModel` inference sessionnel, végigpropagálva.
   - **Promptvariánsok:** „handball”, „ball”, valamint képpélda-prompt (egy kézzel bekeretezett labda egy frame-en).
   - Kimenet:
     - `output/ball/<video>_sam3_<prompt>.npz`;
     - overlay MP4;
     - statisztika: detekciós arány, score-eloszlás, s/frame, GPU-memória.
2. `sam-3d-body/ball_sam3.sh`: a `handball` env pythonjával, a `court_projection.sh` mintájára.

## Ellenőrzés
- Mindhárom videó (`tatabanya.mp4`, `teszt_video_5mp.mp4`, `teszt_video_mozgo.mp4`) első ~300 frame-jén futtatjuk.
- Szemmel átnézzük a jellemző helyzeteket: repülő labda, kézben tartott labda, takarás.
- Összesítjük a téves pozitívokat (fej, cipő, reklámtábla), a kieséseket és a sebességet.
- Ebből derül ki, hogy elég-e a SAM 3, vagy kell a finomhangolás.

## Ha a SAM 3 nem elég: további lehetőségek
- **Több frame-es heatmap modellek:** WASB (BMVC 2023, multi-sport, van kód) vagy TrackNet V3/V4, finomhangolva néhány száz, középpont-pontokkal annotált kézilabda-frame-en.
- **Finomhangolt detektor + követés:** YOLO11 / RF-DETR + SAHI + Kalman.
- **Labdabirtoklás a kezekből:** a SAM 3D Body 3D kéz-kulcspontjai és a pályára vetítés adják a priort. Amikor a labda kézben van, a detektor nem látja, de ebből a prior áthidalja.
- **Pályára vetítés:** a meglévő homográfiával. Repülő labdánál ez csak közelítés, mert a labda nincs a pálya síkján.
