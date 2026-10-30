# Labdadetekció – terv

Állapot: 2026-10-24. Az első SAM 3-futás a tatabányai videón elkészült (lent: Első eredmények).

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

## Első eredmények – `tatabanya.mp4` (2026-10-24)
A videó 415 frame, 1280×720, 30 fps. Szkript: `sam-3d-body/ball_sam3.sh` (képkockánkénti mód; `--video` = videós mód). Kimenetek: `sam-3d-body/output/ball/`.

**Sebesség és memória:**
- **Képkockánkénti mód:** 0,18 s/frame képkódolás + 0,045 s/frame promptonként. A betöltés ~3 s, a GPU-memória ~2,5–5 GB.
- **Videós mód** („ball”): 0,165 s/frame, 8 s videó-előkészítés. A teljes videó ~1,5 perc, a GPU-memória ~6,5 GB.
  - A videó előfeldolgozását CPU-ra kell tenni (`processing_device="cpu"`). Alapból fp32-ben, egyszerre a GPU-n történik, és 415 frame-nél ez ~5 GB pluszt jelentett, amitől elfogyott a memória.

**Képkockánkénti mód, promptok:**

| Prompt | frame-ek ≥0,3 találattal | ≥0,5 | a legjobb score mediánja |
|---|---|---|---|
| ball | 54% | 27% | 0,33 |
| sports ball | 43% | 24% | 0,25 |
| handball | 25% | 9% | 0,10 |

- **A „handball” rossz prompt**, a „ball” a legjobb.
- A labda kicsi, kb. 10–12 px.
- **Tipikus téves pozitívok:**
  - **valódi tartaléklabdák** a kispad mellett és egy labdatartóban;
  - logók (pl. a K&H Liga logója az eredményjelzőn);
  - reklámfeliratok.
- A frame-enként legjobb jelölt sokat ugrál: az egymást követő frame-ek közti lépések 37%-a >100 px. Pályaszűréssel (a meglévő `output/court/tatabanya_court_H.npz`, 2 m margó) a jelöltek 64%-a marad meg, de az ugrálás alig csökken.

**Videós mód („ball”):**
- **Lényegesen jobb.**
  - A játéklabdát magabiztosan követi: az objektumonkénti score 0,6–0,76.
  - A frame-ek 87%-án van legalább egy objektum, a pályán (2 m margóval) 83%-on.
- **A gond az ID-töredezettség:**
  - a játéklabda több ID-n oszlik meg (id1, id2, id5, és id0 egy része);
  - az id0 a kispad melletti tartaléklabdával kezdődik, és később átugrik a játéklabdára;
  - a frame-ek 39%-án ≥2 objektum is van a pályán.
- **Képpélda (box) prompt:** a `transformers`-es `Sam3VideoModel` csak szöveget fogad. A képes `Sam3Model` box-példája pedig csak arra a képre vonatkozik, amelyiken megadtuk, így frame-ek között nem visz át semmit.

**Videós mód a `teszt_video_mozgo.mp4`-en** (217 frame, 1080p, mozgó kamera, „ball”):
- **Sebesség és memória:** 0,15 s/frame, a teljes videó kb. 40 s, ~3,2 GB GPU.
- **Egyetlen objektum, és ez végig a játéklabda.** Ellenőrizve 8 mintán, köztük kézben tartott labdán és a kapus elkapásán. Itt nincs ID-töredezettség és nincs tartaléklabda.
- **A frame-ek 70%-án követi.** Három kiesés van:
  - **5–15 és 20–61:** a labda látszik, egy játékos kézben tartja, kinyújtva vagy a teste előtt, mégis kiesik. Ez a modell valódi hibája. Kézben tartott labdára a 3DB kéz-kulcspontjaiból származó prior segíthet.
  - **166–178:** a labda a kép alsó szélén kimegy a képből. Ez nem hiba.
- A pályára vetített pozíciók a pályán belül maradnak (x 10,8–37,2 m, y 9,5–17,4 m).

## Egyetlen labdatrajektória összefűzése (`ball_track.sh`)
**Bemenetek:**
- a videós mód objektumai;
- a képkockánkénti mód frame-enkénti jelöltjei, megerősítésként;
- a pálya-homográfia (`output/court/<név>_court_H.npz`).

**Kimenet:** `output/ball/<név>_ball_track.csv`. Oszlopai: frame, x/y px, pálya x/y m, forrás: `det` / `interp` / `none`, SAM 3 ID, score. Mellette egy overlay videó és egy statisztika.

**A lépések:**
1. **Pályán kívüli jelöltek kidobása** (3 m margó; a levegőben lévő labda vetülete a talppontján túl esik). Ez viszi el a kispad melletti tartaléklabdákat.
2. **Szellemszűrés.** A videós score objektumonként állandó. Egy objektum, amely egy idő után egy játékos fehér cipőjén ragad, megtartja a magas score-ját. Ezért egy jelölt csak akkor marad, ha a saját objektumán ±15 frame-en belül legalább 2 frame-en van a közelében (12 px) 0,15 feletti képkockánkénti találat. A tatabányai videón ez az id1 160–370. frame közti cipő-szakaszát dobja ki.
3. **Dinamikus programozás**, frame-enként legfeljebb egy jelölttel:
   - a jelöltek jutalma a képkockánkénti score-juk, plusz 0,2 × a videós score;
   - minden kihagyott frame költség;
   - fizikailag lehetetlen ugrás nem engedett (maximum 0,06 képmagasság/frame);
   - az ID-váltásnak kis költsége van;
   - **legalább 10 frame-es kiesés után a labda bárhol újra felvehető.** Enélkül a lánc nem tud átlépni egy hosszú kiesésen, és a későbbi biztos találatok elvesznek.
4. **Interpoláció:** a legfeljebb 15 frame-es lyukakat lineárisan kitölti.

**Eredmény:**

| Videó | detektált | interpolált | nincs labda | ID-váltás |
|---|---|---|---|---|
| tatabanya | 65% | 4% | 31% | 4 (a játéklabda SAM 3 ID-jai között) |
| teszt_video_mozgo | 70% | 11% | 19% | 0 |

- **Szemmel ellenőrizve:** a tatabányai 8 mintából 4 egyértelműen a labdán van (gurul vagy repül), 1 (t240) a kézben valószínű. 2 (t330, t360) egy futó játékoson van látható labda nélkül; gól utáni szakasz, valószínűleg a labdát viszi, de ez nem biztos. 1 interpolált pont (t371) üres padlóra esik.
- **A maradék kiesések fő oka:**
  - kézben tartott labda (mozgo 20–61; tatabanya eleje, ahol a 10-es kézben tartja);
  - lövés: a tatabanya 255–320. frame-jén egy kapura lövés (felugró játékos) teljesen kimarad.

**Következő lépések:**
1. Pontosságmérés kb. 50 kézzel címkézett frame-en, videónként.
2. A kiesésekben **kéz-prior a 3DB-ből:** a labda annál a játékosnál van, akinek a csuklója az utolsó és a következő detekcióhoz a legközelebb van.
3. A `teszt_video_5mp`-n is lefuttatni (ehhez a képkockánkénti és a videós SAM 3-futás is kell).

## Ha a SAM 3 nem elég: további lehetőségek
- **Több frame-es heatmap modellek:** WASB (BMVC 2023, multi-sport, van kód) vagy TrackNet V3/V4, finomhangolva néhány száz, középpont-pontokkal annotált kézilabda-frame-en.
- **Finomhangolt detektor + követés:** YOLO11 / RF-DETR + SAHI + Kalman.
- **Labdabirtoklás a kezekből:** a SAM 3D Body 3D kéz-kulcspontjai és a pályára vetítés adják a priort. Amikor a labda kézben van, a detektor nem látja, de ebből a prior áthidalja.
- **Pályára vetítés:** a meglévő homográfiával. Repülő labdánál ez csak közelítés, mert a labda nincs a pálya síkján.
