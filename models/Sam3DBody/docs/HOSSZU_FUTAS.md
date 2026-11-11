# Hosszú videó: 5 perces 1080p Tatabánya-futás (2026-11-10/11)

**Forrás:** YouTube 2ViFKSJqoP4 (M4 Sport Kézi élő), MOL Tatabánya KC – Szigetszentmiklós.
**Videó:** `~/Sam3DBody/tatabanya_5min_1080p.mp4`: 9000 képkocka, 1920x1080, 30 fps, játékidő 1:56–6:56.
- Nincs benne félidő és térfélcsere.
- A régi `tatabanya.mp4` (GT-klip) ebben az 1661–2075. képkocka (képi egyezéssel ellenőrizve).

## 1. Mi futott, mennyi ideig

| lépés | parancs (röviden) | falióra | csúcs RAM | eredmény |
|---|---|---|---|---|
| SAM2 tracking | `sam2_track.sh --stream` | 2:52 | 6,1 GB | exit 0; 220 373 doboz, 319 ID |
| ritkítás | minden 3. képkocka → `tracks_every3/` | – | – | 73 442 sor |
| SAM 3D Body | `run_video.sh --tracks_dir ./tracks_every3 --stream --drop_vertices --no_render` | 4:30 | 8,3 GB | exit 0; pkl 852 MB |
| homográfia (CPU) | `court_projection.sh --homography_only` | 11:35 | 4,5 GB | exit 0 |
| pályapozíciók | `court_projection.sh --no_render` | 0:14 | 2,4 GB | 52 131 / 73 442 pályán |
| mezszám-olvasás | `jersey_read.sh --step 3 --batch 16` | 0:34 | 6,6 GB | 69 826 kivágás, 14 345 biztos (≥0,8) |
| csapatbesorolás | `team_classify.sh --tracks_dir ./tracks_every3 --no_video` | 0:06 | 6,1 GB | exit 0 |
| trackjavítás | `jersey_track_fix.sh --tag number --tracks_dir ./tracks_every3` (+ keret) | 2 s | – | 319 → 236 ID |
| overlay | `jersey_overlay.sh --names` (minden képkockára visszatöltve) | ~15 perc | – | `output/jersey/tatabanya_5min_1080p_jersey.mp4` |

Naplók, javítások, segédszkriptek (a munkamenet ideiglenes scratchpadjéből átmásolva): `~/Sam3DBody/hosszu_futas/`
- `logs/`: `night.log` (időrend), `fixes.log` (minden hiba és javítás), `*.time` (folyamatjelzők, `/usr/bin/time -v`: futásidő, RAM)
- `scripts/`:
  - `night.sh` (éjszakai vezérlő), `check_stream.py` (stream-kapu), `subsample.py` (minden 3. képkocka);
  - `fill_every_frame.py` (overlay-hez visszatöltés), `eval_window.py` (GT-ablak kiértékelés), `coverage.py` (mezszám-lefedettség);
  - `switches.py` / `sw_detail.py` (ID-csere elemzés), `clock_ocr.py` + `clock.csv` (eredményjelző-OCR a tiszta ablak kiválasztásához)
- képek: `f4998.jpg` / `f5001.jpg` (áttűnés), `verify.jpg` (mezszám-ellenőrző kivágások), `ov1900.jpg` (overlay, bíró „88”-ként)

## 2. Megbízhatóság – tanulságok

1. **Nem volt memóriaszivárgás és sebességcsúszás.**
   - A SAM2 végig 10,5–11,7 s / 10 képkockás darab volt.
   - A SAM 3D Body végig egyenletes volt, kb. 5,4 s / feldolgozott képkocka, 24 ember/képkockával.
   - A RAM-csúcsok 8,3 GB alatt maradtak (31 GB-ból).
   - Hosszú videón ez csak a `--stream` / `--drop_vertices` móddal igaz. A régi mód a SAM2-ben ~12 MB/képkocka, a 3DB pkl-ben ~220 KB/ember-képkocka memóriát foglalt volna, ami 9000 képkockánál nem fér el.
2. **A `--stream` csak két javítás után lett bitre azonos a régi móddal:**
   - az objektum-mutató időkódolása (`num_frames`);
   - a megtartott képjellemző-gyorsítótár.

   Az egyezési teszt (kapu) a futás előtt kifogta. Tanulság: új futási módot mindig bitre egyező összevetéssel kell kapuzni.
3. **A homográfia a szűk keresztmetszet.**
   - A becsült 7,7 óra helyett 11,5 óra lett.
   - Amíg a SAM 3D Body vele párhuzamosan futott, a 3000–3500. képkocka között 43 s/képkockára lassult, máskor 2,6–4,4 s/képkocka volt.
   - A CPU-s vonalillesztés és a GPU-s lépések rosszul férnek meg egymással.
   - Javaslat:
     - a homográfiát külön, vagy darabokra bontva párhuzamosan futtatni (a stabilizátor csak ≤15 képkockás állapotot tart, tehát darabolható);
     - vagy csak minden 3. képkockán számolni, és interpolálni.
4. **A homográfia minősége jó.** 9000 képkockából:
   - 106 NaN;
   - 216 „stale” (tartott);
   - 113 képkocka 0,5 alatti inlier aránnyal.

   A simítás után 100% képkockára van kamerapóz, és csak 1 kiugró képkocka van.
5. **GPU-memória 1080p-n.**
   - A `jersey_read` 32-es batch-csel elfogyott a memóriából, mert a torzókivágások nagyobbak; 16-tal megy.
   - A `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` ezen a vGPU-n nem támogatott („CUDA driver error: operation not supported”), nem szabad használni.
   - Javaslat: a `jersey_read` vágja le a kivágás magasságát (pl. legfeljebb 320 px), vagy válassza a batch-et a felbontásból.
6. **Folyamatkezelés.** A hibák nagy része nem modellhiba volt, hanem üzemeltetési:
   - figyelő nélkül maradt OOM;
   - hiányzó `--tag number`;
   - kb. 2 óra üresjárat a kész lépések után.

   Kell egy egyetlen, végigfutó szkript a reggeli lépésekre is: ellenőrzött exit kóddal, és a GPU-s lépések sorba rendezésével.
7. **Ritkított 3DB → minden képkockás kimenetek.**
   - A csapat- és mezszám-kimenetek csak minden 3. képkockán vannak.
   - A rendereléshez vissza kellett tölteni őket a SAM2 minden képkockás dobozaira (`hosszu_futas/scripts/fill_every_frame.py`, kódmódosítás nélkül).
   - Ha a ritkítás marad, ezt érdemes beépíteni az overlay-be.
8. **Overlay:** a cv2 betűkészlet nem tud ékezetet, ezért a nevekben „??” jelenik meg (Tur??k, Terj??k). Javítás: PIL-lel rajzolni vagy ékezetteleníteni.

## 3. Tracking (a régi GT-ablakon, 415 képkocka, pályán kívüli jóslatok figyelmen kívül)

| futás | MOTA | IDF1 | HOTA | recall | precízió | ID-csere |
|---|---|---|---|---|---|---|
| régi 720p klip | 0,885 | 0,942 | 0,691 | 0,941 | 0,944 | 1 |
| 1080p, 5 perces futás része | 0,871 | 0,933 | 0,685 | 0,934 | 0,937 | 5 |
| ugyanez mezszámos javítás után | 0,871 | 0,934 | 0,685 | 0,934 | 0,937 | 4 |

- A plusz 4 csere egyike sem valódi személycsere, mind kiértékelési határeset:
  - takarásnál a track doboza a látható részre zsugorodik (a GT 25–30%-ára);
  - a szomszéd doboza ezalatt rövid időre jobban fed (GT 27: 10→8→10, GT 33: 5→7→5).
  - A régi futás ugyanott 0,27–0,48 IoU-t adott, csak a küszöb alatt maradt.
- A valódi hiba ugyanaz az 1 újbóli belépés (GT 41), mint a régi futásban.
- A trackek a teljes 5 percen:
  - 319 SAM2 ID, a track-hossz mediánja 291 képkocka (~10 s);
  - 10 ID él legalább 3000 képkockát;
  - kb. 50 új ID / 1500 képkocka, egyenletesen.

**Új hibatípusok hosszú videón:**
- **Kameraváltás áttűnéssel (4995–4999. képkocka).**
  - A SAM2 3 tracken ID-t cserélt.
  - A mezszám alapú split mindhármat megtalálta.
  - A #34 (Davidovic) két darabban maradt, mert az összevonást a vágásnál mért 5,7 m-es ugrás tiltotta.
  - Teendő: vágás- vagy áttűnés-felismerés, és ott a pályás távolsági feltétel lazítása.
- **Track sodródás.**
  - A 201-es track (#9 SZK) 7000 körül a háttérre/elmosódásra csúszik.
  - Közben a valódi #9-et egy új track viszi tovább, így 490 képkockás számütközés lesz.
  - A sodródást a mezszám nem jelzi, mert nincs számváltás, csak olvasás nélküli képkockák jönnek.
- **Bíróra átcsúszó track.** A 14-es track 1977 körül egy bíró dobozán van, majd visszatér.

## 4. Mezszám és keret

- **Lefedettség:** a pályán lévő ember-képkockák aránya, amelyeken van mezszám.

  | | mezőnyjátékos | kapus |
  |---|---|---|
  | régi 720p klip | 66% | 50% |
  | 1080p, ugyanazon az ablakon | **92%** | **100%** |
  | 1080p, teljes 5 perc | 93% | 58% |

- **A „hátsó 4” játékos a régi ablakon** most számot kap:
  - #89 olvasással; a hátán többször jól látszik, ellenőrizve;
  - #8 kizárás+olvasással; elölről látszik, vizuálisan nem ellenőrizhető;
  - #88 kizárás+olvasással: a játékoson helyes, de a track eleje a bírón van.
    - **Mi történt:** a SAM2 14-es tracke a 0–2049. képkockán a bírón van. 2052–2064 között (kb. 1:08) a bíró egy TAT-játékos mellett fut el, és a track átugrik a játékosra. A játékos hátán a 88 többször jól olvasható.
    - **A csapatbesorolás:** képkockánként helyes volt (a bírói klaszter után a TAT). A szerepet viszont a track többsége adja, így az egész track „TAT mezőnyjátékos” lett. Gyanúsnak jelölte (arány < 0,8), de ezt semmi nem használja fel.
    - **A trackjavítás:** csak két olvasott szám ütközésén vág. A bírós szakaszon nincs olvasás, ezért nem vágott, és a kizárás a teljes 0–5907-es trackre ráírta a #88-at.
    - **Teendő:** a trackjavítás előtt vágni kell a képkockánkénti mezklaszter tartós (≥1 s) váltásánál: bíró↔csapat vagy csapat↔csapat.
  - a TAT kapus #21 kizárás+olvasással.
- **Számok összesen:** 24 végső track kapott számot, TAT: 8, 12, 19, 21, 26, 30, 54, 78, 88, 89 (+7), SZK: 2, 9, 10, 19, 23, 29, 34, 35, 38, 55 (+8).
- **Nyitott esetek:**
  - az SZK kapus (285) jelöltjei 12/65/99;
  - a 38-as track #12 kapus, de nem besorolt mezklaszterben van, ezért név nélkül maradt.
- **A javító lépései:** 86 összevonás, 15 számütközés, 3 split, 12 csapat-átsorolás a keret alapján, 3 kizárás+olvasás.
- **A hosszabb videó a lényeg:** a több nézőpont és a hátulról látott pillanatok adják a javulást. A 1080p a hát- és mellszámok olvashatóságát javítja.
  - A tiszta 720p–1080p összevetés (ugyanazon kulcspontokkal, lekicsinyített videón) még hátravan.
