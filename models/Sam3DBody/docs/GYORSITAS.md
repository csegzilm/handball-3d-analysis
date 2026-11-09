# A pipeline gyorsítása – megfigyelések és teendők

Állapot: 2026-10-24. **Még nincs megvalósítva**, ez a későbbi munka alapja.

A teljes pipeline (SAM2 tracker → SAM 3D Body → homográfia → pályára vetítés → csapatbontás → renderek) egy 12 s-os, 1080p-s videón kb. **75 perc**. Az idő kb. fele csak a megjelenítő videók CPU-s renderelése.

## Mért futásidők

Források:
- `~/ModelEval/bench/results/*/teszt_video_mozgo__baseline__rep0.json`: 217 frame, ~18 ember/frame, a GPU nem volt terhelt;
- `PALYA_VETITES.md` (futásidők);
- `CSAPATFELISMERES.md`;
- `SAM3DBody_setup_es_eredmenyek.md`.

A „12 s-os videón” oszlop 360 frame-re (30 fps) van felszorozva.

| Lépés | s/frame | 12 s-os videón | Hol fut |
|---|---|---|---|
| SAM2 tracker (large, `sam-3d-body/sam2_track.sh`) | 0.86 | ~5 perc (+33 s betöltés) | GPU |
| SAM 3D Body, csak a modell (`run_video.py --no_render`) | 3.1 | ~19 perc (+50 s betöltés) | GPU |
| 3DB overlay/vis render (OSMesa) | ~3 | ~18 perc | CPU |
| Homográfia, `lines` módszer | 2.5 | ~15 perc | CPU (Gauss–Newton illesztés) |
| Padló képi mozgása (optikai flow) | 0.06 | <1 perc | CPU |
| 3D pályás render (`court_mesh_render`, OSMesa) | 1.3 | ~8 perc | CPU |
| Csapat-overlay render (`team_overlay`) | 1.5 | ~9 perc | CPU |
| Csapatbontás (SigLIP + UMAP) | – | néhány perc | a UMAP fix seeddel egy szálon fut |

Összesen kb. 75 perc. Ebből:
- **~35 perc a render**, ami csak megjelenítés;
- **~15 perc a homográfia**, amely CPU-n, sorban fut;
- **~25 perc a tényleges modellfutás** a GPU-n.

A gép: GRID A100-20C (vGPU), 8 CPU-mag, 31 GB RAM, megosztott szerver.

## Gyorsítási lehetőségek, a hozam szerint sorba rendezve

### 1. Renderelés (várhatóan −30 perc)
- Köztes videók nélkül: `run_video.py --no_render`, a `team_overlay` kihagyása, ha csak adat kell.
- Egyetlen végső videó a pipeline végén, **GPU-s renderelővel** (pyrender EGL vagy nvdiffrast) OSMesa helyett. Ez 1–3 s/frame helyett várhatóan tizedmásodperc/frame.
- Megjegyzés: a `bench-gotchas` szerint a pytorch3d raster a GPU-n az összehasonlításokhoz pixelpontos referencia. Új renderelőre váltáskor vizuálisan ellenőrizni kell.

### 2. A homográfia két részre bontva: ritka és durva előre, sűrű és pontos párhuzamosan (várhatóan −15 perc falióra-időben)
A homográfiát két célra használjuk, és a kettőnek más pontosság kell:
- **Ritka, durva H, ez megy elsőként.** Csak arra kell, hogy a 3. pontban eldöntsük, egy ember a pályán van-e. Elég a detektálási frame-ekre illeszteni (a `sam2_track.py --det_every` alapértéke szerint minden 10. frame-re). Pásztázó kamerán a köztes frame-ekre a meglévő padló-optikai-flow (0,06 s/frame) viszi tovább a H-t. Költsége kb. 0,25 s/frame, ami gyorsabb a SAM2-nél (0,86 s/frame), így nem lassítja a sort.
  - A nyers `lines` illesztés pontossága (medián 0,3 m, p95 0,83 m) ehhez bőven elég 1–2 m-es margóval.
- **Sűrű, simított H, ez megy párhuzamosan.** A végső pályára vetítéshez kell. **A CPU-n fut, miközben a SAM2 és a 3DB a GPU-n megy** (`court_projection.py --homography_only` már létezik). Gyorsítási lehetőségek:
  - a frame-enkénti Gauss–Newton illesztés több processzben (8 mag);
  - illesztés csak minden 3–5. frame-en, a köztes frame-eket a padló-optikai-flow tölti ki. A simítás σ = 80 frame-es, így ez valószínűleg alig ront a minőségen. A tatabányai GT-n mérni kell (medián / p95 hiba, jitter);
  - a U-Net vonalszegmentálás kötegelve, GPU-n. A ritka H-hoz már kiszámolt frame-eket újra lehet használni.

A futási sorrend:
```
CPU:  ritka H (detektálási frame-ek) ─┐                sűrű H + simítás ─────────────┐
GPU:                                   └► SAM2 (szűrt promptok) ► 3DB (csak pályán lévők) ┴► vetítés, csapatok
```

### 3. Pályán kívüli emberek kiszűrése már a felismeréskor (−20–25% a 3DB-ből, és a SAM2 is gyorsul)
A kispadon és a zsűriasztalnál ülők és a háttérben állók a ~18 ember/frame jelentős részét adják. A pályára vetítésben és a csapatbontásban amúgy is eldobjuk őket. **A cél, hogy már a tracker se ismerje fel őket.** A SAM2 ideje az objektumok számával nő, így a tracker is gyorsul, nem csak a 3DB.

**Hol:** a `sam-3d-body/sam2_track.py` `track_video` függvényében, rögtön a `detect(detector, frames[s], ...)` hívás után (minden `det_every`-edik frame-en). A ritka H-val a pályára vetítjük minden detektált box talppontját (az alsó él közepét), és kidobjuk azokat, amelyek a pályán kívül esnek (40 × 20 m, plusz margó). Ezek a boxok így nem kapnak ID-t: a SAM2 nem követi, a 3DB nem dolgozza fel őket.
- A szkript 2026-10-27 óta a `sam-3d-body/` alatt van (a WHAM-ben csak szimlink maradt). A szűrés új kapcsolóval (pl. `--court_H <npz>`) kerüljön be, és alapértelmezésben a mostani viselkedés maradjon, hogy a bench és a WHAM-es demó trackjei ne változzanak.

**Miért detekció-szűrés, és miért nem a kép kimaszkolása:**
- **A túloldali játékosok kilógnak a padló-poligonból.** A távoli oldalvonalon álló játékos teste a képen a vonal fölé, a „pályán kívüli” részbe nyúlik, a padlómaszk levágná. Ehhez egy kb. 2,5 m magas pálya-hasábot kellene vetíteni.
- **A közeli kispad a képen a pálya elé takar.** A közeli oldalon ülők a maszkon átjutnának, talppont-szűrés így is kellene.
- **A határon álló embert kettévágja.** Ez rossz SAM2-maszkot és rossz 3DB-kivágást adna. A 3DB-nek az eredeti frame kell.
- **A detektort nem gyorsítja.** A ViTDet a teljes képen fut, akár maszkolt, akár nem.
- A talppont-szűrés pontosan a „vonalon belül van-e” kérdést nézi, és a takarásra sem érzékeny.

**Buktatók:**
- **Vonalon kívül játszó játékos:** kézilabdában gyakori a bedobás, és a szélső a gólvonal mögé is kifut. 1–2 m margó kell. A szűrés **csak az új ID-k születését akadályozza**: egy már követett ID-t ne vágjon el, ha a játékos rövid időre kilép, különben a track megszakad, és az illető új ID-t kap.
- **Cserék:** a pályára belépő játékos első detekciója a vonalon belül lesz, így automatikusan ID-t kap. Ezzel a megoldással a cserék kezelése magától megoldódik.
- **Ha a ritka H egy frame-re nem megbízható** (kevés vonal látszik): az utolsó megbízható H-t tartjuk meg (mint a `--max_hold_frames`). Ha nincs ilyen, abban a frame-ben ne szűrjünk.
- **Mérés:** a szűrt és a szűretlen futás összevetése a két tesztvideón. A pályán lévő trackek számának, hosszának és ID-váltásainak ugyanannyinak kell maradnia, csak a pályán kívüliek tűnjenek el.

#### Megvalósítva (2026-11-09): szűrés a tracker után, a 3DB előtt
Első lépésként nem a trackerbe került, hanem egy külön lépésbe a SAM2 és a 3DB közé: `sam-3d-body/track_court_filter.py` (+ `.sh`, `handball` env). Ez a 3DB-időt adja vissza, a SAM2-t nem gyorsítja. A `run_video.py`-hoz nem kellett nyúlni.
- **Talppont:** a SAM2-box alsó élének közepe, a frame saját (nyers) homográfiájával vetítve (`<court>/<name>_court_H.npz`, a `court_projection.sh --homography_only` kimenete). A 3DB-talppont ekkor még nincs meg.
- **A döntés frame-enként születik**, a track 1 s-os mozgó többségével, ugyanúgy, mint a `team_classify.py`-ban. A lecserélt és leülő játékos csak attól a frame-től esik ki, amikor kiment. Ezzel a fenti „ne vágja el a követett ID-t” buktató is megoldódik: az ID megmarad, csak a pályán kívüli frame-jei nem mennek a 3DB-be.
- **Margó: oldalvonal 0,8 m, gólvonal 1,5 m. Az 1–2 m-es oldalvonal-margó itt nem használható.** A tatabányai GT-n mérve (GT-személyhez párosított boxok elvesztése / eldobott boxok aránya):

  | oldalvonal-margó | eldobott boxok | elveszett GT-box |
  |---|---|---|
  | 0,2 m | 36% | 20 |
  | 0,5 m | 34% | 1 |
  | 0,6 m | 31% | 0 |
  | **0,8 m** | **25%** | **0** |
  | 0,9 m | 17% | 0 |
  | 1,0 m | 6% | 0 |

  - A legtávolabbi GT-játékos boxa 0,59 m-re nyúlik az oldalvonalon túlra. A box alja durvább, mint a 3DB-talppont.
  - A kispad kb. 1 m-re ül a vonal mögött, ezért 1 m felett szinte semmi nem esik ki.
  - A gólvonal-margó 1 és 2 m között itt nem számít. A 1,5 m a gólvonal mögé kifutó szélsők miatt maradt.
- **Eldobott boxok:**

  | videó | eldobott boxok | ebből track, amely sosem volt a pályán |
  |---|---|---|
  | tatabanya | 25% | 5 |
  | 5mp | 15% | 3 |
  | mozgo | 27% | 18 |

  Mindhárom videón minden eldobott box olyan ember, akit a `team_classify.py` (3DB-talppont, 0,2 m) is `sideline`-nak ítélt.
- **Használat:**
  ```
  ./court_projection.sh --homography_only --videos V
  ./track_court_filter.sh --videos V                        # tracks/ -> tracks_on_court/
  ./run_video.sh --videos V --tracks_dir ./tracks_on_court ...
  ```
  **A `team_classify.sh`-nak és a `pipeline_eval.py`-nak is a `--tracks_dir ./tracks_on_court` kell.** A `team_classify.py` a 3DB-eredmény nélküli boxokat a box alapján vágja ki, és a pályapozíció nélküli kivágásokat pályán lévőnek veszi. A szűretlen `tracks/`-szal tehát a kiszűrt emberek pályán lévő játékosként jelennének meg.
- **Még hátravan:** egy teljes futás a szűrt trackekkel (3DB → csapatok → eval) és az időmérés. Utána jöhet a fenti tracker-szintű változat a SAM2-gyorsításhoz (`sam2_track.py`, csak új ID születésének tiltása).

### 4. A 3DB okosabb futtatása (akár 2×)
- Most `inference_type="full"` fut, vagyis a test- és a kézdekóder is, a kezekhez külön kivágásokkal. A `"body"` mód kihagyja a kézdekódert, ezzel kb. a felére mehet le az idő. Kérdés, kell-e a kézpóz (pl. labdabirtokláshoz a csukló is elég lehet, lásd `LABDA_DETEKCIO.md`).
- bf16 autocast és `torch.compile`: tipikusan 1,3–2×, de a pontosságot ellenőrizni kell.
- Frame-en belül az emberek már kötegelve futnak (`process_one_image` minden boxot egyszerre kap), ezen nincs mit nyerni.

### 5. Kisebb SAM2 modell (−2–3 perc)
- `sam2_track.py --sam2_model base_plus` vagy `small` large helyett. Mérni kell, rosszabbak-e az ID-váltások.

### 6. UMAP (néhány perc)
- Fix seed nélkül többszálon fut, vagy UMAP helyett PCA. Ellenőrizni kell, hogy a csapatbontás stabil marad-e (`CSAPATFELISMERES.md` 3.x).

## Reális cél
- 1–3. pont: ~75 percről **~25–30 percre**.
- A 4. ponttal együtt: **~15 perc** körül.
- Ezen túl a GPU-s rész (SAM2 + 3DB, kb. 4 s/frame) a szűk keresztmetszet. Ennél gyorsabbat csak a modellek felváltásával lehetne elérni.

## Teljes mérkőzésre skálázva
A felnőtt kézilabda 2 × 30 perc játékidő. Mivel az óra megállítható (időkérés: csapatonként 3 × 1 perc, félidőnként legfeljebb 2), egy félidő felvétele a valóságban 35–40 perc. 30 perc játékidő 30 fps-sel kb. 54 000 frame.

| Állapot | 12 s-os videó | Egy félidő (30 perc) | Teljes meccs |
|---|---|---|---|
| Jelenlegi | ~75 perc | ~190 óra (~8 nap) | ~16 nap |
| 1–4. pont után (cél) | ~15 perc | ~37 óra | ~75 óra |
| Csak SAM2 + 3DB (GPU, ~4 s/frame) | ~24 perc | ~60 óra | ~120 óra |

A fenti lépések tehát rövid klipekre elegendők, teljes mérkőzésre nem. Ehhez további lépések kellenek:

### 7. A 3DB ritkább futtatása, interpolációval
- A 3DB csak minden 3. frame-en fut (30 helyett 10 fps), a köztes frame-ek pózát és pozícióját interpoláljuk. A pozíciókat a SAM2 trackek és a homográfia minden frame-re megadják, és a track-enkénti Kalman/RTS simítás (`court_track_smoothing.py`) már megvan.
- Ez kb. 3× a GPU-s részen. Gyors mozdulatoknál (dobás, ugrás) mérni kell, mennyit romlik. Ott lehet sűrűbben futtatni (adaptív frame-ráta, pl. a 2D mozgás nagysága alapján).

### 8. Csak az elemzéshez szükséges emberek, és csak élő játékban
- A pályán lévő 14 játékos (plusz bírók, ha kellenek). A pályán kívüliek kiszűrése (3. pont) itt még többet hoz.
- Időkérés, szünet és megállított játék alatt nem kell 3DB, csak pozíció. Ezek a szakaszok kiszűrhetők (pl. a játékosok mozgásából vagy az eredményjelzőből).

### 9. Több GPU, darabolt feldolgozás
- A videót átfedő szakaszokra vágjuk, és párhuzamosan dolgozzuk fel. A track-ID-kat az átfedésben kell összefésülni.
- A frame-szintű lépések (3DB, homográfia) jól párhuzamosíthatók. Az idő a GPU-k számával nagyjából lineárisan csökken.

Tájékozódó becslés: a 7. és a 8. pont együtt további ~3–5×, így egy félidő **~8–12 óra** egy GPU-n. Ez egy éjszakai futás. Két GPU-val ennek kb. a fele.

## Mérési szabályok gyorsításkor
- Minden változatot a `~/ModelEval/bench/run_bench.py` időzítőjével mérünk. A bemelegítést és az állandósult s/frame-et külön adjuk meg.
- Futtatás előtt ellenőrizzük, hogy a GPU szabad-e (megosztott szerver), és a vGPU memóriáját az egész eszközre mérjük.
- A gyorsítás nem ronthatja a minőséget: a homográfiánál a tatabányai GT-hiba, a 3DB-nél a mesh-egyezés, a csapatbontásnál a két tesztvideó eredménye a referencia.
