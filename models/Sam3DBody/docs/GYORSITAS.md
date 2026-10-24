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
| SAM2 tracker (large, `~/WHAM/WHAM/sam2_track.sh`) | 0.86 | ~5 perc (+33 s betöltés) | GPU |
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

### 2. A homográfia párhuzamosítása és ritkítása (várhatóan −15 perc falióra-időben)
- A homográfia független a 3DB-től (`court_projection.py --homography_only` már létezik). **Futhat a CPU-n, miközben a SAM2 és a 3DB a GPU-n megy.**
- Magának a homográfiának a gyorsítása:
  - a frame-enkénti Gauss–Newton illesztés több processzben (8 mag);
  - illesztés csak minden 3–5. frame-en, a köztes frame-eket a meglévő padló-optikai-flow tölti ki. A simítás σ = 80 frame-es, így ez valószínűleg alig ront a minőségen. A tatabányai GT-n mérni kell (medián / p95 hiba, jitter);
  - a U-Net vonalszegmentálás kötegelve, GPU-n.

### 3. Pályán kívüli emberek kiszűrése a 3DB előtt (várhatóan −20–25% a 3DB idejéből)
- A kispadon és a zsűriasztalnál ülők és a háttérben állók a ~18 ember/frame jelentős részét adják. A pályára vetítésben és a csapatbontásban amúgy is eldobjuk őket.
- Ha a homográfia és a SAM2 boxok talppontja alapján a pályán-kívüli szűrés a 3DB **előtt** fut, ők ki sem kerülnek a modellbe.
- Ehhez a 2. pont az előfeltétel: a homográfiának a 3DB előtt kell elkészülnie.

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
