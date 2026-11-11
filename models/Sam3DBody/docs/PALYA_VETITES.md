# Pálya-homográfia és a 3D alakok vetítése a pályasíkra

Ez a dokumentum leírja, hogyan kerülnek a SAM 3D Body (3DB) rekonstrukciói a kézilabdapálya méteres koordináta-rendszerébe:

- pályavonal-alapú homográfia,
- a homográfia időbeli simítása,
- a 3D mesh-ek ráállítása a pályasíkra.

A SAM 3D Body telepítéséről és a `run_video.py`-ról a `SAM3DBody_setup_es_eredmenyek.md` szól. Ez a munka arra épül, de **nem módosítja** azt: minden új fájl külön van.

Röviden, a teljes folyamat:

```
videó ──► run_video.sh (sam_3d_body env, meglévő)          ──► <név>_results.pkl, <név>_overlay.mp4
  │
  └──► court_projection.sh (handball env)
         1. pályavonal-szegmentálás + homográfia frame-enként ──► <név>_court_H.npz    (nyers, cache)
         2. padló képi mozgása, összekötés, simítás, kamerapóz ──► <név>_court_motion.npy, <név>_court_cam.npz
         3. talppontok vetítése a pályára                      ──► <név>_court_positions.csv, <név>_court.mp4
  │
  └──► court_mesh_render.sh (sam_3d_body env)
         4. 3D mesh-ek a pályasíkon, játékosonkénti simítás,   ──► <név>_court3d.mp4, <név>_court_meshes.pkl,
            láb-rögzítés, renderelés                              <név>_court_positions_smoothed.csv
```

---

## 1. A homográfia forrása: `handball_field_registration`, „lines” módszer

A homográfia a `~/handball_field_registration` repóból jön, ez egy klón. Háromféle módszert tud:

| Módszer | Bemenet | Lényeg |
|---|---|---|
| `keypoint` | YOLO26-pose, 39 pályapont | `cv2.findHomography` (MAGSAC) a pontokra |
| `lines` | soronkénti pályavonal-szegmentáló U-Net (11 vonalosztály) | egyenesekből DLT, majd minden vonalpixel távolsága a saját sablonvonalától (Gauss–Newton, robusztus veszteség) |
| `lines_keypoints` | a kettő együtt | a fenti optimalizálás, a keypointok is benne vannak |

### 1.1 Melyik a legjobb: mérés a tatabányai videón

A tatabányai tesztvideóhoz (`/data/hungarian_vids/tatabanya_teszt`, 415 frame, 1280×720) van ground truth. A teljes pipeline-t futtattam: YOLO26 detektor, ByteTrack és homográfia.

| Módszer | Match rate | Medián hiba | p95 hiba | Jitter (átlag) | Stale frame-ek | Futásidő |
|---|---|---|---|---|---|---|
| `keypoint` | 0.64 | 2.20 m | 4.91 m | 1.01 m | 5.5% | ~1 perc |
| **`lines`** | **0.66** | **0.30 m** | **0.83 m** | 0.19 m | **0.2%** | ~20 perc |
| `lines_keypoints` | 0.24 | 0.56 m | 1.84 m | 0.16 m | 59% | ~36 perc |

- **A `lines` módszert választottam.** Nagyságrenddel pontosabb, mint a keypointos.
- **A hibrid rosszabb.** A minőségkapu, a `HomographyStabilizer`, azt nézi, hogy a „feature”-ök (vonalak és keypointok) mekkora része illeszkedik 4 px-en belül. A sok, pontatlan YOLO-keypoint lehúzza ezt az arányt a 0.3-as küszöb alá, ezért a frame-ek 59%-át eldobja.
- **Adatszivárgás nincs.** A tatabányai frame-ek a vonalmodell és a keypoint-modell tanítóadataiban sem szerepelnek, csak a vonalmodell test splitjében. Ellenőrizve: `court_lines_v1/manifest.json` → `"test_videos": ["tatabanya_teszt"]`.
  - Egy kivétel lehetséges: a `mixed` forrás tartalmát név alapján nem lehetett ellenőrizni.

Használt modellek (balu tanította őket, csak olvasunk belőlük):
- vonalmodell: `/data/models/segmentation_unet_lines/resnet34_court_lines_v1/best.pth`
- keypoint-modell (csak az összehasonlításhoz): `/data/models/keypoint_yolo_pose/yolo26_pose_v2_court_kp/weights/best.pt`

### 1.2 Javítás a `handball_field_registration` klónban

A két Sam3DBody-videón a `lines` módszer elsőre **minden frame-et eldobott**, pedig a vetített vonalak szemre tökéletesen illeszkedtek.

**Az ok:**
- A `line_registration._court_in_front` azt követelte meg, hogy a pálya mind a négy sarka és a középpontja a kamera előtt legyen.
- Ez a kamera viszont kb. 9.4 m magasan, az oldalvonal mögött, meredeken lefelé néz. A nem látható túlsó sarok (0, 20) ezért a kamera képsíkja *mögé* esik.
- A tatabányai, oldalról néző kameránál ez nem jött elő.

**A javítás:**
- Most csak a **képen ténylegesen látszó** pályapontok kerülnek ellenőrzésre: egy 0.5 m-es rács a pályán és 2 m-es margón, abból a képre eső pontok. Ezeknek kell a kamera előtt lenniük.
- Ez a valódi fizikai feltétel: a látott padló nem lehet részben tükrözve a kamera mögül.

**Ellenőrzés:**
- A repó tesztjei átmennek (8/8).
- A tatabányai `lines` eredmények a javítás előtt és után **számjegyre azonosak**.

A változás a klónban nincs commitolva (`src/handball/field_registration/line_registration.py`). Érdemes jelezni balunak.

---

## 2. A homográfia simítása (`court_smoothing.py`)

A frame-enként külön illesztett homográfia zajos. Ettől a vetített pozíciók remegnek, akkor is, ha a kamera áll. Videóra offline dolgozunk, így időben középre igazított (késleltetés nélküli) simítás használható.

### 2.1 Elvetett változat: simítás a kamerapózon keresztül

Az első ötlet a „fizikailag helyes” út volt:
- Rögzített K kamera-intrinzika mellett a padló-homográfia `K [r1 r2 t]` alakú, vagyis csak a 6 szabadsági fokú kamerapóztól függ.
- Minden frame homográfiáját pózra bontottam, a pózt (kvaternió + kamerapozíció) simítottam, majd a homográfiát újraépítettem.

**Ez szisztematikusan 1–2 m-rel elcsúsztatta a vetítést:**
- A MoGe-2-vel becsült K (f = 1255 px, ezt használta a 3DB is) nem pontosan illik a vonalakból illesztett homográfiához: |r1|/|r2| = 0.988 az ideális 1 helyett.
- Emiatt a merev póz nem tudja visszaadni az illesztett homográfiát.
- Tünet: a `teszt_video_5mp`-n a „pályán belüli” személy-frame-ek száma 2582-ről 3038-ra ugrott, vagyis a kispadon ülők is a pályára kerültek.

### 2.2 A használt módszer: összekötés a képi mozgással, majd rövid simítás

A simításnak kétféle hibát kell kezelnie:
- **gyors remegést**: frame-ről frame-re néhány cm;
- **lassú lebegést**: a vonalas illesztés másodperceken át lassan „úszik”. Az álló kamerás `teszt_video_5mp`-n egy fizikai padlópont vetített helye így akár 29 cm-t is vándorol. Ezt egy rövid Gauss-szűrő nem veszi ki, és látszik is: az egész pálya a játékosokkal együtt lassan mozog.

A lassú lebegés hosszú ablakú átlagolással szüntethető meg. Ehhez tudni kell, mennyit mozdult közben a kamera. A „nem mozgó” kamera sem áll teljesen: frame-enként medián 0.33 px a mozgás, és a videó alatt 26 px-ig eltávolodik, majd visszajön.

**1. A padló képi mozgása** (`floor_motion`), szomszédos frame-ek között:
- sarokpontok (`goodFeaturesToTrack`) csak a padlón: azokon a pixeleken, amelyeket a frame nyers homográfiája a pályára és egy 3 m-es margóra vetít;
- a játékosok boxai kimaszkolva;
- piramisos Lucas–Kanade optikai áramlás, előre-hátra ellenőrzéssel (legfeljebb 0.5 px eltérés);
- RANSAC-homográfia, 1 px-es küszöbbel.

A padló síkja miatt ez bármilyen kameramozgásra pontosan homográfia: pásztázásra, zoomra, sőt eltolásra is. Mindkét videón a frame-párok 100%-án sikerült megmérni.

**2. Összekötés** (`_fuse_through_motion`):
- Minden *t* frame négy kontrollpontjának pályahelyét újrabecslöm a környező *s* frame-ek nyers illesztéseiből. Az *s* frame illesztése a *t* frame-ből nézve `H_s · (t → s képi mozgás)`.
- Súlyozott, robusztus átlagot számolok. A súly két Gauss-tényező szorzata:
  - időben: σ = 80 frame;
  - **a két frame között felhalmozódott képi mozgásban**: σ = 20 px.
- A becsléseket, amelyek a mediántól 3 MAD-nál (legalább 10 cm-nél) jobban eltérnek, eldobom.
- A mozgás szerinti súly azért kell, mert a láncolt mozgásbecslés hibája a befogott mozgással nő. Ennek hatására:
  - **álló vagy rezgő kameránál** az ablak másodperces nagyságrendű, így sok tucat független illesztés átlagolódik;
  - **gyors pásztázásnál** az ablak néhány frame-re rövidül.
- Egy korábbi, csak időbeli súlyozású változat (σ = 80 frame) a mozgó kamerás videó gyors pásztázásainál 3–4 px-lel a valódi vonalak mellé csúszott. Ezt a mozgás szerinti súly szüntette meg.

**3. Rövid simítás** a négy kontrollponton:
- Négy rögzített képpont a kép alsó, padlóval borított részén: x = 15% és 85%, y = 45% és 95% a kép méretéhez képest. Ezek pályahelyén (8 szám) futnak a következő lépések.
- **Hampel-szűrő** (±7 frame, a kiugró érték küszöbe max(3·1.4826·MAD, 10 cm)).
- Lineáris interpoláció a legfeljebb 15 frame-es résekben.
- **Gauss-simítás**, σ = 4 frame, középre igazítva.
- Végül frame-enként `cv2.getPerspectiveTransform` a négy simított pontpárból.

Négy pontpár egyértelműen meghatároz egy homográfiát, így ez a lépés zajmentes bemenetet változatlanul ad vissza, és mind a 8 szabadsági fokot megtartja.

**Paraméterek** (`court_projection.py`):
- `--window_sigma 80`: 0 kikapcsolja az összekötést;
- `--motion_sigma_px 20`;
- `--smooth_sigma 4`.

### 2.3 Validálás ground truth-szal (tatabányai videó, pásztázó kamera)

`court_smoothing_eval.py`. A detekciók helyett a ground truth boxokat használom (talppont = a box alsó közepe), így a hiba **csak a homográfiáé**.

| Változat | Medián hiba | Átlagos hiba | p95 hiba | Kontrollpont-jitter* | Képsarok-jitter** |
|---|---|---|---|---|---|
| nyers | 0.095 m | 0.160 m | 0.594 m | 6.28 cm | 0.185 m |
| csak Gauss, σ = 2 | 0.098 m | 0.163 m | 0.594 m | 0.43 cm | 0.129 m |
| csak Gauss, σ = 4 | 0.099 m | 0.165 m | 0.589 m | 0.20 cm | 0.123 m |
| csak Gauss, σ = 8 | 0.116 m | 0.178 m | 0.580 m | 0.16 cm | 0.118 m |
| **összekötés (80 frame, 20 px) + Gauss σ = 4: alapérték** | **0.096 m** | **0.162 m** | **0.588 m** | **0.17 cm** | **0.118 m** |

\* A négy kontrollpont pályapozíciójának második differenciája (|p<sub>t+1</sub> − 2p<sub>t</sub> + p<sub>t−1</sub>|): a frame-ről frame-re jelentkező remegés, amit egy sima kameramozgás nem okoz.
\*\* A repó saját `evaluate_homography_smoothness` metrikája: a négy képsarok vetített elmozdulása szomszédos frame-ek között. Ebben a valódi kameramozgás is benne van.

**Következtetés:**
- A remegés 37-szer kisebb.
- A pontosság a nyerssel egyezik: a medián +1 mm, a p95 javul.
- A hosszú csak-Gauss (σ = 8) ezzel szemben a pásztázásokat is elmossa, és rontja a pontosságot.

Összevetve: a teljes pipeline-ban mért 0.30 m-es medián hibának csak kb. a harmada jön a homográfiából (0.095 m ground truth boxokkal). A többi a detektor boxaiból és a talppont-becslésből adódik.

### 2.4 A két Sam3DBody-videón

Ezekhez nincs ground truth. Két, egymástól független mérőszámot használtam.

**Lebegés (álló kamera):** egy 10×6-os rács fizikai padlópontjait a mért képi mozgással végigkövetem a videón, és mindig ugyanazt a fizikai pontot vetítem a homográfiával. Ennek a pályahelynek állandónak kellene lennie.

| `teszt_video_5mp` | Szórás | Vándorlás (átlag / max) |
|---|---|---|
| nyers | 4.7 cm | 19 / 35 cm |
| csak Gauss, σ = 4 | 4.2 cm | 16 / 29 cm |
| **összekötés + Gauss (alapérték)** | **1.1 cm** | **5 / 11 cm** |

Ez a mérőszám a képi mozgásláncot is használja, ezért a vonalakhoz mért hiba a független ellenőrzés.

**A vetített sablonvonalak távolsága a szegmentált vonalpixelektől** (relatív skála, kisebb a jobb):

| | `5mp` | `mozgo` |
|---|---|---|
| nyers | 0.12 | 0.13 |
| csak Gauss, σ = 4 | 0.12 | 0.19 |
| összekötés, csak időbeli súly | 0.14 | 0.28 (pásztázáskor elcsúszik) |
| **összekötés, mozgás szerinti súllyal (alapérték)** | **0.14** | **0.19** |

Egyik videón sincs kiugró frame, és mindkettőn a frame-ek 100%-ára sikerült a homográfia.

**Mi a maradék mozgás a játékosoknál?** Az álló kamerán egy játékos frame-enkénti pályaelmozdulása két részre bontható:
- a homográfia változásából: a nyers homográfiával átlag 1.9 cm, simítás után 0.4 cm;
- a talppont képi mozgásából: átlag 4.3 cm, p99 29 cm. Ez a játékos valódi mozgása és a 3DB lábpont-becslésének zaja együtt.

---

## 3. A 3D alakok a pályasíkon (`court_mesh_render.py`)

### 3.1 Koordináta-rendszer

**Pálya:**
- origó a pálya egyik sarka;
- x a 40 m-es oldalvonal mentén;
- y a 20 m-es gólvonal mentén;
- z = x × y.

A sablon miatt a z tengely a padlóba mutat, így a „fel” irány a −z. A padló a z = 0 sík.

**Kamera:** a simított homográfiából és a 3DB-nek adott K-ból bontva (`court_smoothing.decompose`).
- `teszt_video_5mp`: (21.3, 22.0) m-nél áll, 9.4 m magasan.
- `teszt_video_mozgo`: (20.3, 22.1) m-nél áll, 9.3 m magasan.

Ez a középvonalhoz közeli, az oldalvonal mögötti galériás kamerának felel meg, tehát hihető.

### 3.2 Egy személy elhelyezése

A 3DB kimenete kamera-koordinátákban van (OpenCV: x jobbra, y le, z előre): `pred_vertices` a gyökérhez képest, a `pred_cam_t` pedig a transzláció. Ebből:

1. **Orientáció:** a mesh-t a frame kamera-forgatásával (Rᵀ, kamera → pálya) a pálya koordinátáiba forgatom.
2. **Pozíció:** a talppontot a 2D kulcspontokból számolom (`court_track_smoothing.sole_point`): a 6 lábpont (két nagylábujj, két kislábujj, két sarok) átlagos x-e és a **legalsó** lábpont y-ja. Ezt a simított homográfiával a pályára vetítem, ez adja az (x, y)-t. A mesh-t úgy tolom el, hogy a 3D lábpontjainak átlaga erre a padlópontra kerüljön.
   - *2026-11-09-ig a 6 lábpont sima átlaga volt.* Az a talp fölött van (a kulcspontok a talp felett ülnek, és a felemelt láb is beleszámít), ezért a pályán kb. 0.5 m-rel a kamerától távolabbra esett. A tatabányai GT-n a `court_positions.csv` mediánhibája 0.57 m-ről 0.31 m-re csökkent, a játékosonkénti simítás utáni pozícióé 0.58 m-ről 0.49 m-re (EVALUACIO.md 3.). A `court_projection.py` ugyanezt a talppontot használja.
   - A 3DB saját mélységbecslése (`pred_cam_t` z, a test látszó méretéből számolva) **nincs használva**. Az képenkénti és pontatlan. A homográfia viszont mindenkit ugyanarra a méteres padlóra köt.
3. **Dőléskorrekció:**
   - A probléma: a pályára forgatott 3DB-testek szisztematikusan dőlnek, a `teszt_video_5mp`-n átlagosan 13.6°-kal, mind ugyanarra.
   - Az ok: a 3DB a kamerához képest „egyenesebbnek” becsli az embereket, mint amit a pályageometria mond. Ez az egyképes testrekonstrukciós modellek ismert torzítása.
     - Kamera-koordinátákban a testek átlagos „fel” iránya (−0.08, −0.93, −0.36), a vonalakból számolt padlónormális viszont (−0.01, −0.82, −0.57).
     - A K pontosítása (a homográfiákból becsült f = 1384 px) is csak 11°-ra csökkentené az eltérést, tehát nem a fókusz a fő ok.
   - A javítás:
     - frame-enként a személyek testtengelyének (láb → csípő) **mediánját** állítom függőlegesbe egy minimális forgatással; a medián a kispadon ülők miatt kell;
     - a forgatást időben Gauss-szűrővel simítom (σ = 8 frame), és mindenkit a saját talppontja körül forgatok el.
   - Az eredmény: a szisztematikus dőlés eltűnik, az egyéni testtartás (kitörés, ugrás) megmarad. A korrekció átlagosan 10.6° (`5mp`), illetve 11.9° (`mozgo`).
   - A korrekció után a testtengely és a padlónormális közti szög mediánja 10–11°. Ez már az egyéni testtartást tükrözi: futás, terpesz, előredőlés.
   - Kikapcsolható: `--no_tilt_correction`.

### 3.3 Renderelés

- pyrender, OSMesa-val, a `sam_3d_body` env-ben, ugyanúgy, mint a `run_video.sh`.
- A padló a pályadiagram textúrája, 5 m-es margóval. A mesh-ek track-ID szerinti színezést kapnak, ugyanazokkal a színekkel, mint a bal panelen és a WHAM videóin (`tools/id_colors.py`).
- **Elrendezés:** bal oldalon a 3DB mesh-overlay a kameraképen (a `run_video.py` meglévő `_overlay.mp4`-éből), jobb oldalon a pályasík a 3D alakokkal. Kimeneti felbontás 2560×720.
- **Virtuális kamera** (`--view`):
  - `oblique` (alapérték): a teljes pálya, a valódi kamera oldaláról, magasból.
  - `right_half`: közeli nézet a pálya x = 20–40 m-es feléről, demóhoz. Csak a `teszt_video_5mp`-hez készült el, mert ott ezen a félpályán folyik a játék.
  - `top`: felülnézet.
- A virtuális kamera szándékosan messze van, szűk látószöggel (27°). Egy közeli, meredek kamera képén a kép széle felé eső, egyenesen álló emberek kifelé dőlnek (perspektíva), és ez pózhibának tűnik.

### 3.4 Játékosonkénti simítás és láb-rögzítés (`court_track_smoothing.py`)

A homográfia simítása után is maradt rezgés, főleg a kapuson és a pálya hátsó részén.

**Mérés** (`teszt_video_5mp`): egy játékos frame-enkénti pályaelmozdulásából a homográfia csak 0.01–0.05 cm-t okoz. A többi abból jön, hogy a 3DB képkockánként külön becsli a 2D lábpontokat, és ezek 1–4 px-t ugrálnak.

**Miért rosszabb hátul:** a perspektíva miatt a kapunál 1 px a pályán 3–4.5 cm, a kamera előtt csak 0.8 cm. A hátsó játékosok ráadásul kisebbek a képen (80–100 px a 140–150 px helyett), ezért pontatlanabb rajtuk a becslés.

Megoldás, track ID szerint (a SAM2-trackekből), a renderelésen belül:

1. **Lábanként** (bal: nagylábujj, kislábujj, sarok; jobb: ugyanezek) külön kiszámolom a 2D pont pályapozícióját a simított homográfiával.
2. **Kalman-szűrő + RTS-simító** lábanként.
   - Mozgásmodell: egyenletes sebesség, gyorsulászaj σ = 8 m/s².
   - Offline fut, előre-hátra, így nincs késleltetés.
   - A mérési zaj az adott helyen egy pixelnek megfelelő méter × 1.5 px. **A hátsó játékosokban tehát kevésbé bízik**, és erősebben simít.
3. **Talajkontaktus.** Egy láb a padlón áll, ha:
   - a simított sebessége < 0.6 m/s, és
   - nincs 5 cm-nél magasabban a másik lábnál (a 3D kulcspontok alapján).

   Az 1 frame-es réseket összevonom, a 4 frame-nél rövidebb kontaktusokat eldobom.
4. **Láb-rögzítés.** Kontaktus alatt a láb pályapozíciója rögzül az adott szakasz nyers mérései mediánjára, a szakasz két szélén 3 frame-es koszinuszos átmenettel.
5. **A mesh eltolása.**
   - A két láb súlyozott átlagát illesztem a célpontjukra, a padlón álló lábat 10-szeres súllyal. Így a talajon álló láb gyakorlatilag nem csúszik.
   - A súlyok időben simítottak (σ = 2 frame). Az első változatban kemény váltás volt, és a mesh egy lépésnyit ugrott, amikor a súly átkerült a másik lábra: a kapusnál a rezgés 5 cm-ről 11 cm-re *nőtt*.
6. **Testtartás.** A pályakoordinátákba forgatott mesh-csúcsokat és 3D kulcspontokat track-enként Gauss-szűrővel simítom időben (σ = 1.5 frame).
7. **A track-ek kezelése.** A 10 frame-nél hosszabb kimaradásnál a track-et szétvágom. A rövidebb kimaradásoknál a testtartás interpolálódik, a pozíciót a Kalman-előrejelzés adja.

**Eredmény** (a ténylegesen renderelt mesh-eltoláson; csak a képen teljes alakban látszó játékosok, mert a kép felső szélén levágott, pár pixeles „szeletek” lábát a 3DB kitalálja, és méterekkel ugrálnak):

| | Frame-enkénti rezgés (2. diff.), medián | p90 | p99 | Eltérés a nyerstől, medián / p95 |
|---|---|---|---|---|
| `5mp` | 3.1 → **0.6 cm** | 11.0 → 1.8 cm | 28 → 4 cm | 3.8 / 11 cm |
| `mozgo` | 8.1 → **1.1 cm** | 34.0 → 2.8 cm | 80 → 6 cm | 6.5 / 23 cm |

Egyes játékosok a `5mp` videón:

| Játékos | Rezgés: nyers → simított |
|---|---|
| kapus (#17) | 8.1 → 1.1 cm |
| #6, hátul | 11.9 → 1.4 cm |
| #10 | 9.1 → 1.4 cm |
| #1, elöl | 3.3 → 0.7 cm |

Az egyik láb a személy-frame-ek 69%-ában (`5mp`), illetve 34%-ában (`mozgo`) van rögzítve a padlón.

Kikapcsolható: `--no_track_smoothing`. A testtartás-simítás erőssége: `--pose_sigma 1.5`.

**Mi nem simítódik:**
- A testalkatot és a méretet nem átlagolom track-szinten, mert ehhez az MHR testmodellt újra kellene futtatni a paraméterekből. A csúcs-szintű simítás a méret-ugrálást is csillapítja.
- A gyors, valódi mozdulatokból (ugrás, kitörés) a σ = 1.5 frame-es pózsimítás keveset vesz el.

---

## 4. Kimenetek

Hely: `~/Sam3DBody/sam-3d-body/output/court/`

| Fájl | Tartalom |
|---|---|
| `<név>_court_H.npz` | **nyers** homográfiák (kép px → pálya m): `H` [T,3,3] (NaN, ha nincs illesztés), `stale`, `inlier_ratio`. Cache: újrafuttatáskor nem számolódik újra (`--recompute`). |
| `<név>_court_motion.npy` | a padló képi mozgása szomszédos frame-ek között, [T−1,3,3] (frame t px → frame t+1 px), cache |
| `<név>_court_cam.npz` | `K`, `H_raw`, `H` (**simított**), `valid`, `outlier`, `R` [T,3,3] (pálya → kamera forgatás), `C` [T,3] (kamerapozíció a pályán, m), `r1_r2_ratio`, a kontrollpontok nyers és simított pályapozíciója, valamint a padló textúrája |
| `<név>_court_positions.csv` | frame, person, track_id, x_m, y_m, on_court (a 40×20 m-es pályán belül, 1 m tűréssel), homography_stale |
| `<név>_court.mp4` | 2D: kamerakép a rávetített (simított) pályavonalakkal, mellette felülnézeti pályadiagram a játékosokkal |
| `<név>_court3d.mp4` | 3D: mesh-overlay a kameraképen és 3D pályasík (`_right_half`: közeli nézet) |
| `<név>_court_meshes.pkl` | frame-enként és személyenként `track_id`, `R`, `t`, `court_xy`, `tilt_deg` (simítás nélküli elhelyezés), valamint `t_smoothed`, `court_xy_smoothed`, `foot_contact` (bal, jobb) a játékosonkénti simításból; továbbá `tilt_correction_rotvec`, `camera_R`, `camera_C`, `up` |
| `<név>_court3d_nosmooth.mp4` (és `_right_half_nosmooth`) | ugyanaz a 3D nézet játékosonkénti simítás és láb-rögzítés nélkül (`--no_track_smoothing`), összehasonlításhoz |
| `<név>_court_positions_smoothed.csv` | frame, person, track_id, x_m, y_m (simított, láb-rögzített pozíció), contact_left, contact_right |
| `mhr_faces.npy` | az MHR mesh háromszögei (a 3DB checkpointjából kiolvasva, cache) |

Egy személy mesh-e a pálya koordinátáiban:

```python
import pickle, numpy as np
res = pickle.load(open("output/videos_sam2/teszt_video_5mp_results.pkl", "rb"))
pl  = pickle.load(open("output/court/teszt_video_5mp_court_meshes.pkl", "rb"))
t, i = 80, 0
p, q = res["frames"][t][i], pl["frames"][t][i]          # azonos sorrend
verts_court = p["pred_vertices"] @ q["R"].T + q["t"]   # méter, a padló z = 0, a "fel" irány pl["up"]
```

---

## 5. Futtatás

```bash
cd ~/Sam3DBody/sam-3d-body
# 0. (meglévő) 3DB + SAM2 track-ek -> output/videos_sam2/<név>_results.pkl, _overlay.mp4
# 1-3. homográfia, simítás, 2D vetítés (handball env)
./court_projection.sh --videos ../teszt_video_5mp.mp4 ../teszt_video_mozgo.mp4
#     opciók: --window_sigma 80 (0 = nincs összekötés)  --motion_sigma_px 20  --smooth_sigma 4
#             --raw_homography  --no_render  --recompute
# 4. 3D a pályasíkon (sam_3d_body env)
./court_mesh_render.sh --videos ../teszt_video_5mp.mp4 ../teszt_video_mozgo.mp4
./court_mesh_render.sh --videos ../teszt_video_5mp.mp4 --view right_half
#     opciók: --view oblique|right_half|top  --no_tilt_correction  --tilt_sigma 8  --max_frames N
#             --no_track_smoothing  --pose_sigma 1.5
# Validálás ground truth-szal (tatabányai videó):
./court_projection.sh --videos /data/hungarian_vids/tatabanya_teszt/test_video.mp4 \
    --output_folder ~/handball_test_runs/smoothing_eval --homography_only
PYTHONPATH=. ~/miniconda3/envs/handball/bin/python court_smoothing_eval.py \
    --homographies ~/handball_test_runs/smoothing_eval/test_video_court_H.npz
```

**Futásidők** (1920×1080):

| Lépés | Idő |
|---|---|
| homográfia | ~2.5 s/frame (CPU-n a Gauss–Newton illesztés viszi az időt), egyszer kell, utána cache |
| padló képi mozgása | ~0.06 s/frame, egyszer kell, utána cache |
| simítás és 2D vetítés | néhány másodperc |
| 3D renderelés (OSMesa) | ~1.3 s/frame, 15–20 fővel |

**Környezetek:**
- `handball` (új conda env, Python 3.11, torch 2.7.1+cu118, `pip install -e ~/handball_field_registration[field-registration,eval,dev]`). Az OpenCV-t 4.x-re kellett pinelni (`opencv-python(-headless)<5`): az OpenCV 5.0 Kalman-szűrője hibát dob a repó kódjában.
- `sam_3d_body`: változatlan, csak futtatjuk.

---

## 6. Korlátok, ismert problémák

- **Talajkontaktus feltételezése:** a talppontot a padlóra vetítjük, így egy ugró játékos is a padlón áll, és a pozíciója a kamera irányában kissé elcsúszik. A dobó- és ugrómozdulatoknál ezt érdemes figyelembe venni.
- **Más csarnok:** a vonalmodell a két Sam3DBody-videón szemre pontosan illeszt, de itt nincs ground truth. A pontosság a tatabányai mérésből becsülhető: ~0.1 m a homográfiából, ~0.3 m a teljes pipeline-ban.
- **Ülő és nem játékos emberek:** a kispadon ülők is megjelennek a pályadiagramon a pálya szélén. Az `on_court` oszloppal szűrhetők.
- **ID-cserék:** a játékosonkénti simítás (3.4) a SAM2 track ID-kre épül. Ha egy ID két ember között cserélődik, a simítás a két pálya között átmenetet húz. Ez a tracking hibája, a simítás nem javítja.
- **A kép szélén levágott emberek** (a kispadon ülők vagy nézők, akiknek csak a feje látszik): a 3DB kitalálja a lábukat, ezért méterekkel ugrálnak. A simítás csillapítja, de a pozíciójuk nem megbízható. Az `on_court` szűrő vagy egy minimális box-magasság kiszűri őket.
- **Gyors pásztázás:** ott a mozgás szerinti súly miatt az összekötés ablaka rövid, így a lebegés-csökkentés is gyengébb, mint álló kameránál.
- **Dőléskorrekció:** frame-enként legalább 3 ember kell hozzá. Ha kevesebb van, a szomszédos frame-ek korrekciójából interpolálódik.
- **A `mixed` tanítóforrás** tartalmát nem lehetett ellenőrizni (lásd 1.1).

---

## 7. Fájlok

Új fájlok a `~/Sam3DBody/sam-3d-body/` alatt (a `run_video.py`-hoz és a `sam_3d_body` env-hez nem nyúltam):
- `court_projection.py`, `court_projection.sh`: homográfia, simítás és 2D vetítés.
- `court_smoothing.py`: a padló képi mozgása, az összekötés, a simítás és a kamerapóz-felbontás.
- `court_smoothing_eval.py`: validálás a tatabányai ground truth-szal.
- `court_mesh_render.py`, `court_mesh_render.sh`: 3D a pályasíkon.
- `court_track_smoothing.py`: játékosonkénti Kalman/RTS-simítás, láb-rögzítés, pózsimítás.

Máshol:
- `~/handball_field_registration/src/handball/field_registration/line_registration.py`: a `_court_in_front` javítás (1.2).
- `~/miniconda3/envs/handball`: új conda env.

Takarítás, ha már nem kell:
- `rm -rf ~/handball_test_runs`: a módszer-összehasonlítás és a simítás-validálás kimenetei. A `smoothing_eval` homográfiáit csak a validáláshoz használtuk.
- `rm ~/handball_field_registration/yolo11*.pt`: két automatikusan letöltött alap YOLO-súly.
