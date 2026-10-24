# Hat 3D emberrekonstrukciós modell összehasonlítása – kiértékelési rendszer

Ez a rendszer hat modellt hasonlít össze kézilabdás videókon:
- **SAM 3D Body**
- **WHAM**
- **GVHMR**
- **NLF**
- **CoMotion**
- **PromptHMR**

A cél, hogy ugyanazokon a videókon, ugyanazokkal a mércékkel mérje őket, és súlyozott pontszámmal rangsorolja őket.

Helye: `~/ModelEval/`. Az automatikus riport: `report/report.md`, a nyers számok: `report/metrics.csv` és `report/metrics.json`.

---

## 1. Az alapprobléma: nincs ground truth

A tesztvideókhoz nincs valódi 3D mérés (motion capture). Ezért a rendszer két szintből áll:

| Szint | Mit mér | Mi kell hozzá | Állapot |
|---|---|---|---|
| **1. Automatikus, referencia-alapú** | lefedettség, 2D illeszkedés, időbeli stabilitás, 3D belső konzisztencia, egyezés, sebesség | semmi, minden futtatható | **kész** (`evaluate.py`) |
| **2. Kézi ground truth** | valódi 2D hiba és **valódi pályapozíció-hiba méterben** | kézi annotáció (néhány frame) és pálya-homográfia | terv (5. fejezet) |

Az 1. szint **relatív** összehasonlítást ad: megmutatja, melyik modell jobb a másiknál. Abszolút pontosságot nem mér. A 2. szint pár órányi kézi munkával abszolút számokat is adna.

---

## 2. Egységes feltételek (hogy a különbség a modellből jöjjön)

- **Ugyanazok a videók:** `teszt_video_5mp` (álló kamera, 162 frame) és `teszt_video_mozgo` (mozgó kamera, 217 frame).
- **Ugyanaz a kamera:** a MoGe-2 fókuszt (1255 px, illetve 1242 px) minden modell megkapja, **kivéve a PromptHMR-t**. Az a saját futásából 660 px-es fókusszal dolgozik (lásd a 6. fejezetet).
- **Ugyanazok az emberek:** a SAM 3D Body, a WHAM, a GVHMR és az NLF ugyanazokat a SAM2-trackeket kapja (`~/WHAM/WHAM/tracks/`). A CoMotion és a PromptHMR a saját trackerét használja, mert az a modell része.
- **Közös formátum** (`make_common.py`): minden modell kimenete frame-enként és emberenként ugyanazt tartalmazza:
  - COCO-17 2D és 3D kulcspontok (kamerakoordináta, méter),
  - a vetített mesh boxa,
  - a személy mesh-sziluettje.

  Az SMPL-alapú modellek kulcspontjai ugyanazzal a regresszorral készülnek. A SAM 3D Body MHR-kulcspontjait név szerint képezzük le COCO-17-re.
- **Ugyanaz az illesztés:** minden modell embereit frame-enként box-átfedéssel (IoU ≥ 0,4, Hungarian) párosítjuk a referencia-emberekhez. A saját ID-jeiket nem használjuk, így a külső és a saját trackinget használó modellek egyenlő elbírálást kapnak.
- **Ugyanazok az emberek a minőségi metrikáknál:** a 2D, a stabilitási és a 3D metrikák csak azokon a referencia-embereken számolódnak, akiket **mind a hat** rangsorolt modell megtalált. A tesztvideókon ez kb. 1450 (frame, ember) pár videónként. Enélkül az a modell, amelyik csak a könnyű (nagy, közeli) embereket találja meg, a minőségben előnyt kapna. A CoMotion így előbb a 3. helyre jött ki, a közös halmazon a 6.-ra. A lefedettség továbbra is minden emberre vonatkozik. Az `evaluate.py --all_people` kapcsolóval a régi, modellenkénti mód is kérhető.

### A referencia (`build_reference.py`)
- **Referencia-emberek:** a SAM2-trackek emberei. Ezek kézzel ellenőrizve is jók, mert álló kamerán szinte mindenkit végig követnek.
- **Referencia-maszk:** minden (frame, ember) párra a SAM2.1-L képes prediktora, a track boxával promptolva.
- **Referencia 2D kulcspontok:** **Keypoint R-CNN** (detectron2, X101-FPN). Szándékosan nem ViTPose: azt a WHAM, a GVHMR és a PromptHMR bemenetként használja, így a ViTPose-hoz mért egyezés nekik kedvezne. A Keypoint R-CNN-t egyik modell sem látja.

  Csak a 0,05-ös pontszám feletti, látható pontokat vesszük figyelembe. Ez a detectron2 saját vizualizációs küszöbe.

---

## 3. Metrikák

### 3.1 Lefedettség
| Metrika | Jelentés | Jobb |
|---|---|---|
| `coverage` | a referencia-emberek hány %-át rekonstruálja a modell (frame-enként, box-illesztéssel) | ↑ |

Kiegészítő adat (nem pontozott): a modell saját személy/frame száma, és az illesztés nélküli emberei (a kispadon ülők, nézők vagy téves detekciók).

### 3.2 2D illeszkedés – mennyire fedi a mesh a képen látható embert
| Metrika | Jelentés | Jobb |
|---|---|---|
| `sil_iou` | a mesh-sziluett és a SAM2-maszk átfedése (IoU), negyed felbontáson | ↑ |
| `pck10`, `pck20` | a modell kulcspontjainak hány %-a esik a Keypoint R-CNN pontjától a box méretének 10%-án, illetve 20%-án belül | ↑ |

A játékosok medián box-magassága csak kb. 110 px, ezért a PCK@0.1 kb. 11 px-es tűrést jelent. Ez szigorú, de jól elkülöníti a modelleket.

A maszk csak az ember **látható** részét fedi, a mesh pedig a teljes testet. Takarásnál emiatt minden modell IoU-ja egyformán csökken, ez az összehasonlítást nem torzítja.

### 3.3 Időbeli stabilitás – mennyire remeg
A metrikák ugyanazon referencia-ember három egymást követő frame-jén, a második differenciából (gyorsulásból) számolódnak:

| Metrika | Jelentés | Jobb |
|---|---|---|
| `acc2d` | 2D kulcspont-gyorsulás a box-magasság %-ában | ↓ |
| `acc3d` | gyökér-relatív 3D ízületgyorsulás (mm/frame²): a **póz** remegése | ↓ |
| `acc_depth` | a gyökér mélységének gyorsulása (mm/frame²): a **távolság** ugrálása | ↓ |

A valódi mozgásnak is van gyorsulása, ezért a nulla nem cél, csak a kisebb jobb. A képenkénti modellek (SAM 3D Body, NLF) itt várhatóan hátrányban vannak a videós modellekkel szemben. Ez valódi különbség, nem mérési hiba.

### 3.4 3D konzisztencia – fizikailag hihető-e a jelenet
A kézilabdában mindenki **ugyanazon a padlón** áll. Ebből ground truth nélkül is lehet mérni a mélységbecslés minőségét:

| Metrika | Jelentés | Jobb |
|---|---|---|
| `ground_med` | frame-enként RANSAC-kal síkot illesztünk az összes ember bokájára, és mérjük a bokák medián távolságát a síktól (cm). Ha a modell jól becsli a mélységet, mindenki bokája egy síkon van | ↓ |
| `ground_inl` | a bokák hány %-a van a síktól 15 cm-en belül. Az ugró játékosok és a lelátón ülők kilógnak, ezért ez robusztus mérőszám | ↑ |
| `stature_ok` | a játékosok becsült testmagasságának (láb + törzs + nyak/fej + 10 cm) hány %-a esik 1,55–2,10 m közé. **Nem pontozott:** a kulcspontokból számolt magasság minden modellnél kb. 20–30 cm-rel kevesebb (hiányzik a talp és a fejtető), a medián 1,52–1,65 m. Így a fix ablak inkább ezt a torzítást méri | (↑) |
| `stature_std` | egy ember becsült magasságának szórása időben (cm). Egy ember nem nőhet és nem zsugorodhat | ↓ |

Kiegészítő adat: a talajsík normálisának frame-enkénti ingadozása fokban. Álló kameránál ennek 0 körül kellene lennie.

### 3.5 Modellek közötti egyezés (nem pontozott)
Páronként a közösen illesztett embereken mért **PA-MPJPE** (Procrustes-illesztés utáni átlagos ízületi távolság, mm). Ebből látszik, mely modellek adnak hasonló pózt, és melyik lóg ki a többi közül. A konszenzus nem feltétlenül igazság, ezért ez a metrika nem kerül a pontszámba.

### 3.6 Tracking (nem pontozott, tájékoztató)
A saját trackerrel dolgozó modelleknél (CoMotion, PromptHMR, WHAM saját trackerrel): **ID-váltás / 100 frame** és **modell-ID / referencia-ember**. A SAM2-trackeket kapó modelleknél ez definíció szerint ~0.

### 3.7 Sebesség
s/frame, renderelés nélkül, a SAM2-trackelés idejével együtt azoknál a modelleknél, amelyek azt használják. Csak azok a modellek kapnak sebességpontot, amelyekhez van mérés (lásd a 6. fejezetet).

---

## 4. Pontozás
1. Minden metrikát **videónként** a hat fő modell között **min–max normálunk**: a legjobb 1, a leggyengébb 0, az irányt figyelembe véve. A sebességet logaritmikus skálán normáljuk.
2. A két videó pontszámát átlagoljuk.
3. A metrikákat **csoportokba** átlagoljuk: Lefedettség, 2D illeszkedés, Időbeli stabilitás, 3D konzisztencia, Sebesség.
4. A csoportokat a `config.json` **súlyaival** átlagoljuk. Ha egy modellnek egy csoportban nincs adata (pl. sebesség), a súlyok a meglévő csoportokra normálódnak.

Alapértelmezett súlyok (játékoselemzési célra):

| Csoport | Súly | Miért |
|---|---|---|
| Lefedettség | 0,15 | minden játékos kell |
| 2D illeszkedés | 0,25 | a póz helyessége a képen |
| Időbeli stabilitás | 0,20 | mozgáselemzéshez sima trajektória kell |
| 3D konzisztencia | 0,30 | pályapozíció és távolságok |
| Sebesség | 0,10 | offline elemzésnél kevésbé fontos |

**A súlyok a te döntésed.** Más célhoz mást érdemes beállítani: valós idejű rendszernél a sebesség, biomechanikai elemzésnél a 2D/3D pontosság számít többet. Átírás után elég az `evaluate.py`-t újrafuttatni.

A min–max normálás relatív: egy kis különbség is 0 és 1 közötti teljes skálát kaphat. Ezért a riport a nyers metrikákat is mutatja, és a döntésnél azokat is érdemes megnézni.

---

## 5. Második szint: kézi ground truth (javasolt bővítés)

### 5.1 2D kulcspontok
- Videónként kb. 10 frame-en minden pályán lévő játékosra 17 COCO-pontot jelölünk (CVAT), ami kb. 300 ember-példány.
- Ebből **valódi PCK és 2D hiba** számolható, az `evaluate.py` referencia-kulcspontjainak cseréjével.

### 5.2 Pályapozíció méterben – a legfontosabb abszolút mérés
- A kézilabdapálya mérete ismert (40×20 m, 6 m-es és 9 m-es vonalak).
- Az álló kamerás videón 4+ pályapontot kell megjelölni, ebből kép → pálya **homográfia** számolható. A homográfia és a K kamera-mátrix együtt megadja a padló síkját kamerakoordinátában.
- Minden játékosnál a kézzel jelölt **talppont** a homográfián át pontos pályapozíciót ad.
- Ezt összevetjük a modell 3D bokapontjával a pályára vetítve: **pozícióhiba méterben**. Ez közvetlenül azt méri, amire egy sportanalitikai rendszernek szüksége van (hol áll a játékos, mekkora távolságot fut).
- Ugyanebből a **valódi talajsík** is ismert, így a 3.4-es talajsík-metrika abszolút változata is számolható: mennyire „lebeg” vagy „süllyed” a játékos.

### 5.3 Tracking ground truth
5–10 másodpercnyi videón kézzel annotált boxok és tartós ID-k kellenek. Ebből a `TrackEval` HOTA- és IDF1-metrikákat számol, például a SAM2-tracker, a CoMotion és a PromptHMR összevetéséhez.

---

## 6. Fontos korlátok

- **PromptHMR: más kamera.** A PromptHMR 896 px magasra kicsinyített képen dolgozik, 660 px-es fókusszal. Ez teljes felbontáson **796 px**, a többiek kb. 1250 px-e helyett, vagyis nagyobb feltételezett látószöget jelent. Az első adapterverzió ezt a skálázást kihagyta, ezért a PromptHMR mesh-ei rossz helyre vetültek. Ezt javítottam (`export_prompthmr.py`, `--full_height`). Emellett a PromptHMR kamerakoordinátás kimenete a hálózat utóoptimalizálás előtti eredménye; az utóoptimalizált póz csak a világkoordinátás kimenetben van. A 2D metrikákat ez nem érinti. A mélységet, a talajsíkot és a testmagasságot viszont érinti: más fókusszal a skála és a mélység is más. Igazságos összevetéshez a PromptHMR-t a közös fókusszal újra kellene futtatni.
- **Sebességmérés:** a CoMotion és a WHAM szabad GPU-n futott, a GVHMR és az NLF egy párhuzamos tanítás mellett, a SAM 3D Body és a PromptHMR inferenciaidejét külön nem mértük. Tiszta összevetéshez szabad GPU-n, ugyanazzal a scripttel kell újramérni.
- **A referencia sem tökéletes:** a SAM2-maszk és a Keypoint R-CNN is téved, főleg a kicsi, távoli embereken. Mivel minden modellt ugyanahhoz mérünk, a relatív sorrendet ez kevésbé torzítja.
- **Két rövid videó:** a különbségek kicsik lehetnek a zajhoz képest. Több és hosszabb videóval megbízhatóbb a rangsor; a rendszer automatikusan bővíthető, csak a `models.py` `VIDEOS` listáját kell bővíteni.
- **Különböző testmodellek:** az MHR (SAM 3D Body) és az SMPL ízületdefiníciói kissé eltérnek. Ez a 3D egyezést és a testmagasságot néhány cm-rel befolyásolhatja.

---

## 7. Futtatás

```bash
cd ~/ModelEval
# 1) referencia (egyszer, videónként; sam_3d_body env)
~/miniconda3/envs/sam_3d_body/bin/python build_reference.py --videos ~/Sam3DBody/teszt_video_5mp.mp4 ~/Sam3DBody/teszt_video_mozgo.mp4
# 2) adapterek a nem WHAM-formátumú kimenetekhez
~/miniconda3/envs/sam_3d_body/bin/python adapters/export_sam3dbody.py --output_folder raw/sam3dbody
~/miniconda3/envs/sam_3d_body/bin/python adapters/export_sam3dbody.py --results_dir ~/Sam3DBody/sam-3d-body/output/videos --output_folder raw/sam3dbody_owndet
~/miniconda3/envs/phmr_pt2.6/bin/python adapters/export_prompthmr.py --output_folder raw/prompthmr
# 3) közös formátum (wham env: pytorch3d a sziluettekhez)
LD_LIBRARY_PATH=~/miniconda3/envs/wham/lib ~/miniconda3/envs/wham/bin/python make_common.py
# 4) metrikák, pontozás, riport
~/miniconda3/envs/sam_3d_body/bin/python evaluate.py      # -> report/report.md, metrics.csv, metrics.json
```

**Új modell vagy variáns felvétele:**
1. Az eredményét WHAM-formátumú pkl-be vagy „vertex npz”-be kell menteni.
2. Fel kell venni a `models.py` `MODELS` szótárába.
3. Le kell futtatni a 3. és a 4. lépést.

A `main=False` variánsok (pl. „WHAM (saját tracker)”) megjelennek a táblázatokban, de nem kerülnek a rangsorba.

---

## 8. Munkanapló – mit csináltam és miért

### 8.1 Előzmények: a hat modell egységes futtatása
| Modell | Hol | Bemenet (emberek) | Kamera | Leírás |
|---|---|---|---|---|
| SAM 3D Body | `~/Sam3DBody/sam-3d-body/output/videos_sam2/` | SAM2-trackek boxai | MoGe-2 | `~/Sam3DBody/SAM3DBody_setup_es_eredmenyek.md` |
| WHAM | `~/WHAM/WHAM/output/videos_sam2/` | SAM2-trackek | MoGe-2 + DPVO | `~/WHAM/WHAM_setup_es_eredmenyek.md` (7. fejezet) |
| GVHMR | `~/GVHMR/GVHMR/output/videos/` | SAM2-trackek (trackenként) | MoGe-2 + SimpleVO | `~/GVHMR/GVHMR_setup_es_eredmenyek.md` |
| NLF | `~/NLF/nlf/output/videos/` | SAM2-trackek boxai | MoGe-2 | `~/NLF/NLF_setup_es_eredmenyek.md` |
| CoMotion | `~/CoMotion/ml-comotion/output/videos/` | saját detektor + tracker | MoGe-2 | `~/CoMotion/CoMotion_setup_es_eredmenyek.md` |
| PromptHMR | `~/PromptHMR/results/` | saját SAM2 tracking | saját (660 px) | (korábbi futás) |

A SAM2-tracker (`~/WHAM/WHAM/sam2_track.py`) azért készült, mert:
- a WHAM saját IoU-trackere a játékosok felét elvesztette;
- a GVHMR demó csak egy embert követ.

Így négy modell pontosan ugyanazokat az embereket kapja, ugyanazokkal az ID-kkal és ID-színekkel.

### 8.2 Az értékelő rendszer felépítése (`~/ModelEval/`)
| Fájl | Env | Feladat |
|---|---|---|
| `models.py` | – | a modellek regisztere: hol van a kimenet, milyen formátumú, rangsorolt-e |
| `build_reference.py` | `sam_3d_body` | referencia: SAM2.1-L maszk minden (frame, track) párra; Keypoint R-CNN kulcspontok box-illesztéssel |
| `adapters/export_sam3dbody.py` | `sam_3d_body` | SAM 3D Body pkl (numpy 2) → vertex npz: MHR70 → COCO-17 név szerint, `pred_cam_t` hozzáadva, MHR face-ek az asset `character_torch.mesh.faces` pufferéből |
| `adapters/export_prompthmr.py` | `phmr_pt2.6` | PromptHMR `smplx_cam` → SMPL-X mesh (a PromptHMR beállításaival) → SMPL (a PromptHMR `smplx2smpl` mátrixával) |
| `make_common.py` | `wham` | minden modell → közös npz: COCO-17 2D/3D, vetített box, negyed felbontású sziluett (pytorch3d) |
| `evaluate.py` | `sam_3d_body` | illesztés, metrikák, pontozás, `report/report.md`, `metrics.csv`, `metrics.json` |
| `config.json` | – | súlyok, sebességadatok és azok megjegyzése |
| `run_rest.sh` | – | a hátralévő lépések SSH-tól független futtatása (`nohup setsid`), napló: `pipeline.log` |

### 8.3 Közben megoldott problémák
- **Keypoint R-CNN pontszámok:** 0,01–0,25 közötti skálán mozognak, nem 0–1 valószínűségként. Ezért a detectron2 saját vizualizációs küszöbét (0,05) vettem át a látható pontokhoz.
- **PromptHMR kézízületek:** a PromptHMR nem becsül kezet, ezért ezek forgatási mátrixai csupa nullák. Ezeket egységmátrixra cseréltem (nyugalmi kéz), különben az axis-angle konverzió hibát dob.
- **NLF:** a vertexeket mm-ben adja, ezt méterre váltottam. A face-ek a WHAM SMPL-másolatából jönnek, mert az `nlf` env-ben nincs chumpy.
- **GVHMR és NLF:** az értékelés a renderelés előtti nyers npz-ből olvas. A renderelés a terhelt gépen nagyon lassú volt (kb. 30 s/frame), az értékeléshez pedig nincs rá szükség.
- **Terhelt gép:** egy másik felhasználó GPU-tanítása (kb. 10 GB GPU, több CPU-mag) miatt minden lassabb volt, és a GVHMR/NLF közös formára hozása egyszer GPU-memóriahiány miatt elszállt. A `run_rest.sh` ezért egymás után futtat mindent.
- **Futás leállítása:** a lassú GVHMR-renderelést le akartam állítani, de az automatikus jogosultság-ellenőrzés ezt nem engedte, ezért fut tovább. A videók a végén elkészülnek, az értékelést ez nem befolyásolja.

### 8.4 Ellenőrzés
- A SAM 3D Body 5mp adatán az `evaluate()` lefutott, és értelmes értékeket adott: 99% lefedettség, 0,665 sziluett-IoU, 91% PCK@0.1, 1,63 m medián testmagasság.
- A SAM2-ID-t használó modelleknél az „ID-váltás” kb. 2,5 / 100 frame. Ez a box-illesztés zajszintje tömegben (két közeli ember boxa felcserélődhet), nem a modell hibája. A saját trackert használó modelleknél ehhez képest kell nézni.

---

## 9. Eredmények (2026-10-14, két tesztvideó)

Teljes riport: `report/report.md`. Alapértelmezett súlyok, a minőségi metrikák a közös embercsoporton:

| # | Modell | Pontszám | Erősség | Gyengeség |
|---|---|---|---|---|
| 1 | **SAM 3D Body** | 0,84 | a legjobb 2D illeszkedés (sziluett-IoU 0,70 / 0,72) és 3D konzisztencia (talajsík 12–14 cm) | képenkénti modell, ezért remeg (mélységgyorsulás kb. 2× a GVHMR-é) |
| 2 | **GVHMR** | 0,78 | majdnem a SAM 3D Body 2D pontossága, és a SAM2-es modellek közül a legsimább mozgás | kissé kisebbnek becsüli az embereket |
| 3 | **WHAM** | 0,61 | stabil | 2D-ben és a talajsík-konzisztenciában gyengébb a GVHMR-nél |
| 4 | **NLF** | 0,54 | kiváló 2D illeszkedés | a legjobban remeg (képenkénti, simítás nélkül) |
| 5 | **PromptHMR** | 0,47 | nagyon sima (utóoptimalizálással) | a leggyengébb 2D illeszkedés; a mozgó kamerán a játékosok felét elveszti (csak az első frame-en kér promptot) |
| 6 | **CoMotion** | 0,44 | messze a leggyorsabb (0,22 s/frame) | a játékosok kb. felét nem találja meg; a 2D illeszkedése is gyenge |

**Tanulságok:**
- **Képenkénti pontosság és időbeli simaság között választani kell.** A SAM 3D Body és az NLF a legpontosabb a képen, de remeg. A videós modellek (GVHMR, WHAM, PromptHMR) simábbak.
- **A legjobb kombináció valószínűleg a SAM 3D Body és a SAM2 tracking, utólagos időbeli simítással,** vagy a GVHMR, ha simaság kell és a legjobb 2D pontosságra nincs szükség.
- **A tracking a modellnél is fontosabb lehet.** Ugyanaz a WHAM a saját trackerével a játékosok 39–49%-át rekonstruálja, a SAM2-trackekkel 90–100%-át.
- **A rangsor a súlyoktól függ.** Ha például a stabilitás súlya nagyobb, a GVHMR kerülhet az élre. A `config.json` átírása után az `evaluate.py` kb. 5 perc alatt újraszámol.
- **Ami még hiányzik:** tiszta sebességmérés minden modellre szabad GPU-n, a PromptHMR újrafuttatása a közös fókusszal, és a kézi ground truth (5. fejezet), ami abszolút, méterben mért pályapozíció-hibát adna.

