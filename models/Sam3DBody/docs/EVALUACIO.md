# Pontosság-értékelés – SAM 3D Body pipeline a tatabányai videón

Állapot: 2026-10-29. A meglévő kimeneteket mértem, semmit nem futtattam újra (SAM2-trackek, 3DB `results.pkl`, pályavetítés, csapatbontás, labdakövetés).

**Frissítés, 2026-11-09:** a 25↔41 ID-csere oka megvan és javítva van a `sam2_track.py`-ban (1. rész, „A 25↔41 csere oka és javítása”). A tatabányai pipeline az új trackekkel újrafutott (3DB, pálya, csapatok; a labdakövetés nem függ a trackektől), és az eval is. A régi kimenetek: `sam-3d-body/output/_before_merged_fix/`. Az alábbi táblákban a régi szám mellett szerepel az új.

**Második frissítés, 2026-11-09:** talppont-javítás (3. rész) és az oldalvonal-ráhagyás 0,2 m → 0,1 m (a felhasználó döntése, CSAPATFELISMERES.md 3.11). Újrafutott a pályavetítés, a 3D + simítás, a csapatbontás és a renderek mindhárom videón, és az eval is. A köztes kimenetek: `output/_before_footfix/` (talppont előtt) és `output/_before_margin01/` (új talppont, 0,2 m).

## Ground truth és módszer

**GT** (`/data/hungarian_vids/tatabanya_teszt`, 415 frame, 1280×720, 30 fps, pásztázó kamera):
- `coco_trimmed.json`: CVAT-boxok tartós `track_id`-vel. 18 játékos (a 2 kapust is beleértve), 2 bíró, 1 labda; 6086 személybox, 352 labdabox.
- `pipeline_eval/ground_truth.json`: a GT-személyek pályapozíciója méterben, frame-enként.
- `pipeline_eval/foot_point_clicks.json`: 80 kézzel kattintott talppont (normal / occluded / jump / diving).
- **Póz-GT nincs** (sem 2D, sem 3D kulcspont). A 3DB-t ezért csak közvetett mérőszámokkal értékelem.

**Párosítás:** box-IoU ≥ 0,5 (MOTChallenge-szabvány), motmetrics. A HOTA a TrackEval algoritmusa szerint számolódik (saját implementáció, mert TrackEval nincs telepítve). Minden további rész (3DB, pálya, csapat) a motmetrics által párosított (GT, pred) párokon számol, így a számok konzisztensek a switch- és IDF1-értékekkel.

**Nem annotált emberek** (pad, stáb, cserék): a GT csak a pályán lévőket tartalmazza, a tracker viszont 46 ID-t ad. Azt a predikciót, amelyik egyetlen GT-boxhoz sem párosul **és** a pályán kívül áll, figyelmen kívül hagyom. A pályán kívüliség szabálya ugyanaz, mint a `team_classify.py`-ban: oldalvonalon túl > 0,2 m (2026-11-09 óta > 0,1 m), gólvonalon túl > 1 m, trackenként 1 s-os mozgó mediánnal. Így 10 420 predikcióból 4101 esik ki. A szűretlen számokat is megadom.

**Script:** `sam-3d-body/pipeline_eval.py` (`handball` env, a `sam-3d-body` mappából futtatva):
```
~/miniconda3/envs/handball/bin/python pipeline_eval.py --name tatabanya            # IoU 0.5 (oldalvonal-ráhagyás 0.1 m, 11-09 óta)
~/miniconda3/envs/handball/bin/python pipeline_eval.py --iou 0.3 --output_folder <dir>
```
**Kimenetek:** `sam-3d-body/output/eval/tatabanya_eval*`. A json-ban van minden szám; a csv-kben a GT-trackenkénti tábla és az ID switch-lista; a png/jpg-k idővonalat, switch-kivágásokat, csapatlapot és a pályahiba CDF-ét mutatják.

---

## 1. Tracking (SAM2)

| | pályán kívüli ignorálva, IoU 0,5 | **ugyanez, javított tracker (11-09)** | ugyanez, IoU 0,3 | szűretlen, IoU 0,5 | szűretlen, javított |
|---|---|---|---|---|---|
| Recall | 0,941 | 0,941 | 0,985 | 0,941 | 0,941 |
| Precision | 0,906 | 0,907 | 0,948 | 0,550 | 0,550 |
| **MOTA** | **0,843** | **0,844** | 0,931 | 0,169 | 0,170 |
| **IDF1** | **0,910** | **0,923** | 0,954 | 0,684 | 0,694 |
| **HOTA** (DetA / AssA) | **0,669** (0,661 / 0,677) | **0,678** (0,663 / 0,693) | 0,669 | 0,516 | 0,522 |
| HOTA α=0,5-nél | 0,861 | 0,876 | | 0,662 | 0,671 |
| **ID switch** | **5** | **1** | 3 | 5 | 1 |
| Fragmentáció | 113 | 112 | 13 | 113 | 112 |
| FP / FN | 592 / 359 | 591 / 358 | 326 / 91 | 4693 / 359 | 4692 / 358 |
| Mostly tracked / partially / lost | 19 / 1 / 0 (20 GT-személy) | | | | |
| MOTP (átlagos IoU) | 0,755 | 0,755 | | | |

Az IoU 0,3-as oszlopot az új trackekkel nem számoltam újra.

**A talppont-javítás és a 0,1 m után** (ugyanaz a tracker): MOTA 0,885, IDF1 0,942, HOTA 0,691, precision 0,944, FP 339, ID switch 1. **Ez nem a tracker javulása.** A pályán kívüli, nem annotált predikciók kiszűrése is a `court_positions.csv`-ből és a ráhagyásból dől el, és most 4353 predikció esik ki 4101 helyett (főleg a cserezónában álló P5 és P30). A tracker összevetéséhez a fenti, azonos szűréssel számolt oszlopok valók.

### Az ID switchek egyenként (szemmel ellenőrizve)

Lásd: `tatabanya_eval_timeline.png`, `tatabanya_eval_id_switches.csv`, `tatabanya_eval_swap_25_41.jpg`, `tatabanya_eval_switch_27_gt_box.jpg`.

| frame | GT | ID | mi történt | valódi hiba? |
|---|---|---|---|---|
| 50 | 25 és 41 | 6 ↔ 9 | Egy fehér és egy sötét játékos a 9 m-es vonalnál egymás mögé kerül (42–50. frame), és a két SAM2-ID helyet cserél. A videó hátralévő részében mindkettő a másik emberen marad. | **igen**, ez az egyetlen valódi csere (2 switchnek számít) |
| 162, 168 | 27 | 13 → 9 → 13 | A GT box ezeken a frame-eken túl széles, a mellette futó fehér játékost is lefedi. A 13-as ID végig a sötét játékoson marad. | **nem**, a GT-box pontatlansága; IoU 0,3-nál eltűnik |
| 412 | 41 | 6 → 43 | A játékos a 190. frame körül kimegy a képből, és a 412. frame-en jön vissza: új ID-t kap. | re-ID hiánya, nem csere |

**Összegezve:** 14 s alatt **1 valódi ID-csere** történt (takarásban), és 1 visszatérő játékos kapott új ID-t. Minden más GT-személyt végig egyetlen ID követ (19/20 mostly tracked).

### A 25↔41 csere oka és javítása (2026-11-09)

A régi trackek, a GT és a ViTDet újrafuttatása a 30., 40. és 50. frame-en:
1. **40. frame (detekciós frame):** a ViTDet a két egymás mögötti játékosra **egyetlen, összevont boxot** ad (`[722, 217, 760, 314]`, 0,79); a 41-esnek nincs külön detekciója. A Hungarian ezt az ID 9-hez (a 41-eshez) párosítja, és a SAM2 ezzel a boxszal kap új promptot. A SAM2 a boxban az elöl álló 25-öst szegmentálja.
2. **41–49. frame:** mindkét ID a 25-ösön van (az ID 6 és 9 boxának IoU-ja 0,6-ról 1,0-ra nő), a 41-est senki nem követi.
3. **50. frame:** a két játékos már külön detekciót kap, de a két track boxa azonos, így a box-IoU-s Hungarian véletlenszerűen dönt: ID 6 → 41-es, ID 9 → 25-ös.

A csere ezért nem javul ki magától. A `sam2_track.py` minden chunk elején `reset_state`-et hív, így a SAM2 memóriája legfeljebb 10 frame-ig ér, a chunkok között csak az átadott maszk viszi az identitást.

**Javítás** (`sam2_track.py`, `merged_detections`, `--merged_cover 0.5`): ha egy detekciós boxba legalább két követett maszk pixeleinek legalább 50%-a esik, a detekciót nem használja (nem promptol vele újra, nem párosítja elveszett trackhez, nem indít vele új ID-t). Az érintett trackek a saját propagált maszkjukkal mennek tovább.
- Tatabánya: 17 eldobott detekció. A régi trackekhez képest csak a csere helyén változott valami: az ID 9 a 40–55. frame-en végig a 41-esen marad (IoU a GT-vel 0,80–0,96). Az ID switch 5 → 1, a megmaradt egy a 412. frame-en visszatérő játékos új ID-ja. A GT 27-es álswitch is eltűnt.
- `teszt_video_5mp` (15 eldobott) és `teszt_video_mozgo` (11 eldobott): az ID-k és a hozzárendelések pontosan ugyanazok, mint korábban (GT nincs, a régi és az új trackek frame-enkénti párosításával ellenőrizve).

### A fragmentáció és az FP-k nagy része nem trackerhiba
- **Fragmentáció (113 → 13):** IoU 0,5-nél a SAM2 maszkjából számolt box gyakran szorosabb vagy lazább, mint a CVAT-ban interpolált GT-box, ezért a párosítás pár frame-re kiesik (szürke rések az idővonalon). Az ID közben nem vész el.
- **FP:** a megmaradt FP-k ~70%-át két predikált track adja (`tatabanya_eval_fp_tracks.jpg`): a **P5 egy fehér mezes cserejátékos**, a **P30 egy kék pólós stábtag**. Mindketten a cserezónában, az oldalvonalon állnak. Valódi emberek, csak nincsenek annotálva, és a 0,2 m-es szabály nem szűri ki őket. A valódi precision tehát magasabb, mint a mért 0,91 / 0,95.
- A **szűretlen** sor (MOTA 0,17) a padon ülők miatt ilyen rossz, nem a pályán lévők követése miatt.

---

## 2. SAM 3D Body (proxy metrikák)

### 2.1 Box-egyezés a GT-boxszal (5725 párosított személy-frame)

| | átlag IoU | medián IoU | IoU ≥ 0,5 | felső él | alsó él |
|---|---|---|---|---|---|
| tracker (SAM2) box | 0,755 | 0,769 | 100% | +2,4% | −2,8% |
| **vetített mesh boxa** | **0,763** | **0,779** | 98,3% | +0,9% | **−5,0%** |
| 3DB 2D kulcspontok boxa | 0,685 | 0,698 | 94,4% | +7,8% | −5,9% |

A felső és alsó él a GT-box magasságához viszonyított medián eltérés; a negatív érték azt jelenti, hogy az él a GT-é fölött van. A mesh legalább annyira jól fedi az embert, mint a tracker boxa, tehát a 3DB nem „úszik el” a képen. A mesh alja viszont szisztematikusan ~5%-kal a GT-box alja fölött van (lásd 3. rész).

### 2.2 Talppont a kézi kattintásokhoz képest (normal tag, 66 kattintás)

| jelölt | medián hiba | medián dy (+ = lejjebb) |
|---|---|---|
| GT box alsó közepe | 10,9 px | +2,9 |
| tracker box alsó közepe | 10,4 px | +0,8 |
| 3DB: a 6 talp-kulcspont átlaga (a `court_projection.py` ezt használja) | 13,6 px | **−6,8** |
| **3DB: legalsó talp-kulcspont** | **10,0 px** | −1,8 |

- 6 kattintásnak nincs párja: azon a frame-en nem volt IoU ≥ 0,5-ös predikció.
- Az 1 „diving” esetben a 3DB talppontja 44 px-re van, mert a vetődő játékos pózát rosszul becsli.
- A 6 kulcspont átlaga túl magasan van, mert a sarok és a lábujjak a talp felett vannak, és a felemelt láb is beleszámít. A legalsó kulcspont jobb, mint bármelyik box-alapú jelölt.

### 2.3 Időbeli stabilitás (2D)
A második differencia átlagos nagysága a box magasságához viszonyítva, 3 egymást követő frame-en:

| | átlag | medián |
|---|---|---|
| 3DB test-kulcspontok | 5,3% | 3,2% |
| 3DB talppont | 4,4% | 2,7% |
| tracker box sarkai | 2,8% | 2,3% |

A valódi mozgás is benne van. A GT-box (~0,1%) nem használható referenciaként, mert a CVAT kulcsframe-ek között lineárisan interpolál.

### 2.4 Testméret-stabilitás (3D csonthosszak, 19 track ≥ 30 frame)

| csont | medián hossz | trackek közti tartomány | trackenkénti CV | szórás |
|---|---|---|---|---|
| comb | 38,8 cm | 37,8–39,9 | 4,0% | 1,6 cm |
| lábszár | 36,8 cm | 35,6–37,9 | 4,4% | 1,6 cm |
| felkar | 25,8 cm | 24,7–26,7 | 4,3% | 1,1 cm |
| alkar | 23,2 cm | 22,2–23,6 | 5,4% | 1,2 cm |
| vállszélesség | 33,3 cm | 31,5–34,4 | 4,9% | 1,6 cm |
| csípőszélesség | 14,9 cm | 14,3–15,9 | 6,0% | 0,9 cm |

- Egy emberen belül frame-ről frame-re a csonthossz 4–6%-ot (1–2 cm-t) ingadozik.
- A trackek között alig van különbség: a 3DB lényegében mindenkinek ugyanazt az átlagos testet adja, a kis (15–90 px-es) emberekből a testalkat nem becsülhető.
- A trackenkénti alak-átlagolás (ami a [PALYA_VETITES.md](PALYA_VETITES.md)-ben nyitott pont) így főleg a remegést csökkentené, egyéni testméretet nem adna.

---

## 3. Pályapozíció (m) – a teljes pipeline

Minden változat ugyanazon az 5725 párosított személy-frame-en számol. A GT-ben a pozíció **a GT-box alsó közepének vetítése** (ellenőrizve: a mi simított H-nkkal 0,09 m-re egyezik ezzel, a kattintásokkal csak 0,34 m-re). Ez a box-alapú változatoknak kedvez.

| talppont + homográfia | medián | átlag | p95 | ≤ 0,5 m | > 1 m | jitter |
|---|---|---|---|---|---|---|
| GT box + simított H (csak a homográfia hibája) | **0,096** | 0,165 | 0,60 | 92% | 0,6% | 0,6 cm |
| tracker box + simított H | 0,225 | 0,302 | 0,82 | 83% | 2,3% | 11,8 cm |
| 3DB 6 talppont-átlag + nyers H | 0,579 | 0,636 | 1,16 | 37% | 9,5% | 12,3 cm |
| 3DB 6 talppont-átlag + simított H (= a régi `court_positions.csv`) | 0,575 | 0,633 | 1,16 | 38% | 9,0% | 10,5 cm |
| 3DB + játékosonkénti simítás (régi talppont) | 0,576 | 0,630 | 1,14 | 37% | 8,6% | **1,1 cm** |
| **3DB legalsó talp-kulcspont + simított H** (= `court_positions.csv` 2026-11-09 óta) | **0,314** | 0,386 | 0,93 | 79% | 4,2% | 11,4 cm |
| **3DB + játékosonkénti simítás, új talppont** (= `court_positions_smoothed.csv` 2026-11-09 óta) | **0,489** | 0,542 | 1,04 | 52% | 6,1% | **1,1 cm** |
| *(GT pozíció jitterje)* | | | | | | *10,4 cm* |

Ábra: `tatabanya_eval_court_cdf.png`.

**A legfontosabb eredmény:** a jelenlegi 3DB-pozíció hibájának nagy része **szisztematikus torzítás**.
- A 6 talp-kulcspont átlaga a képen ~7,7 px-szel (p10–p90: 2,6–15 px) a box alja fölött van. A pályán ez átlagosan **0,52 m-es eltolás** a kamerától távolodó irányba (y: −0,52 m, x: −0,06 m).
- Ha ezt a torzítást kivonjuk, a hiba mediánja 0,29 m lesz.
- A legalsó talp-kulcspont egyszerű cseréje 0,575 m-ről **0,315 m-re** viszi le a mediánt, és ugyanez a jelölt a legjobb a kézi kattintásokhoz képest is (2.2).
- A tracker box a GT-definíció miatt még jobbnak látszik (0,225 m), de a kattintásokhoz mérve a legalsó 3DB-kulcspont a pontosabb.
- A játékosonkénti simítás a jittert 10,5 cm-ről 1,1 cm-re csökkenti, a torzításon viszont nem segít.
- A homográfia a hiba kis része (0,1 m), a nyers és a simított H között alig van különbség.

### A talppont-javítás (2026-11-09)
A `court_projection.py`, a `court_mesh_render.py` és a `court_track_smoothing.py` most a `court_track_smoothing.sole_point`-ot használja: a talp-kulcspontok átlagos x-e és a legalsó kulcspont y-ja. A játékosonkénti simítás ugyanezt lábanként számolja, a láb saját 3 kulcspontjából.
- `court_positions.csv`: 0,575 → **0,314 m** medián.
- `court_positions_smoothed.csv`: 0,576 → **0,489 m** medián, a jitter változatlanul 1,1 cm. **Ez kevesebb, mint amit vártunk.** A simítás a két láb súlyozott átlagát adja (a talajon lévő láb nagyobb súllyal), lábanként a saját legalsó pontjával. Valószínűleg a felemelt láb vagy a lábankénti talppont még húz egy kicsit. Ezt külön meg kell nézni.
- A régi és az új kimenetek: `output/_before_footfix/court/` és `output/court/`.

---

## 4. Csapatbontás

A csapatcímkék szemmel ellenőrizve (`tatabanya_eval_teams.jpg`): team0 = fehér, team1 = sötétkék.
- **A trackenkénti többségi címke 20/20 GT-személynél helyes:** 8 fehér, 8 sötét, 2 kapus (zöld, piros mez) gk-ként, a 2 sárga bíró `other`.
- **Talppont-javítás + 0,1 m-es oldalvonal-ráhagyás után: frame-szinten 99,6%** (5728-ból 25 hibás frame; GT 22: 3, GT 30: 7, GT 37: 10, GT 41: 5, mind a túloldali vonal mellett, rövid `sideline`). A GT 26 53 frame-es hibája eltűnt, a cserezónában álló P5 és P30 végig `sideline`.
- **Frame-szinten 97,2% helyes** (5727-ből 160 hibás frame). **A javított trackerrel 98,8%** (5728-ból 69 hibás frame): a 25↔41 csere 89 hibás frame-je eltűnt, a GT 25 100%-os, a maradék 69 frame mind az oldalvonal-szabályból jön (GT 26: 53, GT 30: 6, GT 37: 6, GT 41: 4). A régi hibák forrása:
  - a 25↔41 ID-csere (1. rész): 47 + 42 frame. Nem a csere *után* hibás, hanem *előtte*: a csapat trackenként, többségi szavazással dől el, és a cserélt ID-k rövidebb, csere előtti szakasza kapta a másik ember csapatát. A frame-szintű klaszterezés ezeken a frame-eken is jó volt (ID 6 az 50. frame előtt 50/50 fehér);
  - pályán lévő, de az oldalvonalhoz közeli játékos `sideline` címkét kap: GT 26 (53 frame), GT 30, 37 (6–6), GT 41 (4);
  - GT 27-nél 2 frame (a GT-box hibájából, lásd fent).
- **Gyengeség (2026-11-09-ig):** a cserezónában álló, nem annotált emberek (P5 csere, P30 stáb) a pályán töltött frame-eiken `player` címkét kaptak. A talppont-javítás óta ez megszűnt.
- A kapusok csapata a védett kapu alapján dől el, ezt a mez alapján nem tudtam ellenőrizni.

---

## 5. Labda

352 frame-en van GT labda, 63 frame-en nincs (kézben, takarva vagy képen kívül).

| | predikált frame | recall @10 px | precision @10 px | recall @40 px | medián hiba (ha van) |
|---|---|---|---|---|---|
| **`ball_track` (det + interp, végleges)** | 287 | **51,1%** | **62,7%** | 56,3% | 1,7 px |
| `ball_track`, csak det | 269 | 50,9% | 66,5% | 55,1% | 1,6 px |
| SAM 3 „handball”, frame-enként legjobb | 208 | 39,5% | 66,8% | 39,8% | 1,4 px |
| SAM 3 „sports ball” | 331 | 34,4% | 36,6% | 34,9% | 172 px |
| SAM 3 „ball” (kép) | 350 | 29,3% | 29,4% | 29,8% | 213 px |
| SAM 3 „ball” (videó) | 363 | 26,4% | 25,6% | 28,7% | 182 px |

- Ha a labdakövetés talál, nagyon pontos (~2 px).
- A frame-ek felén viszont nincs jó találat. A `ball_track` a 63 labda nélküli frame-ből 25-ön mégis ad pozíciót.
- A kimaradások a [LABDA_DETEKCIO.md](LABDA_DETEKCIO.md)-ben leírt esetek: kézben tartott labda, a 255–320. frame közti lövés.
- Az összefűzés a nyers SAM 3-hoz képest jól javít: 26%-ról 51%-ra nő a recall, 26%-ról 63%-ra a precision.

---

## Összegzés és javaslatok

| rész | eredmény |
|---|---|
| Tracking | MOTA 0,84, IDF1 0,91 → **0,92**, HOTA 0,67 → **0,68** (IoU 0,5); az 1 valódi ID-csere javítva (11-09), 1 re-ID hiány maradt |
| 3DB | a mesh a képen jól illeszkedik (IoU 0,76, a tracker boxánál nem rosszabb); testméret trackenként 4–6%-ot ingadozik, a trackek között alig különbözik |
| Pályapozíció | 0,58 m → **0,31 m** medián a talppont-javítással (11-09); simítás után 0,58 → 0,49 m |
| Csapat | 20/20 trackcímke helyes, frame-szinten 97,2% → 98,8% (ID-csere) → **99,6%** (talppont + 0,1 m) |
| Labda | ha talál, ~2 px pontos, de csak a frame-ek ~51%-án talál |

1. **Talppont: kész (2026-11-09).** A `court_positions.csv` hibája felére csökkent (0,31 m). A simított pozíció csak 0,49 m-ig javult, ezt még meg kell vizsgálni (3. rész). A pontosabb talpponthoz az oldalvonal-ráhagyást 0,1 m-re kellett állítani (CSAPATFELISMERES.md 3.11).
2. **ID-csere takarásban: javítva (2026-11-09)**, lásd 1. rész. Az ok egy két emberre adott, összevont detekciós box volt. A visszatérő játékos új ID-jához re-ID kellene. Biztonsági hálónak továbbra is hasznos lehet, ha a csapatcímkét trackenként szakaszonként szavaznánk (ahol a frame-szintű címke tartósan átvált).
3. **Cserezóna: tatabányán megoldva** a talppont-javítással (P5, P30 most `sideline`, GT 26 helyes). A `teszt_video_mozgo`-n a túloldali pad előtti stábtagok 1–2 frame-re még bekerülnek. A vonalon pontosan álló emberek döntése a 0,3 m-es talppont-hiba miatt zajos marad.
4. **A GT korlátai:** a GT-pozíció box-alapú (a box alját mérő módszereknek kedvez), a GT-boxok interpoláltak és helyenként lazák (GT 27). A box-IoU-s mérőszámok ezért 1–2 ponttal alábecsülik a trackert, ezért adtam meg az IoU 0,3-as számokat is. Póz-GT nélkül a 3DB pózpontossága (PCK, MPJPE) nem mérhető.
