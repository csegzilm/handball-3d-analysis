# Pontosság-értékelés – SAM 3D Body pipeline a tatabányai videón

Állapot: 2026-10-29. A meglévő kimeneteket mértem, semmit nem futtattam újra (SAM2-trackek, 3DB `results.pkl`, pályavetítés, csapatbontás, labdakövetés).

## Ground truth és módszer

**GT** (`/data/hungarian_vids/tatabanya_teszt`, 415 frame, 1280×720, 30 fps, pásztázó kamera):
- `coco_trimmed.json`: CVAT-boxok tartós `track_id`-vel. 18 játékos (a 2 kapust is beleértve), 2 bíró, 1 labda; 6086 személybox, 352 labdabox.
- `pipeline_eval/ground_truth.json`: a GT-személyek pályapozíciója méterben, frame-enként.
- `pipeline_eval/foot_point_clicks.json`: 80 kézzel kattintott talppont (normal / occluded / jump / diving).
- **Póz-GT nincs** (sem 2D, sem 3D kulcspont). A 3DB-t ezért csak közvetett mérőszámokkal értékelem.

**Párosítás:** box-IoU ≥ 0,5 (MOTChallenge-szabvány), motmetrics. A HOTA a TrackEval algoritmusa szerint számolódik (saját implementáció, mert TrackEval nincs telepítve). Minden további rész (3DB, pálya, csapat) a motmetrics által párosított (GT, pred) párokon számol, így a számok konzisztensek a switch- és IDF1-értékekkel.

**Nem annotált emberek** (pad, stáb, cserék): a GT csak a pályán lévőket tartalmazza, a tracker viszont 46 ID-t ad. Azt a predikciót, amelyik egyetlen GT-boxhoz sem párosul **és** a pályán kívül áll, figyelmen kívül hagyom. A pályán kívüliség szabálya ugyanaz, mint a `team_classify.py`-ban: oldalvonalon túl > 0,2 m, gólvonalon túl > 1 m, trackenként 1 s-os mozgó mediánnal. Így 10 420 predikcióból 4101 esik ki. A szűretlen számokat is megadom.

**Script:** `sam-3d-body/pipeline_eval.py` (`handball` env, a `sam-3d-body` mappából futtatva):
```
~/miniconda3/envs/handball/bin/python pipeline_eval.py --name tatabanya            # IoU 0.5
~/miniconda3/envs/handball/bin/python pipeline_eval.py --iou 0.3 --output_folder <dir>
```
**Kimenetek:** `sam-3d-body/output/eval/tatabanya_eval*`. A json-ban van minden szám; a csv-kben a GT-trackenkénti tábla és az ID switch-lista; a png/jpg-k idővonalat, switch-kivágásokat, csapatlapot és a pályahiba CDF-ét mutatják.

---

## 1. Tracking (SAM2)

| | pályán kívüli ignorálva, IoU 0,5 | ugyanez, IoU 0,3 | szűretlen, IoU 0,5 |
|---|---|---|---|
| Recall | 0,941 | 0,985 | 0,941 |
| Precision | 0,906 | 0,948 | 0,550 |
| **MOTA** | **0,843** | 0,931 | 0,169 |
| **IDF1** | **0,910** | 0,954 | 0,684 |
| **HOTA** (DetA / AssA) | **0,669** (0,661 / 0,677) | 0,669 | 0,516 |
| HOTA α=0,5-nél | 0,861 | | 0,662 |
| **ID switch** | **5** | 3 | 5 |
| Fragmentáció | 113 | 13 | 113 |
| FP / FN | 592 / 359 | 326 / 91 | 4693 / 359 |
| Mostly tracked / partially / lost | 19 / 1 / 0 (20 GT-személy) | | |
| MOTP (átlagos IoU) | 0,755 | | |

### Az ID switchek egyenként (szemmel ellenőrizve)

Lásd: `tatabanya_eval_timeline.png`, `tatabanya_eval_id_switches.csv`, `tatabanya_eval_swap_25_41.jpg`, `tatabanya_eval_switch_27_gt_box.jpg`.

| frame | GT | ID | mi történt | valódi hiba? |
|---|---|---|---|---|
| 50 | 25 és 41 | 6 ↔ 9 | Egy fehér és egy sötét játékos a 9 m-es vonalnál egymás mögé kerül (42–50. frame), és a két SAM2-ID helyet cserél. A videó hátralévő részében mindkettő a másik emberen marad. | **igen**, ez az egyetlen valódi csere (2 switchnek számít) |
| 162, 168 | 27 | 13 → 9 → 13 | A GT box ezeken a frame-eken túl széles, a mellette futó fehér játékost is lefedi. A 13-as ID végig a sötét játékoson marad. | **nem**, a GT-box pontatlansága; IoU 0,3-nál eltűnik |
| 412 | 41 | 6 → 43 | A játékos a 190. frame körül kimegy a képből, és a 412. frame-en jön vissza: új ID-t kap. | re-ID hiánya, nem csere |

**Összegezve:** 14 s alatt **1 valódi ID-csere** történt (takarásban), és 1 visszatérő játékos kapott új ID-t. Minden más GT-személyt végig egyetlen ID követ (19/20 mostly tracked).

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
| **3DB 6 talppont-átlag + simított H** (= `court_positions.csv`) | **0,575** | 0,633 | 1,16 | 38% | 9,0% | 10,5 cm |
| 3DB + játékosonkénti simítás (= `court_positions_smoothed.csv`) | 0,576 | 0,630 | 1,14 | 37% | 8,6% | **1,1 cm** |
| **3DB legalsó talp-kulcspont + simított H** (új, csak mérve) | **0,315** | 0,386 | 0,93 | 78% | 4,3% | 11,4 cm |
| *(GT pozíció jitterje)* | | | | | | *10,4 cm* |

Ábra: `tatabanya_eval_court_cdf.png`.

**A legfontosabb eredmény:** a jelenlegi 3DB-pozíció hibájának nagy része **szisztematikus torzítás**.
- A 6 talp-kulcspont átlaga a képen ~7,7 px-szel (p10–p90: 2,6–15 px) a box alja fölött van. A pályán ez átlagosan **0,52 m-es eltolás** a kamerától távolodó irányba (y: −0,52 m, x: −0,06 m).
- Ha ezt a torzítást kivonjuk, a hiba mediánja 0,29 m lesz.
- A legalsó talp-kulcspont egyszerű cseréje 0,575 m-ről **0,315 m-re** viszi le a mediánt, és ugyanez a jelölt a legjobb a kézi kattintásokhoz képest is (2.2).
- A tracker box a GT-definíció miatt még jobbnak látszik (0,225 m), de a kattintásokhoz mérve a legalsó 3DB-kulcspont a pontosabb.
- A játékosonkénti simítás a jittert 10,5 cm-ről 1,1 cm-re csökkenti, a torzításon viszont nem segít.
- A homográfia a hiba kis része (0,1 m), a nyers és a simított H között alig van különbség.

---

## 4. Csapatbontás

A csapatcímkék szemmel ellenőrizve (`tatabanya_eval_teams.jpg`): team0 = fehér, team1 = sötétkék.
- **A trackenkénti többségi címke 20/20 GT-személynél helyes:** 8 fehér, 8 sötét, 2 kapus (zöld, piros mez) gk-ként, a 2 sárga bíró `other`.
- **Frame-szinten 97,2% helyes** (5727-ből 160 hibás frame). A hibák forrása:
  - a 25↔41 ID-csere (1. rész): a cserélt ID a másik ember csapatát viszi, 47 + 42 frame;
  - pályán lévő, de az oldalvonalhoz közeli játékos `sideline` címkét kap: GT 26 (53 frame), GT 30, 37 (6–6), GT 41 (4);
  - GT 27-nél 2 frame (a GT-box hibájából, lásd fent).
- **Gyengeség:** a cserezónában álló, nem annotált emberek (P5 csere, P30 stáb) a pályán töltött frame-eiken `player` címkét kapnak.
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
| Tracking | MOTA 0,84, IDF1 0,91, HOTA 0,67 (IoU 0,5); 1 valódi ID-csere + 1 re-ID hiány 14 s alatt |
| 3DB | a mesh a képen jól illeszkedik (IoU 0,76, a tracker boxánál nem rosszabb); testméret trackenként 4–6%-ot ingadozik, a trackek között alig különbözik |
| Pályapozíció | jelenleg 0,58 m medián, ennek nagy része a talppont-definícióból adódó torzítás; legalsó talp-kulcsponttal 0,32 m |
| Csapat | 20/20 trackcímke helyes, frame-szinten 97,2% |
| Labda | ha talál, ~2 px pontos, de csak a frame-ek ~51%-án talál |

1. **Talppont (legnagyobb nyereség, olcsó):** a `court_projection.py`-ban a 6 talp-kulcspont átlaga helyett a legalsó kulcspontot (vagy a talajon lévő láb pontjait) kell használni. Ez a mérés szerint felére csökkenti a pozícióhibát. A `court_track_smoothing.py` foot-lockingja ugyanerre a talppontra épül, ezért utána újra kell mérni.
2. **ID-csere takarásban:** az egyetlen valódi hiba két ellentétes mezes játékos között történt. Egy csapatcímke- (mezszín-) alapú konzisztencia-ellenőrzés a SAM2-ID-k fölött ezt kiszűrné. A visszatérő játékos új ID-jához re-ID kellene.
3. **Cserezóna:** a 0,2 m-es oldalvonal-szabály nem szűri ki az oldalvonalon álló cseréket és stábtagokat. Ezek a pályán kívüli `sideline` csoportba valók; a `sideline` hibás címkéi (GT 26) ugyanebből a szabályból jönnek.
4. **A GT korlátai:** a GT-pozíció box-alapú (a box alját mérő módszereknek kedvez), a GT-boxok interpoláltak és helyenként lazák (GT 27). A box-IoU-s mérőszámok ezért 1–2 ponttal alábecsülik a trackert, ezért adtam meg az IoU 0,3-as számokat is. Póz-GT nélkül a 3DB pózpontossága (PCK, MPJPE) nem mérhető.
