# Csapatfelismerés a SAM 3D Body pipeline-on

Ez a dokumentum a csapatfelismerést írja le, és összegyűjti, mit tanultunk közben:

- mi lett a végleges megoldás,
- mit próbáltunk ki, és mi nem működött,
- milyen hibák maradtak.

A kiindulópont a roboflow kosárlabdás notebookjának csapatfelismerő része volt (`basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb`). A SAM 3D Body telepítéséről a `SAM3DBody_setup_es_eredmenyek.md`, a pályavetítésről a `PALYA_VETITES.md` szól. Ez a munka a meglévő fájlokat **nem módosítja**, csak olvassa a kimeneteiket.

Röviden:

```
SAM2 trackek (sam-3d-body/tracks/<név>.npz)            ─┐
SAM 3D Body kulcspontok (output/videos_sam2/<név>_results.pkl) ─┼─► team_classify.sh (handball env)
pályapozíciók (output/court/<név>_court_positions.csv)  ─┘         │
                                                                    ├─► <név>_teams.csv          track-enként: csapat, szerep
                                                                    ├─► <név>_teams_frames.csv   frame-enként
                                                                    ├─► <név>_teams.mp4          dobozok a csapat mezszínével
                                                                    ├─► <név>_teams_crops.jpg    minta a klaszterek vágataiból
                                                                    └─► <név>_teams_kits.json    a két csapat mért mezszíne
                                                                          │
results.pkl + a fenti csv/json ──► team_overlay.sh (sam_3d_body env) ──► <név>_teams_overlay.mp4  mesh-ek csapatszínnel (~1.5 s/frame)
```

Futtatás:

```
cd ~/Sam3DBody/sam-3d-body
./team_classify.sh --videos ../teszt_video_5mp.mp4 ../teszt_video_mozgo.mp4
```

Utána az overlay:

```
./team_overlay.sh --videos ../teszt_video_5mp.mp4 ../teszt_video_mozgo.mp4
```

A kimenetek az `output/teams/` mappába kerülnek.

---

## 1. Mit vettünk át a notebookból

A notebook csapatfelismerő része a `sports` csomag `TeamClassifier` osztálya (`sports.common.team`). Felügyelet nélkül tanul, címkézett adat nem kell hozzá:

1. Minden ~30. frame-ről kivágja a játékosokat.
2. A vágatokból SigLIP képkódolóval (`google/siglip-base-patch16-224`) jellemzővektort számol: a patch tokenek átlagát.
3. UMAP-pel 3 dimenzióra csökkenti a jellemzőket.
4. KMeans-szel 2 csoportra bontja őket.

A `sports` csomagot **nem telepítettük**: a lényege kb. 20 sor, ezt a `team_classify.py` közvetlenül tartalmazza.

Ami a notebookból **nem** használható:

- a kosaras RF-DETR detektor és a pálya-kulcspont modell: sportágspecifikusak, és a SAM2 trackek amúgy is megvannak;
- a mezszám-felismerés (SmolVLM2 / ResNet): elvben átvihető, de az egy későbbi lépés.

---

## 2. A végleges megoldás

| Lépés | Megoldás | Miért |
|---|---|---|
| Vágat | **a törzs**, a SAM 3D Body 2D kulcspontjaiból (váll–csípő, 15% / 10% ráhagyással, a dobozra vágva); ha a kulcspontok összeesnek, a doboz felső-középső része | kevesebb padló és szomszéd kerül bele. A notebook a doboz közepét vágja ki. |
| Háttér | nincs kitakarva | a SAM2 maszkok nincsenek elmentve, csak a dobozok (`sam2_track.py`) |
| Kicsinyítés | **24×32 px-re le, majd vissza** az eredeti méretre, csak ezután SigLIP | lásd 3.3 |
| Jellemző | SigLIP, a patch tokenek átlaga, L2-normalizálva | mint a notebookban |
| Fit-halmaz | **minden frame**, a pályán lévők (a kapusokkal együtt) | lásd 3.2 és 3.4 |
| Pályán lévő | oldalvonaltól **legfeljebb 0.1 m-re kint** (2026-11-09-ig 0.2 m, lásd 3.11), gólvonaltól legfeljebb 1 m-re kint. **Frame-enként, csúszó mediánnal** döntünk: a track saját „bent van-e” jelzőinek mediánja egy 1 s-os, középre igazított ablakban. A szerep frame-enként változhat. | lásd 3.2 |
| Klaszterezés | UMAP (3D) + **KMeans k=4** | két csapat, játékvezetők, kapusok/egyéb |
| Melyik a csapat | az a **két klaszter, amelyikben a legtöbb mezőnyjátékos-track** van (többségi szavazás track-enként) | a többi klaszter „other” |
| Track-szint | **többségi szavazás** a track **pályán töltött** frame-jein (ha sosem volt a pályán, az összesen) | egy tracken belül a csapat nem változik |
| Kapus | **pozíció alapján**: kapunként az a track, amelyik a legtöbb frame-et tölti **a kapu előtt 3 m-en belül** (a gólvonal kapufák közötti szakaszától mérve, \|y − 10\| ≤ 2.5 m), ha legalább 5 ilyen frame-je van | lásd 3.5 |
| Kapus csapata | az a csapat, **amelyik azt a kaput védi**: frame-enként, ha az adott félpályán mindkét csapatból legalább 2 játékos van, a kapuhoz átlagosan közelebb álló csapat kap egy szavazatot | a kapus mezének színe nem árul el semmit |

A szerepek a CSV-ben:

- `player`: mezőnyjátékos;
- `goalkeeper`: kapus;
- `other`: nem csapatklaszterben van, vagy messze van minden klaszterközépponttól, jellemzően játékvezető;
- `sideline`: abban a frame-ben a pályán kívül van. A track-táblában (`_teams.csv`) csak az a track `sideline`, amelyik egyszer sem volt a pályán (cserék, edzők, zsűri). Frame-szinten (`_teams_frames.csv`, videó) egy játékos lehet előbb `player`, aztán `sideline`. Az `on_court_frames` oszlop mutatja, hány frame-et töltött bent.

A fontosabb kapcsolók (alapértékek):

- `--n_clusters 4`
- `--embed_size 24 32`
- `--stride 1`
- `--sideline_margin_m 0.1` (2026-11-09-ig 0.2, lásd 3.11), `--goalline_margin_m 1.0`, `--court_window_s 1.0`
- `--gk_goal_dist_m 3.0`, `--gk_max_offcentre_m 2.5`, `--gk_min_frames 5`
- `--other_factor 3.0`
- `--seed 0`

---

## 3. Tanulságok

### 3.1 A notebook eredeti beállítása itt nem működik

Az eredeti beállítás: k=2, minden 30. frame (nálunk 10.), a doboz közepe.

**A hiba:** az első videón a türkiz mezes játékvezető kapott egy egész klasztert, a fehér és a lila csapat pedig **összeolvadt** a másikban.

**A tanulság:** kézilabdában a pályán mindig van legalább 3 „idegen” mez: két játékvezető és a kapusok. k=2-vel ezek elhúzzák a klasztereket. Kell legalább egy külön klaszter a játékvezetőknek, és utólag el kell dönteni, melyik két klaszter a két csapat. Erre jó szabály: az a kettő, amelyikben a legtöbb mezőnyjátékos-track van.

### 3.2 A pályaszéli emberek kiszűrése döntő

**A hiba:**
- A `court_projection.py` `on_court` jelzője 1 m tűrést enged a vonalakon kívül.
- A pad és a zsűriasztal közvetlenül az oldalvonal mögött van, ezért az ott ülők y ≈ −0.4…−1.3 m-rel még „pályán lévőnek” számítottak.
- A második videón így kb. 20 sötét ruhás, nem játékos track került a fitbe. Ezek külön klasztert vittek el, és a játékvezetők a lila csapatba kerültek.

**A szabály (a felhasználó döntése):** aki az oldalvonalon **20 cm-nél kijjebb** van, az egyáltalán nem számít. *2026-11-09 óta 10 cm, a pontosabb talppont miatt (3.11).* A gólvonalnál marad az 1 m-es tűrés, mert ott áll a kapus és a gólvonal-bíró.

**Az első megvalósítás és a hibája:**
- Frame-szintű szűrés: a pályán kívüli vágat nem kerül a fitbe.
- Track-szintű szerep: a track akkor `sideline`, ha a frame-jei több mint felében kint van, vagyis a „bent van-e” jelző **teljes trackre vett** mediánja szerint.
- A második videóban a 20-as (lila) játékos a frame-ek 10–~100 között a pályán halad az oldalvonal mentén (x 37 → 22, y ≈ 0.2–1.0), majd lemegy és leül a padra (y ≈ −0.9…−1.4). A frame-jei 54%-ában kint volt, ezért **végig** `sideline` lett, pedig a pályán kezdett (a felhasználó vette észre).

**A tanulság:** egy track életében a szerep változhat: cserénél le- és felmegy, a kapus kifut, a játékvezető kilép. Ezért a pályán lét nem lehet track-szintű döntés. Hosszabb videón ez még többet számít, mert egy track egyre több különböző szakaszt fog át.

**A végleges megvalósítás:**
- **Csúszó medián:** frame-enként a track saját „bent van-e” jelzőinek mediánja (többsége) egy 1 s-os (`--court_window_s`), középre igazított ablakban. Ez kiszűri a homográfia vonal körüli zaját, de egy valódi le- vagy fellépést kb. 0.5 s késéssel követ. Pozíció nélküli frame bentinek számít.
- **Fit:** csak a pályán lévő frame-ek vágatai mennek bele.
- **Csapat:** a track csapata a pályán töltött frame-jeinek szavazata.
- **Szerep:** frame-enként `sideline`, ha ott kint van, különben a track szerepe. Track-szinten csak az a track `sideline`, amelyik sosem volt bent.
- **Eredmény a második videón:**
  - 20-as: 93 frame lila, utána 107 frame `sideline` ✓;
  - 47-es, türkiz játékvezető, részben a pályán: most `other` ✓, korábban végig `sideline`;
  - 32-es (lila): 94/126 frame-et van bent.

### 3.3 A SigLIP érzékeny a vágat méretére: kicsinyíteni kell

**A megfigyelés:**
- Itt a törzsvágatok csak 15–90 px magasak, a notebook közvetítési felvételein jóval nagyobbak. A SigLIP mindent 224 px-re nagyít.
- A track-átlagolt beágyazások koszinusz-hasonlósága az első videón: lila–lila 0.96–0.99, fehér–fehér 0.97–0.99, de **lila–fehér is 0.93–0.96**. A két csapat tehát elválik, de gyengén.
- A kamerához közeli, nagy és éles vágatú lila 8-as (3-as track) rendszeresen más klaszterbe került, mint a távoli, elmosódott csapattársai. A SigLIP tehát a felbontást/élességet is kódolja, nem csak a mezt.

**A javítás:** minden vágatot 24×32 px-re kicsinyítünk, majd visszanagyítunk. Így közel és távol ugyanannyi részlet marad. Ezzel a 3-as hiba minden beállításban eltűnt (3.6, `sig` → `sigSmall`).

### 3.4 Rövid videón minden frame kell a fithez

A tesztvideók csak 162 és 217 frame-esek. 10-es lépésközzel csak 221/237 vágat jutott a fitre, és az eredmény a beállítástól függően ugrált. A beágyazás úgyis minden vágatra elkészül, a UMAP pedig néhány ezer ponton gyors, ezért az alapértelmezett lépésköz 1. A notebook 30-as lépésköze hosszú videóra való.

### 3.5 A kapust pozíció alapján kell felismerni, nem mez alapján

Három szabályt próbáltunk ki, mire jó lett.

**1. „A frame-jei ≥60%-ában a kaputerületen van”: két hibája volt.**
- *A gólvonal-bírót is kapusnak vette*: első videó 11-es (türkiz, x = 40.6, y = 5.3), második videó 13-as. Ezt egy kiegészítés javította: medián \|y − 10\| ≤ 2.5 m, kapunként egy.
- *A kifutó kapust nem találta meg.* A második videó 12-ese a fehérek fekete mezes kapusa. A videó elején a kapuban áll, egy kidobás után kifut a labdáért (gyors indítás), majd a 89. frame körül kimegy a képből. Csak 8 frame-et tölt a kaputerületen. Mezőnyjátékosnál is van ennél több: második videó 4-es: 18 frame, első videó beálló 10-es: 85 frame. Mivel a 12-es nem lett kapus, a mez alapján a lilákhoz került: 24×32 px-en a fekete mez és a sötétlila nagyon hasonlít.

**2. Klaszter-alapú szabály: nem jó.** Kipróbáltuk azt is, hogy „ha a kapusjelölt olyan nem-csapat klaszterben van, ahol mezőny-track is van, akkor játékvezető”. Ez összeomlott: az első videón egy tévesen besorolt lila játékos (16) a fekete mezes kapussal közös klaszterbe került, így a kapus „játékvezető” lett.

**3. A végleges szabály: a kapu előtti 3 m.** A gólvonal kapufák közötti szakaszától 3 m-en belül, a kapu előtt (\|y − 10\| ≤ 2.5 m) **csak kapusok** fordulnak elő:

| Videó | Frame-ek ebben a sávban (2.5 / 3.0 / 3.5 m-es küszöbbel) |
|---|---|
| 1. videó | 17 (kapus): 162 / 162 / 162 – senki más |
| 2. videó | 38 (kapus): 87 / 87 / 87; 45 (hibás track, háló): 48 / 59 / 66; 12 (kapus): 8 / 8 / 8 – senki más |

A mezőnyjátékosok legfeljebb lövés után érnek földet a kaputerületen, 4–6 m-re. A beálló a 6 m-es vonalon áll, a gólvonal-bíró oldalt. Ezért a kapus kapunként az a track, amelyik a legtöbb frame-et tölti ebben a sávban (legalább 5-öt). Ez a 12-est is megtalálja, és a 45-ös (háló) sem lesz kapus, mert a 38-asnak több frame-je van.

*Korlát:* kapunként egy kapus. Hosszú videón kapuscsere vagy üres kapus (7. mezőnyjátékos) esetén időszakonként kell dönteni. Egy mezőnyjátékos, aki 5 frame-nél tovább áll a kapu előtt (pl. a kapuba beálló mezőnyjátékos), kapusnak számítana.

**3. A kapus mezéből nem derül ki a csapata.** A fehérek kapusa fekete, a liláké piros mezt visel. A csapatot a védett kapu adja (2. fejezet, utolsó sor). Az eredmény mindkét videón egyértelmű: első videó, jobb kapu → fehér, 162:0; második videó, bal → lila 58:0, jobb → fehér 90:0. Ezek a rövid tesztvideókra igazak. Hosszabb felvételen figyelni kell a félidei oldalcserére: akkor időszakonként kell szavazni.

**4. Kódhiba volt.** A „melyik csapat védi a kaput” szavazásba először bekerültek a kapusjelöltek is, „2-es csapatként”. Mivel abból csak egy ember volt, egyetlen frame sem szavazott. Most csak a 0. és 1. csapat mezőnyjátékosai szavaznak.

### 3.6 Jellemzők és beállítások összehasonlítása

**A mérés:**
- Kézzel felírt helyes besorolás a vágatok átnézése alapján:
  - első videó: fehér {4–9}, lila {2, 3, 10, 13, 14, 16}, játékvezető {1, 11}, kapus 17 (fekete);
  - második videó: fehér {4, 5, 8, 10, 11, 16, 34, 50, 51}, lila {1, 2, 3, 7, 9, 29, 32}, játékvezető {6, 13, 47}, kapusok 12 (fekete) és 38 (piros);
  - hibás SAM2-trackek, nem számítanak: 30, 45.
- A cellákban a hibás trackek száma, 3 UMAP/KMeans seedre. `MERGED`: a két csapat egy klaszterbe került.
- A második videón a 12-es és a 38-as kapust itt a csapatához számoltuk. Más mezt viselnek, ezért ez a két hiba **minden** változatban megjelenik, és a végleges megoldásban a kapusszabály kezeli őket. Érdemes tehát a második videó soraiból fejben levonni a [12, 38]-at.

Jellemzők:
- `sig`: a sima SigLIP;
- `sigSmall`: 24×32-re kicsinyítve;
- `+col`: hozzáfűzve a törzs közepének Lab-színkvartilisei (25/50/75%).

`noGK` / `withGK`: a kapusjelöltek kimaradnak / benne vannak a fitben.

| Változat | 1. videó (3 seed) | 2. videó (3 seed) |
|---|---|---|
| sig, noGK, k=3 | 1 \| 1 \| 1 | 4 \| 4 \| 4 |
| sig, noGK, k=4 | 2 \| 2 \| 2 | 6 \| 7 \| 7 |
| sig, withGK, k=3 | MERGED ×3 | 1 \| 5 \| 2 |
| sig, withGK, k=4 | MERGED \| 1 \| MERGED | 2 \| 2 \| 2 |
| sigSmall, noGK, k=3 | 0 \| 1 \| 0 | 4 \| 4 \| 4 |
| sigSmall, noGK, k=4 | 1 \| 1 \| 1 | 8 \| 4 \| 8 |
| sigSmall, withGK, k=3 | MERGED ×3 | 2 \| 2 \| 1 |
| **sigSmall, withGK, k=4** | **1 \| 1 \| 1** | **2 \| 2 \| 2** (= csak a 12, 38) |
| sig+col, noGK, k=3 | 1 \| 4 \| 0 | 4 \| 5 \| 5 |
| sig+col, withGK, k=4 | 1 \| 2 \| 1 | 3 \| 3 \| 3 |
| small+col, noGK, k=3 | 5 \| 0 \| 5 | 4 \| 4 \| 4 |
| small+col, withGK, k=4 | 1 \| 1 \| 1 | 3 \| 3 \| 3 |

**Tanulságok a táblázatból:**

- **A `sigSmall` + kapusokkal + k=4 az egyetlen, amelyik mindkét videón és minden seeden stabil.** Ez lett a végleges beállítás.
- A **színjellemző** (Lab) önmagában is elválasztja a csapatokat (a medián RGB alapján fehér ~(180–215), lila ~(55, 46, 77), türkiz ~(100, 150, 160)). A SigLIP mellé fűzve viszont seedtől függően ugrál, és a távoli fehér 6-ost rendszeresen a játékvezetők közé teszi. Nem javít.
- **Kapusok nélkül, k=3-mal** a második videón a játékvezetők (6, 13, 47) nem kapnak saját klasztert, mert túl kevés a vágatuk, és beolvadnak a lilák közé. A kapusokkal együtt k=4-gyel lesz elég „idegen” minta ahhoz, hogy a játékvezetők és a kapusok külön klaszterbe kerüljenek.
- **k=3 kapusokkal az első videón összeolvasztja a csapatokat.** A k=4 tehát nem finomhangolás, hanem szükséges: két csapat, játékvezetők, kapusok.
- **A UMAP fix seeddel egy szálon fut**: a második videón egy változat több perc. A 48 futás kb. 1 óra volt.

### 3.7 Kisebb tanulságok

- A `handball` env-ben a `transformers` 5.x `AutoProcessor`-a a SigLIP tokenizerét is betöltené, ehhez `sentencepiece` kellene. A képhez elég az `AutoImageProcessor`.
- A SAM 3D Body pkl-je (0.7–1.1 GB) a `handball` env-ben is betölthető (numpy 2.4.6 mindkét env-ben). Csak a 4 törzs-kulcspontot tartjuk meg, a többit eldobjuk.
- A „pályán lévő” szűréshez frame-szintű és track-szintű döntés is kell. Frame-szinten: melyik vágat mehet a fitbe. Track-szinten: ki `sideline`. Az a pad-szomszéd, aki néha átlép a vonalon, így sem kerül a csapatok közé.

### 3.8 Miért hibás a 16-os (első videó)

A 16-os egy lila játékos, aki a teljes videóban egy helyben áll a pálya jobb felső sarkában (x ≈ 39.9, y ≈ 0), a háló mellett, a csarnok sötét sarkában. Három ok együtt viszi rossz helyre:

- **Árnyék (feltételezés, a kiegyenlítés nem igazolta):** a lila mez a sötétben feketébbnek látszik. Ezért a sötét ruhás pad-emberekkel (18, 19) közös klaszterbe kerül, ami nem csapatklaszter, így `other` lesz.
- **Háttér:** mögötte a háló és a fal van, nem a világos parketta, ezért a vágat háttere is eltér a többiekétől. Maszk nélkül ez is belekerül a beágyazásba.
- **Mozdulatlanság:** egy pozícióból, egy megvilágításból 162 szinte azonos vágat van róla, ezért a track-szavazás nem tud átlagolni: 162/162 frame ugyanabba a klaszterbe esik. Egy mozgó játékosnál a jó frame-ek kisimítják a rosszakat.

**Kipróbálva, nem segített: fényesség-kiegyenlítés a SigLIP előtt.** Két változatot próbáltunk ki, mindkettőt a Lab L csatornáján, a színt (a, b) nem módosítva:
- `lmean`: az átlagos fényesség eltolása 128-ra;
- `clahe`: helyi hisztogram-kiegyenlítés, `clipLimit` 2, 2×2 csempe.

Mindkettő, 3 seeddel, mindkét videón **pontosan ugyanazt** adta, mint a kiegyenlítés nélküli változat: első videó 1 hiba [16], második videó 0 hiba. A 16-os mindhárom esetben ugyanabban a klaszterben maradt, a sötét ruhás pad-emberekkel (18, 19). Az árnyék tehát nem a fő ok, inkább a háttér (háló, fal) és a mozdulatlanság. A kapcsolót kivettük a kódból.

Ami még segíthetne, de külön munka:
- háttér-kitakarás SAM2 maszkkal;
- mezszám-felismerés.

A 16-os esetet egyelőre elengedjük.

### 3.9 Semmi sincs a videóra beégetve, de a küszöbök két videón vannak hangolva

A projekt célja, hogy ugyanaz a program egy teljesen másik videón is működjön.

**Videónként, automatikusan számolódik:**
- a csapatok: felügyelet nélküli klaszterezés;
- a mezszín: a klaszter törzsvágatainak medián színe, ezt menti a `_teams_kits.json`;
- melyik klaszter a csapat;
- a kapusok, pozíció alapján;
- a csapatok sorszáma.

A „fehér” vagy „lila” szó sehol nem szerepel a kódban. A kézi besorolás (fehér = {4…9} stb.) csak a kiértékelő szkriptben van, a pipeline nem használja.

**Fix, de nem videóspecifikus:**
- a pálya mérete (40×20 m, 3 m-es kapu, 6 m-es kaputerület): szabvány;
- a felhasználó szabálya (0.1 m / 1 m; eredetileg 0.2 m, lásd 3.11);
- az 1 s-os ablak.

**A két tesztvideón hangolva, ezért kockázatos:**
- k=4;
- a 24×32-es kicsinyítés: függ attól, mekkorák a játékosok a képen;
- a kapu előtti 3 m és a 2.5 m;
- a legalább 5 frame.

Mindkét tesztvideó ugyanabból a csarnokból, ugyanazzal a kamerával, ugyanazzal a két csapattal készült. **Egy harmadik, más csarnokból vagy kamerából származó videón változtatás nélkül le kell futtatni**, és ugyanígy kézzel ellenőrizni. Ez mutatja meg, mennyire általános a megoldás.

### 3.10 A seed

A UMAP és a KMeans véletlenszerűen indul:
- a UMAP véletlen kezdő elrendezésből, közelítő szomszédkereséssel és véletlen pontpárokon lépkedve optimalizál;
- a KMeans véletlen kezdő középpontokból indul. Az `n_init=10` miatt 10 indításból a legjobbat tartja meg.

A `--seed` (alapérték 0) mindkettőt rögzíti, így ugyanazzal az értékkel a futás megismételhető. Egy beállítást csak akkor fogadtunk el, ha **3 seeden** is ugyanazt adta. Ha egy változat egyik seeddel jó, a másikkal rossz, az szerencse, nem javulás.

Fix seeddel a UMAP egy szálon fut, ezért lassú: a második videón egy illesztés több percig tart.

### 3.11 Az oldalvonal-ráhagyás 0.2 m-ről 0.1 m-re (2026-11-09, a felhasználó döntése)

**Előzmény: talppont-javítás.** A pályapozíció eddig a 6 talp-kulcspont (két nagylábujj, két kislábujj, két sarok) képi átlagából jött. Ez a pont a talp fölött van, mert a kulcspontok a talp felett ülnek, és a felemelt láb is beleszámít. A tatabányai kézi talppont-kattintásokhoz mérve 6.8 px-lel túl magasan van, és a pályán kb. 0.5 m-rel a kamerától távolabbra esik (EVALUACIO.md 2.2 és 3.). 2026-11-09 óta a `court_projection.py`, a `court_mesh_render.py` és a `court_track_smoothing.py` a talppontot használja (`court_track_smoothing.sole_point`): a kulcspontok átlagos x-e és a legalsó kulcspont y-ja. A `court_positions.csv` mediánhibája így 0.57 m-ről 0.31 m-re csökkent.

**Amit ez a pályán lévő/kívüli döntéssel csinált.** A 0.2 m-es szabályt a régi, a kamerától elfelé torzított talppontra hangoltuk. Az új talppont mindenkit kb. 0.2–0.25 m-rel a kamera felé tol, és ez a két oldalvonalon ellentétesen hat:
- **Tatabánya:** a pad a kamera felőli oldalon van, így ott javult a döntés. A cserezónában álló P5 (csere) és P30 (stábtag), amelyek eddig a pályán töltött frame-eiken játékosnak számítottak, most `sideline`-ok. A GT 26 eddig 53 frame-en tévesen `sideline` volt, most nem.
- **`teszt_video_mozgo`:** a pad a túloldalon van, így ott romlott a döntés. A pad előtt, a vonalon álló 4 sötét ruhás stábtag és csere (17, 19, 23, 31) eddig `sideline` volt, most 92 frame-en lila játékos lett. Képen ellenőrizve egyik sem játékos.

**A mérés** az új talpponttal, csak a pozíciókból szimulálva (a `team_classify.py` szabálya: frame-enként, 1 s-os mozgó többség):

| oldalvonal-ráhagyás | tatabánya: GT-játékos-frame tévesen kint | tatabánya: P5/P30 frame bent | mozgo: 17/19/23/31 frame bent | 5mp: tévesen kint |
|---|---|---|---|---|
| 0.2 m (régi talppont, összehasonlításnak) | 69 | 251 | 1 | 0 |
| 0.2 m | 21 | 45 | 92 | 0 |
| **0.1 m** | **25** | **0** | **4** | **0** |
| 0.0 m | 59 | 0 | 0 | 0 |
| −0.1 m | 168 | 0 | 0 | 27 |

**A döntés:** az oldalvonal-ráhagyás **0.1 m** (`--sideline_margin_m`, alapérték a `team_classify.py`-ban és a `pipeline_eval.py`-ban). A szabály lényege nem változik: aki a vonalon túl áll, az nem számít. Csak a pontosabb talpponthoz igazítottuk. A gólvonalon az 1 m marad.

**Az eredmény** (teljes `team_classify.py`-futás mindhárom videón, renderekkel):
- **Tatabánya:** frame-szinten **99.6%** (5728-ból 25 hibás frame). Korábban 98.8% volt, a régi talpponttal és 0.2 m-rel. 20/20 trackcímke helyes. A P5 és a P30 végig `sideline`. A maradék 25 frame ugyanaz a típus: a túloldali vonal mellett álló játékos rövid időre `sideline` lesz (GT 22: 3, GT 30: 7, GT 37: 10, GT 41: 5).
- **`teszt_video_mozgo`:** a 17 és a 19 ismét `sideline`. A 23-as 1, a 31-es 2 frame-re még bekerül: a 23-as fehér, a 31-es `other` címkét kap. A 30-as (SAM2-töredék) eddig lila volt, most `other`. Minden valódi játékos, kapus és bíró ugyanaz, mint korábban.
- **`teszt_video_5mp`:** semmi nem változott, a 16-os továbbra is `other` (3.8).

**Kockázat:** a 0.1 m most a talppont pontosságán múlik. Kb. 0.3 m a medián hiba, ami nagyobb, mint maga a ráhagyás. A vonalon pontosan álló ember ezért zajosan kerülhet egyik vagy másik oldalra, ezt csak az 1 s-os mozgó többség simítja. Egy harmadik csarnokban, más kameraállásnál újra ellenőrizni kell.

---

## 4. Eredmény (végleges beállítás)

| | 1. videó (`teszt_video_5mp`, 162 frame) | 2. videó (`teszt_video_mozgo`, 217 frame) |
|---|---|---|
| Fehér csapat | 4, 5, 6, 7, 8, 9 + kapus 17 ✓ | 4, 5, 8, 10, 11, 16, 34, 50, 51 + kapus 12 ✓ |
| Lila csapat | 2, 3, 10, 13, 14 ✓ | 1, 2, 3, 7, 9, 29, 32 + kapus 38 ✓, és a 20-as, amíg a pályán van (utána `sideline`) ✓ |
| Játékvezető (`other`) | 1, 11 ✓ | 6, 13, 47 ✓ |
| **Hibás** | **16**: lila játékos a sarokban → `other` (lásd 3.8) | – |
| Hibás SAM2-track | – | 30 (töredék) → lila, 45 (háló) → `other` |

A csapatok sorszáma (0/1) futásonként felcserélődhet, mert a klaszterek sorrendje a track-számtól függ. A csapatot a mezszín (`kit BGR` a kiírásban) azonosítja, nem a szám.

A második videón minden valódi játékos, kapus és játékvezető helyes. Az első videón egy hiba maradt: a 16-os.

*2026-11-09 (talppont-javítás + 0.1 m, 3.11):* a két videón a csapatok ugyanazok. A második videón a 30-as SAM2-töredék lila helyett `other`, és két stábtag 1–2 frame-re bekerül (23: fehér 1 frame, 31: `other` 2 frame). A harmadik videón (tatabánya) a GT-vel mérve 20/20 trackcímke helyes, frame-szinten 99.6%.

---

## 5. Nyitott kérdések, továbblépés

- **A 12-es eset megoldva** a kapu előtti 3 m-es szabállyal (3.5).
- **A 16-os eset:** a háló előtt mozdulatlanul álló játékos (3.8). A fényesség-kiegyenlítés nem segített, egyelőre elengedjük. Háttér-kitakarás vagy mezszám segíthet.
- **Háttér-kitakarás:** a `sam2_track.py`-t úgy kellene módosítani, hogy a maszkokat is elmentse. Ezzel a parketta és a reklámok színe kimaradna a beágyazásból.
- **Hosszú videó:** félidőnként (oldalcsere) kell a kapus csapatát szavazni. A UMAP-et hosszú videón ritkább lépésközzel érdemes illeszteni.
- **Overlay-renderelés: elkészült** (`team_overlay.py`). A SAM 3D Body mesh-ei csapatszínnel, egy menetben renderelve, hogy a takarás helyes legyen:
  - a csapat színe a videón mért mezszín, a sötét mez kivilágosítva, hogy ne fekete folt legyen;
  - játékvezető vagy bizonytalan: sárga;
  - abban a frame-ben a pályán kívül: **nincs mesh**, csak egy szürke `side` felirat. Először szürke mesh-sel próbáltuk, de a renderer fényezése a sötétszürkét (0.25) is világosszürkévé tette, és összekeverhető volt a fehér mezzel;
  - a bal felső sarokban jelmagyarázat: mért mezszín | mesh-szín.
- **Általánosíthatóság:** le kell futtatni egy harmadik, más csarnokból/kamerából származó videón (3.9).
- **A sima `sports` notebook-beállítás** a rövid, felülről néző, kis vágatos kézilabda-felvételeken **nem** működik. A fenti módosítások nélkül ne használjuk.
