# Mezszám-felismerés – melyik játékost látjuk (kutatás, 2026-11-09)

Cél: minden trackhez megmondani a **mezszámot** (csapattal együtt ez a játékos identitása), és ezt felhasználni a
trackek **megtartására / javítására** (összefűzés, csere-detektálás). A detekció, a SAM2-tracking és a SigLIP-es
csapatfelismerés már kész, ez a dokumentum csak az erre épülő mezszám-réteggel foglalkozik.

---

## 1. A Roboflow kosaras notebook mezszám-része (a notebook kódjából ellenőrizve)

| Lépés | Megoldás |
|---|---|
| Szám helye | a finomhangolt RF-DETR detektor külön **`number` osztálya** (10 osztály: ball, number, player, referee, rim…) |
| Kivágás | number-doboz + 10 px padding → **224×224-re átméretezve** |
| Olvasás | finomhangolt **SmolVLM2** (`basketball-jersey-numbers-ocr/3`, Roboflow Inference API-n), prompt: `"Read the number."` |
| Számhoz játékos | IoS (metszet / kisebbik terület) a number-doboz és a SAM2 játékos-maszk között, **IoS ≥ 0,9** |
| Időbeli logika | **minden 5. frame**-en olvas; `ConsecutiveValueTracker(n_consecutive=3)`: egy szám akkor rögzül a trackhez, ha **3-szor egymás után** ugyanaz jön |
| Felhasználás | szám + csapat → névsorból név; **a trackeket nem javítja**, csak kiírja |
| Pontosság (blog) | SmolVLM2 zero-shot 56%, finomhangolva 86%, ResNet-32 osztályozó 93% (≈3,6k NBA-crop, erősen kiegyensúlyozatlan) |
| Korlátok (blog) | távoli játékosnál hibázik; 1–2 fps T4-en; az összes játékosnak látszania kell az első frame-en |

**Értékelés a mi esetünkre:**

- ✔ Jó ötlet és átvehető: tracklet-szintű megerősítés, csapat + szám = identitás, IoS-alapú hozzárendelés.
- ✘ A számdetektor és az OCR **NBA-ra** van tanítva (más betűtípus, trikó, felbontás), és a Roboflow API-hoz kötött.
  Kézilabdára újra kellene tanítani, ehhez nincs kész adatunk.
- ✘ A „3 egymás utáni egyező olvasás” gyenge: nálunk a szám ritkán és rövid ideig olvasható, a 3 egymás utáni
  egyezés sokszor nem jön össze, egy hibás sorozat viszont végleg rögzülhet. Nincs bizonyossági súlyozás, és
  nincs konfliktuskezelés (két track ugyanazzal a számmal).
- ✘ A számot nem használja a trackek javítására, pedig a fő hasznot nekünk ez adná.
- ✘ Külön számdetektor kell hozzá; nekünk **nem kell**, mert a SAM 3D Body kulcspontjaiból (váll, csípő) a hát/mell
  törzs-régió pontosan kivágható (a `team_classify.py` már így vág).

## 2. Ennél jobb megközelítés: Koshkina & Elder (2024, + 2025-ös PhD)

*A General Framework for Jersey Number Recognition in Sports Video* (arXiv 2405.13896):

1. **Olvashatóság-szűrő**: bináris osztályozó (ResNet34), ami eldobja azokat a crop-okat, amelyeken nem látszik szám
   (oldalról, takarásban, elmosódva). Ez a legfontosabb lépés: a frame-ek többségén nincs olvasható szám.
2. **Pózvezérelt torzó-kivágás**: vállak és csípő kulcspontjaiból (náluk ViTPose, nálunk megvan a 3DB-ből).
3. **PARSeq** jelenetszöveg-OCR (finomhangolva), karakterenkénti valószínűséggel.
4. **Tracklet-szintű aggregálás**: valószínűségek összegzése a teljes tracken, nem „N egymás után”.

Hokin 91,4%, SoccerNet-en is erős, és sportágak között általánosít. A teljes kód nyilvános. A Roboflow-féle
megoldásnál jobban illik hozzánk, mert nem kell hozzá számdetektor, kezeli a ritka olvasható pillanatokat, és
valószínűséget ad, amire a trackjavító logika építhet.

Az olvasó modell cserélhető: PARSeq helyett egy nagyobb, általános VLM (pl. Qwen-VL család) zero-shot is kipróbálható.
Hogy kézilabda-crop-on melyik a jobb, azt **mérni kell**, irodalmi szám erre nincs.

## 3. A fő kockázat: felbontás (a mi trackjeinkből mérve)

Az IHF-szabály szerint a hátszám legalább 20 cm, a mellszám legalább 10 cm magas. ~1,85 m-es játékosnál a hátszám
magassága ≈ a doboz magasságának 11%-a:

| Videó | felbontás | doboz-magasság p10 / p50 / p90 / max | hátszám ≈ p50 / p90 / max |
|---|---|---|---|
| tatabanya | 1280×720 | 41 / 68 / 90 / 124 px | **7 / 10 / 13 px** |
| teszt_video_5mp | 1920×1080 | 81 / 109 / 155 / 211 px | 12 / 17 / 23 px |
| teszt_video_mozgo | 1920×1080 | 46 / 107 / 144 / 378 px | 12 / 16 / 41 px |

(`tracks_merged_fix/*.npz`, minden doboz.) A tatabányai videón a számok többsége **7–10 px**, ez a határon van vagy
alatta. Ott csak a kamerához közeli, háttal álló pillanatokból lesz olvasat. A 1080p videókon reálisabb.
Ezért kötelező az olvashatóság-szűrő és a teljes tracken átívelő szavazás, és el kell fogadni, hogy egyes trackek
szám nélkül maradnak („ismeretlen”). Ez nem hiba: a trackjavításhoz is elég, ha a trackek egy része kap biztos számot.

## 4. Javasolt saját pipeline

```
meglévő: SAM2 trackek + SAM 3D Body kulcspontok + csapatcímke
  1. torzó-crop (hát és mell) a kulcspontokból, eredeti felbontásból, minden frame-en
  2. olvashatóság-szűrő (először egyszerű küszöbök: crop-méret, háttal/szemben a 3DB pózból; utána tanult osztályozó)
  3. olvasó: PARSeq vs VLM, mérés alapján választva → számjegy-valószínűségek
  4. track-szintű szavazás, bizonyossággal súlyozva → (szám, bizonyosság), vagy „ismeretlen”
  5. kényszerek: egy csapatban egy szám egyszerre csak egy játékosé
     → időablakonként Hungarian-hozzárendelés szám ↔ track (csapaton belül)
  6. trackjavítás:
     - ÖSSZEFŰZÉS: azonos csapat + azonos szám + időben nem fedő trackek = ugyanaz a játékos
       (+ pályán elérhető távolság a 3D talppontból) → a re-entry új ID-k megszűnnek
     - CSERE-DETEKTÁLÁS: ha egy track olvasatai menet közben stabilan váltanak (pl. 7 → 11),
       ott ID-csere történt → szétvágás, és a két fél a számok szerint újrapárosítva
```

A kimenet egy új oszlop (`jersey`, `jersey_conf`) a track-fájlban. A track-formátum marad, a downstream változatlan.

## 5. Első lépés: megvalósíthatósági mérés

1. **GT**: a tatabányai GT-trackekhez kézzel felvinni a mezszámokat (~20–25 ember, track-szinten, gyors).
2. Torzó-crop-ok kinyerése mindhárom videóból; PARSeq és egy VLM zero-shot.
3. Mérés: frame-szintű pontosság crop-méret szerint (hol a határ px-ben), és **track-szintű** pontosság / lefedettség
   a szavazás után. Ebből kiderül, hogy a tatabányai felbontás elég-e, és melyik olvasó a jobb.
4. Ha az eredmény ígéretes: olvashatóság-osztályozó és finomhangolás saját crop-okon (a zero-shot olvasatokat kézzel
   javítva címkézve, ahogy a Roboflow is csinálta), utána jöhet a trackjavítás (5–6. pont).

---

## 6. Első mérés (2026-11-09): tanítás nélküli VLM-olvasás

Beállítás: minden 3. frame, minden 3DB-ember, törzskivágás a kulcspontokból (váll–csípő + margó), eredeti felbontás,
bicubic felskálázás 224 px magasra, **Qwen3-VL-4B-Instruct** zero-shot (`"…jersey number… digits only, or none"`).
Referencia: a trackek számait kézzel olvastam le a 10 legnagyobb kivágásból (`gt_tracks.json`). Tatabánya: 15 track
biztos számmal, 10 szám nélküli (bíró, stáb), 3 vegyes (ID-csere), 18 ismeretlen (csak szemből/oldalról vagy túl kicsi).
Szkriptek és kimenetek a munkamenet scratchpadjében (`jersey/`): `extract_torso.py`, `vlm_read.py`, `eval_reads.py`.

**Szemmel:** a tatabányai 720p videón már kb. 20–25 px-es törzsmagasságnál (≈8–10 px-es számjegy) sok hátszám olvasható.
15 px alatt nem.

**Kivágásonként (tatabánya, a biztos számú trackek):**

| törzsmagasság | helyes | rossz | nincs olvasat | az olvasatok pontossága |
|---|---|---|---|---|
| 15–20 px | 1% | 30% | 69% | 4% |
| 20–25 px | 24% | 25% | 51% | 49% |
| 25–30 px | 58% | 16% | 26% | 79% |
| 30–40 px | 76% | 9% | 15% | 90% |

A tatabányai törzsek mediánja 24 px, tehát a kivágások kb. fele a használható tartomány alatt van. A modell kicsi vagy
olvashatatlan kivágásnál gyakran „kitalál” egy számot (10, 12, 15), ezért **méretszűrő kell**: csak a ≥25 px-es
kivágások szavaznak.

**Trackenként (≥25 px, ≥3 olvasat, >50% egyezés), tatabánya:** 15 biztos számú trackből **11 helyes, 0 rossz**,
4 szavazat nélkül (2: 12/54 döntetlen, 4/7/31: túl kevés nagy kivágás). Szám nélküli trackek: 8 helyesen üres,
2 hamis szám (stáb: „17”, „10”).

**Trackjavításra már most látszik:**
- a **9-es és a 43-as track egyaránt 29-es** (sötétkék csapat) → a 43-as a visszatérő 29-es, ugyanaz az ember;
- a **8-as track** a 288. frame-től stabilan 34-es, előtte más ember → ID-csere / két személy egy trackben.

**teszt_video_5mp (1080p):** gyengébb, a 30–40 px-es sávban csak 26% az olvasatok pontossága (sok a szemből látszó,
kis mellszám, és a 71-et 11-nek olvassa). Trackenként 6-ból 3 helyes, 1 rossz (71 → 11), 2 szavazat nélkül.
Itt a törzsmagasság mediánja 32 px, nem sokkal nagyobb, mint Tatabányán.

**Sebesség:** ~40 ms/kivágás (A100-20C, batch 32), tatabánya minden 3. frame-je ~2,5 perc.

**Következtetés:** a felbontás nem akadály a közeli, háttal álló játékosoknál, de a zero-shot 4B VLM zajos.
Következő lépések: (1) olvashatóság-szűrő (méret + háttal/szemben + a VLM „none”), (2) bizonyosság a
token-valószínűségből a puszta szöveg helyett, (3) nagyobb VLM vagy PARSeq összevetése, (4) finomhangolás a saját,
kézzel javított kivágásokon, (5) a csapaton belüli egyediség és a trackjavító lépés.

## 7. Összevetés: olvashatóság-szűrő, bizonyosság, nagyobb VLM (2026-11-09)

Új elemek:
- **Olvashatóság-szűrő:** törzsmagasság-küszöb (≥20 / ≥25 px), oldalnézet kizárása (a 3DB vállpontjaiból), a VLM „none” válasza.
- **Bizonyosság:** a generált számjegy-tokenek valószínűségének szorzata (`output_scores`). A szavazás ezzel súlyoz,
  és csak a conf ≥ küszöb olvasatok szavaznak. Track-szavazat: a legnagyobb pontszámú szám, ha pontszám ≥ 2 és >50%.
- **Nagyobb VLM:** Qwen3-VL-8B-Instruct (bf16, 17,4 GB, csak batch 4-gyel fér el a 20 GB-os vGPU-n).
- **PARSeq:** a szkript kész (`parseq_read.py`, külön venv), de nem futott: a jogosultság-ellenőrző letiltotta a
  `torch.hub` távoli kódjának futtatását. A felhasználó döntésére vár.

Oszlopok: *crop* = a biztos számú trackek kivágásainak hány %-a kap elfogadott olvasatot / ezek közül hány % helyes /
hamis olvasatok száma a szám nélküli (bíró, stáb) trackeken. *track* = helyes / rossz / nincs szavazat a biztos számú
trackeken, és hamis szám a szám nélküli trackeken.

| változat | tatabanya: crop lefedettség / pontosság / hamis | tatabanya: track jó / rossz / nincs / hamis | teszt_video_5mp: crop lefedettség / pontosság / hamis | teszt_video_5mp: track jó / rossz / nincs / hamis |
|---|---|---|---|---|
| eddigi: 4B, minden olvasat | 60% / 67% / 97 | **9**/15 / 0 / 6 / 1/10 | 64% / 61% / 35 | **3**/6 / 1 / 2 / 1/5 |
| eddigi: 4B, >=25 px | 38% / 83% / 41 | **11**/15 / 0 / 4 / 2/10 | 64% / 62% / 5 | **3**/6 / 1 / 2 / 0/5 |
| 4B, >=25 px, oldalnézet nélkül | 38% / 84% / 40 | **11**/15 / 0 / 4 / 2/10 | 57% / 67% / 5 | **4**/6 / 1 / 1 / 0/5 |
| 4B, conf>=0.5, súlyozott | 48% / 82% / 25 | **14**/15 / 0 / 1 / 2/10 | 50% / 77% / 6 | **5**/6 / 1 / 0 / 0/5 |
| **4B, conf>=0.8, súlyozott** | 43% / 90% / 11 | **14**/15 / 0 / 1 / 0/10 | 45% / 82% / 3 | **5**/6 / 1 / 0 / 0/5 |
| 4B, >=20 px + conf>=0.8, súlyozott | 42% / 91% / 11 | **14**/15 / 0 / 1 / 0/10 | 45% / 82% / 3 | **5**/6 / 1 / 0 / 0/5 |
| 4B, >=25 px + conf>=0.8, súlyozott | 33% / 95% / 4 | **13**/15 / 0 / 2 / 0/10 | 45% / 82% / 3 | **5**/6 / 1 / 0 / 0/5 |
| 8B, minden olvasat | 55% / 72% / 25 | **10**/15 / 0 / 5 / 0/10 | 64% / 65% / 9 | **4**/6 / 0 / 2 / 1/5 |
| 8B, >=25 px | 37% / 85% / 13 | **11**/15 / 0 / 4 / 1/10 | 64% / 66% / 3 | **5**/6 / 0 / 1 / 0/5 |
| 8B, >=25 px, oldalnézet nélkül | 37% / 86% / 11 | **11**/15 / 0 / 4 / 0/10 | 57% / 71% / 3 | **5**/6 / 0 / 1 / 0/5 |
| 8B, conf>=0.5, súlyozott | 51% / 79% / 17 | **14**/15 / 0 / 1 / 0/10 | 56% / 74% / 3 | **5**/6 / 0 / 1 / 1/5 |
| **8B, conf>=0.8, súlyozott** | 44% / 89% / 10 | **14**/15 / 0 / 1 / 0/10 | 48% / 82% / 2 | **5**/6 / 0 / 1 / 0/5 |
| 8B, >=20 px + conf>=0.8, súlyozott | 43% / 90% / 10 | **14**/15 / 0 / 1 / 0/10 | 48% / 82% / 2 | **5**/6 / 0 / 1 / 0/5 |
| 8B, >=25 px + conf>=0.8, súlyozott | 33% / 94% / 5 | **13**/15 / 0 / 2 / 0/10 | 48% / 82% / 0 | **5**/6 / 0 / 1 / 0/5 |

(A 4B újrafuttatása bizonyosság-méréssel bitre azonos olvasatokat adott, mint az első futás.)

Megmaradt hibák (conf ≥ 0,8):
- tatabánya 7-es track (21-es kapus): mindkét modellnél csak 1–2 biztos olvasat → nincs szavazat. Ez helyes óvatosság.
- 5mp 14-es track (71): a 4B 11-nek olvassa (10,7 vs 7,8 pont) → **az egyetlen rossz track-szám**. A 8B jól olvassa.
- 5mp 13-as track (92): a 8B-nél a „22” és „02” olvasatok miatt nincs meg az 50%-os többség.

**Következtetések:**
1. **A bizonyosság a legnagyobb nyereség:** a 4B-nél 9/15 → 14/15 helyes track, és a szám nélküli trackeken
   0 hamis szám. Lényegében kiváltja a méretszűrőt: a kicsi kivágásokra a modell maga ad alacsony bizonyosságot.
   A méretszűrő a bizonyosság mellé már csak lefedettséget veszít.
2. Az oldalnézet-szűrő alig számít.
3. A **8B nem jobb érdemben**: ugyanaz a track-szint, kevesebb hamis olvasat bizonyosság nélkül. Viszont 5× lassabb
   (99 vs 21 ms/kivágás), és a teljes vGPU-t elfoglalja. Javaslat: **4B + conf ≥ 0,8 súlyozott szavazás**, a 8B
   legfeljebb második véleménynek vitás trackeknél (pl. két jelölt közel azonos pontszámmal).
4. Következő lépés: a csapaton belüli egyediség és a trackjavítás (a 9/43-as azonos szám összefűzése, a 8-as track
   kettévágása), utána finomhangolás, ha a hibák mintázata indokolja.

## 8. Trackjavítás mezszámmal (2026-11-09)

Új fájlok a `sam-3d-body`-ban (meglévő fájlhoz nem nyúltam), mind `handball` env:
- `jersey_read.py` / `.sh`: törzskivágás a 3DB-kulcspontokból + Qwen3-VL-4B + bizonyosság →
  `output/jersey/<name>_jersey_reads.csv`. Bitre ugyanazt adja, mint a 6–7. szakasz scratchpades mérése.
  Kb. 40–60 ms/kivágás a teljes lépéssel együtt (tatabánya 144 s, mozgo 59 s, minden 3. frame).
- `jersey_track_fix.py` / `.sh`: `tracks_jersey/<name>.npz` (átszámozott `track_id` + `orig_track_id`),
  `<name>_jersey.csv` (track → szám, csapat, pontszám, szegmensek), `<name>_fixes.txt` (minden döntés indoklással).

Szabályok (csak conf ≥ 0,8 olvasatokból, bizonyossággal súlyozva):
1. **Vágás:** egy track kettévágása, ha előtte tartósan A, utána tartósan B a szám. Mindkét oldalon kell ≥ 4 pontszám és
   ≥ 60% részarány; a vágás helye a két olvasat közti legnagyobb dobozugrás. **Nem vágunk**, ha A és B csak egy
   számjegyben tér el (11/71, 7/17): ez a 4B-nél tipikus félreolvasás.
2. **Egyediség:** egy csapatban egy szám egyszerre csak egy szegmensé lehet; ütközésnél a gyengébb elveszti a számát.
3. **Összefűzés:** azonos csapat (a `team_classify` frame-enkénti klasztere) + azonos szám, időben nem fedik egymást
   (≤ 5 frame), és a kilépés → visszatérés távolsága a pályán elérhető (8 m/s × szünet + 2 m).

Tanulság közben: a 8-as, 12-es és 19-es tracket korábban tévesen jelöltem „vegyesnek”. A teljes idősor alapján
mind végig egy ember; az idegen olvasatok **takarásból** jöttek (az elé álló játékos számát olvasta a modell).
Ezért vágás csak tartós, mindkét oldalon erős bizonyítékra történhet. A referencia ki van javítva (8 = 34, 19 = 9, 12 = 19).

Eredmények:

| teszt | mit csinált | helyes? |
|---|---|---|
| tatabánya (GT) | 1 összefűzés: 43 → 9 (#29, csapat 0, 66 frame szünet, 0,1 m) | ✔ pont a GT egyetlen megmaradt hibája (GT 41 visszatérése) |
| tatabánya GT-metrikák (a `pipeline_eval.py` saját függvényeivel) | IDF1 0,9422 → 0,9426, HOTA 0,6910 → 0,6913, AssA 0,6935 → 0,6941, ID switch 1 → **0**, „ascend” (új ID egy GT-nek) 1 → **0** | ✔ (kis számszerű javulás: a visszatérés után csak ~3 GT-frame van a pályán) |
| teszt_video_5mp | semmi (a 60%-os küszöb után előbb egy hamis 11 → 71 vágás jött, ezt szüntette meg az egyjegyű eltérés szabálya) | ✔ |
| teszt_video_mozgo | 2 összefűzés: 51 → 5 (#15, 133 frame, 20 m), 50 → 8 (#2, 15 frame, 2,2 m); 1 elutasítva (#0, 8,9 m 6 frame alatt) | ✔ mindkettő szemmel ellenőrizve ugyanaz az ember |
| mesterséges csere (tatabánya, az 1-es és 29-es ID felcserélve a 250. frame-től) | mindkét track vágása **pontosan a 250. frame-nél**, majd helyes összefűzés (10-es → 1, 2-es → 29) | ✔ |

Nyitott kérdések / következő lépések:
- **Takarásszűrő:** az 5mp 10-es trackje (lila játékos) a 2-es számot kapja, mert a fehér 2-es takarja. Ütközés nem
  lett belőle, mert a lilák között nincs 2-es. Javaslat: azok az olvasatok ne szavazzanak, ahol a kivágást egy másik,
  előrébb álló (lejjebb érő) track doboza nagyrészt fedi.
- Az ütközési szabály a valódi adatban még nem sült el, csak a csereteszt köztes lépésében.
- A downstream (3DB pkl, pályapozíciók, csapatok) továbbra is az eredeti ID-kkal van kulcsolva; a `tracks_jersey`
  npz `orig_track_id` oszlopával vezethető át. Új futtatásnál a `tracks_jersey` mehet a `--tracks_dir`-be.
- 11/71-féle tévesztés a track-számban (az 5mp 14-es track száma 11 lett 71 helyett): a trackjavítást nem rontja,
  de a kiírt szám rossz. Egy finomhangolt olvasó segítene.

## 9. Meccskeret (lineup) mint plusz információ (2026-11-10)

Feltevés: minden meccsre ismert a két csapat nevezett kerete (szám, név, kapus-e). Ezt egy videónként megadott
JSON-fájl írja le: `sam-3d-body/lineups/<name>.json` (a tatabányás a két mellékelt PNG-ből, 15 + 16 fő). Ha a fájl
létezik, a `jersey_track_fix.py` automatikusan használja (`--lineup` paraméterrel más fájl is megadható). Ha nincs
ilyen fájl, a működés változatlan: az 5mp és a mozgo kimenete bitre azonos maradt, csak a kapusok csapatoszlopa javult (lásd lent).

Mit csinál a keret:
1. **Klaszter ↔ csapat párosítás automatikusan:** a keret ahhoz a mezklaszterhez kerül, amelynek a biztos olvasatai
   leginkább beleesnek. Tatabányán 472,9 vs 127,8 súly: 0 = Szigetszentmiklós, 1 = Tatabánya. Nincs kézi beállítás.
2. **Szűrés (double check):** egy track csak a saját kerete számaira szavazhat. Kapusnál ez a kapusszámokat jelenti,
   pályán lévő mezőnyjátékosnál a többit, padnál és partvonalnál mindet. A keret nélküli klaszter (kapusmez,
   bíró) a két keret unióját kapja, és ha a szám csak az egyik keretben szerepel, az a csapatot is eldönti
   (pl. a 40-es track kapusmezes klaszterből → Szigetszentmiklós, #99). A kereten kívüli biztos olvasatokat
   naplózza (`NOT IN LINEUP`).
3. **Kizárás:** ha egy pályán lévő játékosnak vagy kapusnak nincs száma, a jelöltjei a keret azon számai, amelyeket
   egy vele egy időben látható csapattárs sem visel. Ha egy marad, megkapja. Ha több marad, az olvasatai újra
   szavaznak, de csak ezek között (≥ 1 súly elég, mert kevés a jelölt). Ha így sincs döntés, legfeljebb 3 jelöltig
   kiírja őket (CSV `candidates`, a renderen „12/65?”).
4. A kimeneti CSV-ben megjelenik az **eredet** (`read` / `exclusion` / `exclusion+read`) és a **név**
   (`jersey_overlay.py --names` a renderre is kiírja).

Közben javított hiba: kapusnál a frame-enkénti mezklaszter nem megbízható, mert a kapusmez külön színű. Tatabánya
kapusa (7-es track) emiatt a szigetszentmiklósi klaszterbe került. Kapusnál ezért a `team_classify` track-szintű
csapata (kapuoldal) számít.

Eredmény Tatabányán (kézi referencia, 18 számozott + 10 szám nélküli track):

| | helyes | rossz | hiányzik | hamis szám szám nélküli tracken | egyéb kiírt szám |
|---|---|---|---|---|---|
| keret nélkül | 17/18 | 0 | 1 (7-es kapus, #21) | 0 | 2 téves (21-es track „6”, 22-es „7”: partvonal, egyik keretben sincs) |
| **kerettel** | **18/18** | 0 | **0** | 0 | **0** |

- A 7-es track a kizárással lett 21-es: Tatabánya kapusszámai 12 és 21. Az egyetlen, 1,0 bizonyosságú „21” olvasat
  így már elég (a 106. frame-en szemmel is 21).
- A 37-es track (Szigetszentmiklós piros kapusa, szám nem látszik): a 99-es ugyanekkor a padon ül, így **„12/65?”**.
- A pályán lévő 4 ismeretlen mezőnyjátékos (6, 11, 13, 16, mind szinte csak szemből) 7, illetve 5 szabad számot kap.
  Ennyi jelöltből nem lehet dönteni. A kizárás akkor ad egyértelmű választ, ha a többi csapattárs száma már ismert.
  Hosszabb videón ez egyre gyakoribb, mert sokkal többen kapnak biztos számot.
- Küszöbvizsgálat: az olvasati bizonyosság alsó határát 0,8-ról 0,5-re csökkentve sem változott semmi. 0,3-nál
  és 1-es fő küszöbnél viszont megjelent egy hamis szám (bíró → 8). Az alapértékek ezért maradtak 0,8 / 2, a kizárás
  utáni szavazásnál 1.
- **Zárt halmazos olvasás a 4 ismeretlenre (próba, 2026-11-10, csak scratchpad):** a VLM-nek nem szabadon kellett
  számot mondania. Minden kivágásra kiszámoltam, mekkora valószínűséggel adná pontosan az egyes szabad keretszámokat
  vagy a „none”-t, majd ezt trackenként összegeztem. Ellenőrzés: 11 ismert számú pályás track, a saját számuk elrejtve
  a szabad számok közé, csak szemből/oldalról látott, ≤ 25 px-es kivágásokkal (ugyanaz a helyzet, mint a 4 ismeretlennél).
  Eredmény: **4/11 helyes, 7 rossz**. A modellnek erős előzetes hajlama van a „19” és a „22” felé: a 34-es és a
  38-as tracket is magabiztosan 19-esnek mondta. A 13-as és 16-os track is „19” lett, de ez lehetetlen, mert egy
  időben vannak a pályán. **Nem használható.** A 16-oson a mellszám kétjegyű, kerek számjegyekkel, de
  ~19–22 px-es törzsnél szemmel sem olvasható biztosan.
- A szűrés nem tud segíteni, ha a téves szám is a keretben van (pl. 11/71, ha mindkettő nevezett). A takarásszűrő ezért továbbra is kell.

---

## 10. Hosszú videó: 5 perc, 1080p (2026-11-11)

Részletek: `HOSSZU_FUTAS.md`.
- A teljes lánc (SAM2 `--stream` → minden 3. képkockán SAM 3D Body → pálya → csapat → mezszám → trackjavítás kerettel → overlay) végigfutott a 9000 képkockás videón.
- A régi GT-ablakon a pályán lévő játékosok mezszám-lefedettsége **66% → 92%**, a kapusoké **50% → 100%**.
- A „hátsó 4” játékosból:
  - a #89 olvasással megvan;
  - a #8 kizárással kijött, de nem ellenőrizhető;
  - a #88 kizárással kijött, de rossz: egy szakaszon a bíróra került.
- A trackelés változatlan minőségű (MOTA 0,871 vs 0,885, ugyanaz az 1 valódi ID-csere).
- Új hibatípusok: kameraváltás áttűnéssel (ID-csere), sodródó track, bíróra átcsúszó track.

## Források

- Roboflow notebook – https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb
- Roboflow blog – https://blog.roboflow.com/identify-basketball-players/
- Koshkina & Elder, A General Framework for Jersey Number Recognition in Sports Video – https://arxiv.org/abs/2405.13896
- PARSeq – https://arxiv.org/abs/2207.06966
- SoccerNet 2025 eredmények (a GSR győztes VLM-mel olvasott számot, track-szintű szavazással) – https://arxiv.org/abs/2508.19182
- GTA-Link (tracklet split/merge, a 6. ponthoz ötlet) – https://arxiv.org/abs/2411.08216
