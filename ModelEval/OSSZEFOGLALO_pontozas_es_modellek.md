# Összefoglaló: hogyan alakult ki a pontszám, és mit kell tudni a modellekről

Kapcsolódó anyagok:
- a teljes módszertan: `~/ModelEval/KIERTEKELES.md`
- a számszerű riport: `~/ModelEval/report/report.md`
- az összehasonlító videók: `~/ModelEval/videos/`

---

## 1. rész – Hogyan alakult ki a pontszám

### 1. lépés: kit kell rekonstruálni?
Minden frame-en van egy **referencia-embercsoport**: a SAM2-tracker által talált emberek, a boxukkal és a maszkjukkal. Ezt tekintjük „a képen lévő embereknek”.

### 2. lépés: melyik modell-ember melyik valódi emberhez tartozik?
Minden modell minden frame-en ad egy listát az általa rekonstruált emberekről. A modell mesh-ét a képre vetítjük, és megnézzük, melyik referencia-ember boxával fedi át legjobban. Ha az átfedés legalább 40%-os, azt mondjuk: „ezt az embert a modell megtalálta”.

Ez minden modellnél ugyanígy történik, a modell saját ID-jeitől függetlenül.

### 3. lépés: nyers mérések
Minden modellre és videóra 10 számot számolunk, 4 csoportban:

| Csoport | Kérdés | Példa-metrika |
|---|---|---|
| Lefedettség | Hány embert talál meg? | a referencia-emberek hány %-a |
| 2D illeszkedés | Ott van-e a mesh, ahol az ember a képen? | a mesh és a SAM2-maszk átfedése; a kulcspontok távolsága egy független 2D detektorétól |
| Időbeli stabilitás | Mennyire remeg frame-ről frame-re? | a kulcspontok, a póz és a mélység „rángatózása” (gyorsulása) |
| 3D konzisztencia | Fizikailag hihető-e a 3D jelenet? | ugyanazon a padlón áll-e mindenki; nem változik-e egy ember magassága |

**Fontos részlet:** a lefedettséget minden emberre számoljuk, a többi metrikát viszont **csak azokon az embereken, akiket mind a hat modell megtalált**. Videónként kb. 1450 (frame, ember) pár ilyen van. Így senki nem kap előnyt azzal, hogy csak a könnyű, nagy, közeli embereket rekonstruálja.

### 4. lépés: a nyers számok 0–1 közé kerülnek (min–max normálás)
A metrikák mértékegysége különböző (%, cm, mm/frame²), ezért közvetlenül nem adhatók össze. Ezért **minden metrikánál, videónként**:
- a hat modell közül **a legjobb kap 1-et**,
- **a leggyengébb 0-t**,
- a többiek arányosan a kettő között kapnak értéket.

**Példa:** a mélység remegése (`acc_depth`) az 5mp videón. Itt a kisebb érték a jobb:

| Modell | Nyers (mm/frame²) | Számolás | Pont |
|---|---|---|---|
| PromptHMR | 61,5 | legjobb | **1,00** |
| GVHMR | 75,0 | (385,5 − 75,0) / (385,5 − 61,5) | **0,96** |
| WHAM | 121,0 | (385,5 − 121,0) / 324 | 0,82 |
| SAM 3D Body | 166,2 | (385,5 − 166,2) / 324 | 0,68 |
| CoMotion | 184,8 | … | 0,62 |
| NLF | 385,5 | leggyengébb | **0,00** |

Ugyanez a másik videóra is lefut, és a két pont átlagolódik.

### 5. lépés: csoportpontszám
Egy csoport pontszáma a csoportba tartozó metrikák pontjainak átlaga. Például a SAM 3D Body „Időbeli stabilitás” pontja 0,54: a 2D gyorsulásban közepes, a 3D póz és a mélység remegésében gyengébb.

### 6. lépés: súlyozott végösszeg
A csoportpontszámok a `config.json` súlyaival átlagolódnak:
- 3D konzisztencia: 30%
- 2D illeszkedés: 25%
- Időbeli stabilitás: 20%
- Lefedettség: 15%
- Sebesség: 10%

**GVHMR:**
0,15×1,00 + 0,25×0,93 + 0,20×0,95 + 0,30×0,68 + 0,10×**0,00** = **0,78**

**SAM 3D Body** (nincs sebességmérése, ezért a többi négy súly 0,90-re normálódik):
(0,15×0,97 + 0,25×0,97 + 0,20×0,54 + 0,30×0,86) / 0,90 = **0,84**

### ⚠️ Fontos észrevétel: a sebesség igazságtalan kezelése
- A **GVHMR** sebességpontja 0, mert a mért modellek közül ő volt a leglassabb. Csakhogy őt egy párhuzamos tanítás mellett mértük, tehát az ideje túlbecsült.
- A **SAM 3D Body**-nak nincs sebességmérése, ezért ő egyszerűen kimarad ebből a csoportból, és nem kap büntetést.

Ha a sebességet mindenkinél kihagyjuk, ami a jelenlegi megbízhatatlan mérések mellett igazságosabb:

| # | Modell | Sebességgel (jelenlegi) | **Sebesség nélkül** |
|---|---|---|---|
| 1 | **GVHMR** | 0,78 | **0,86** |
| 2 | **SAM 3D Body** | 0,84 | **0,84** |
| 3 | WHAM | 0,61 | 0,66 |
| 4 | NLF | 0,54 | 0,59 |
| 5 | PromptHMR | 0,47 | 0,47 |
| 6 | CoMotion | 0,44 | 0,38 |

Vagyis **az első hely a sebesség kezelésén múlt**, nem a modellek minőségén. A GVHMR és a SAM 3D Body valójában szinte holtversenyben van, és más-más erősséggel:
- **a SAM 3D Body pontosabb:** jobb a 2D illeszkedése és a 3D konzisztenciája;
- **a GVHMR sokkal simább:** jóval kevésbé remeg.

**Javaslat:** a sebesség súlyát állítsuk 0-ra, amíg nincs tiszta, azonos körülmények közötti mérés mind a hat modellre. Tájékoztatásként a riportban maradhat.

### A módszer korlátai
1. **Relatív mérés.** A 0 nem azt jelenti, hogy „rossz”, hanem hogy „a hat közül a leggyengébb ebben”. Ha két modell nyers értéke csak kicsit tér el, a normált pontjuk akkor is lehet 0 és 1.
2. **Nincs valódi igazság.** A referencia (SAM2-maszk, Keypoint R-CNN) is téved. Mivel mindenkit ugyanahhoz mérünk, a sorrendet ez kevésbé torzítja, de abszolút pontosságot nem ad.
3. **A súlyok döntenek.** Ha a sima mozgás a legfontosabb, a GVHMR nyer. Ha a képen mért pontosság, akkor a SAM 3D Body.

---

## 2. rész – A hat modell röviden

A számok a saját méréseinkből származnak; az 5mp és a mozgó kamerás videón mért értékeket „/” választja el.

### SAM 3D Body (Meta, 2025)
Kód: [facebookresearch/sam-3d-body](https://github.com/facebookresearch/sam-3d-body)

- **Mi ez:** képenkénti modell. Minden frame-et külön dolgoz fel, egy képből rekonstruál.
- **Testmodell:** MHR, a Meta saját modellje. A legrészletesebb a hat közül: kéz, láb és arc is van benne, 18 439 vertexszel.
- **Erőssége:** a legjobb 2D illeszkedés (sziluett-IoU 0,70 / 0,72) és a legjobb 3D konzisztencia (a bokák kb. 12–14 cm-re vannak a közös talajsíktól).
- **Gyengesége:** nincs benne időbeli modell, ezért frame-ről frame-re remeg. Nincs saját trackingje sem; nálunk a SAM2 adta.
- **Gyakorlat:** lassú (kb. 6 s/frame a rendereléssel együtt). A súlyok elérése engedélyhez kötött (gated Hugging Face repó). A renderelése ezen a vGPU-n csak OSMesával működik.

### GVHMR (ZJU, SIGGRAPH Asia 2024)
Cikk: [arXiv 2409.06662](https://arxiv.org/abs/2409.06662) · Projektoldal: [zju3dv.github.io/gvhmr](https://zju3dv.github.io/gvhmr/) · Kód: [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR)

- **Mi ez:** videós modell. Egy ember teljes mozgássorozatából becsül, kamera- és világkoordinátában is.
- **Testmodell:** SMPL-X.
- **Erőssége:** a legsimább mozgás a SAM2-es modellek közül, és a 2D pontossága is majdnem eléri a SAM 3D Bodyét. Sebesség nélkül pontozva az első helyre kerül.
- **Gyengesége:** kicsit alacsonyabbnak becsüli az embereket. A gyári demó egyszemélyes, ezért trackenként futtattuk.
- **Gyakorlat:** a WHAM utódjának tekinthető, ugyanolyan bemenettel. A hivatalos súlyokat a Google Drive kvótája miatt nem lehetett letölteni, ezért egy Hugging Face-tükörből vettük őket, ellenőrzés után.

### WHAM (CVPR 2024)
Cikk: [arXiv 2312.07531](https://arxiv.org/abs/2312.07531) · Kód: [yohanshin/WHAM](https://github.com/yohanshin/WHAM)

- **Mi ez:** videós modell, kamera- és világkoordinátás kimenettel. A kamera mozgását DPVO becsüli.
- **Testmodell:** SMPL.
- **Erőssége:** stabil, a remegése közepes.
- **Gyengesége:** minden metrikában gyengébb a GVHMR-nél. A saját trackere nagyon gyenge: a játékosok felét elveszíti. SAM2-trackekkel működik jól.
- **Gyakorlat:** régi torch 1.11 + CUDA 11.3 környezetben fut. Ezt volt a legnehezebb telepíteni.

### NLF (Neural Localizer Fields, NeurIPS 2024)
Cikk: [arXiv 2407.07532](https://arxiv.org/abs/2407.07532) · Projektoldal: [istvansarandi.com/nlf](https://istvansarandi.com/nlf) · Kód: [isarandi/nlf](https://github.com/isarandi/nlf)

- **Mi ez:** képenkénti modell, egyetlen TorchScript-fájl. A detektor és a testmodell is benne van.
- **Testmodell:** SMPL (SMPL-X is kérhető tőle).
- **Erőssége:** kiváló 2D illeszkedés, egy szinten a SAM 3D Bodyval. Ezt volt a legkönnyebb telepíteni.
- **Gyengesége:** a legjobban remeg, a mélysége kb. 2-szer annyit ugrál, mint a SAM 3D Bodyé. Utólagos simítással valószínűleg sokat javulna.
- **Gyakorlat:** kívülről kapott boxokkal is fut, így bármilyen trackerrel kombinálható.

### PromptHMR (CVPR 2025)
Projektoldal: [yufu-wang.github.io/phmr-page](https://yufu-wang.github.io/phmr-page/) · Kód: [yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR)

- **Mi ez:** videós modell saját pipeline-nal: SAM2-tracking, kamerabecslés, világkoordináta és utóoptimalizálás egyben.
- **Testmodell:** SMPL-X.
- **Erőssége:** nagyon sima mozgás (ebben a legjobb), és teljes világkoordinátás jelenetet ad.
- **Gyengesége:** a leggyengébb 2D illeszkedés. A saját trackere csak az első frame embereit követi, ezért a mozgó kamerás videón a játékosok felét elveszíti. Kicsinyített képen dolgozik, más kamerafókusszal, mint a többiek.
- **Gyakorlat:** a kamerakoordinátás kimenete az utóoptimalizálás előtti eredmény, az utóoptimalizált póz csak a világkoordinátás kimenetben van. Igazságos összevetéshez a közös fókusszal újra kellene futtatni.

### CoMotion (Apple, ICLR 2025)
Cikk: [arXiv 2504.12186](https://arxiv.org/abs/2504.12186) · [OpenReview](https://openreview.net/forum?id=qKu6KWPgxt) · Kód: [apple-aiml-research/ml-comotion](https://github.com/apple-aiml-research/ml-comotion)

- **Mi ez:** online modell, amely egyszerre detektál, trackel és becsül 3D pózt, kamerakoordinátában.
- **Testmodell:** SMPL.
- **Erőssége:** messze a leggyorsabb, kb. 0,22 s/frame (kb. 4,7 fps 1080p-n), és van beépített trackingje.
- **Gyengesége:** a játékosok kb. felét nem találja meg: a kicsiket, a távoliakat és sok fehér mezest a világos padlón. Ennek oka, hogy a teljes képet 512×512-re kicsinyíti. A 2D illeszkedése is gyenge.
- **Gyakorlat:** csak nem kereskedelmi kutatásra használható (Apple licenc).

### Egy mondatban

| Ha ez a fontos… | …akkor ez a jó választás |
|---|---|
| a legpontosabb test a képen | **SAM 3D Body** (vagy NLF) |
| sima, időben konzisztens mozgás | **GVHMR** |
| sebesség vagy valós idő | **CoMotion**, a hiányzó játékosok árán |
| egy dobozban minden (tracking, világ, kamera) | **PromptHMR**, a kisebb pontosság árán |

A legígéretesebb irány valószínűleg a kombináció. Például a SAM 3D Body vagy az NLF a SAM2-trackekkel, utólagos időbeli simítással: így a pontosságuk megmarad, a remegésük pedig csökken.
