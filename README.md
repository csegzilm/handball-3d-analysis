# Önálló laboratórium 2

## 3D emberi test- és pózmodellek alkalmazása kézilabda-videóelemzésben

Ez a repository az Önálló laboratórium 2 keretében készülő kutatás és fejlesztés
forráskódját, kísérleti eredményeit, vizualizációit és dokumentációját tartalmazza.

## A projekt célja

A projekt célja 3D emberi test- és pózmodellek, különösen az **SMPL modellcsalád**
és a hozzá kapcsolódó módszerek vizsgálata, valamint ezek alkalmazása
kézilabda-videók elemzésére. A fejlesztés során a korábbi kézilabda-videóelemző
rendszer képességeit hasonlítjuk össze az új, modellalapú megoldásokkal.

Kiemelt vizsgálati szempontok:

- játékosok detektálása és követése,
- 3D póz- és testrekonstrukció,
- a test- és kézmozgás részletesebb reprezentációja,
- átfedések és részleges kitakarások kezelése,
- a tracking stabilitása és a detekció pontossága,
- a korábbi, az új és a hibrid megoldások összehasonlítása azonos videókon és
   benchmarkokon.

## Munkaterv

### 1-3. oktatási hét: Irodalmazás és előkészítés

- A 3D emberi test- és pózmodellek, különösen az SMPL modellcsalád és a
   kapcsolódó módszerek tanulmányozása.
- A modellek működésének és alkalmazási lehetőségeinek megismerése.
- A korábbi kézilabda-videóelemző rendszer áttekintése.
- A megtartandó és kiváltható komponensek azonosítása.
- A fejlesztői környezet előkészítése.

### 4-5. oktatási hét: Alkalmazás kézilabda-videókon

- Az új modellek és módszerek alkalmazásának megvalósítása kézilabda-videókon.
- Az inferencia- és fittingfolyamat kialakítása.
- A kiválasztott modellek vizsgálata.
- Az új megoldás képességeinek és korlátainak feltérképezése, különös tekintettel
   a játékosok test- és kézmozgásának reprezentációjára.

### 5-8. oktatási hét: Modellalapú detekció és összehasonlítás

- Modellalapú detekció, póz- és testrekonstrukció, valamint tracking vizsgálata.
- Ablációs vizsgálat a korábbi rendszer komponenseinek elhagyásával vagy
   kicserélésével.
- Új megoldások létrehozása a vizsgált 3D-modellek felhasználásával.
- A korábbi és az új megoldások összehasonlítása azonos kézilabda-videókon és
   benchmarkokon.
- A legjobbnak bizonyuló megoldás kiválasztása.
- A detekció pontosságának, a tracking stabilitásának, valamint az átfedéses és
   részleges kitakarási helyzetek kezelésének vizsgálata.
- Azoknak a kritikus eseteknek a feltérképezése, amelyekben a módszerek eltérően
   teljesítenek.

### 9-11. oktatási hét: Hibrid megoldás kialakítása

- A korábbi és az új módszerek kombinálása.
- A hibrid megoldás tesztelése és a legígéretesebb változat integrálása.
- Összehasonlítás az eddigi megoldásokkal.
- Az új modell részletesebb test- és kézinformációinak felhasználási lehetőségei
   és esetleges megvalósítása.

### 12-13. oktatási hét: Végső rendszer és dokumentáció

- A végső rendszer tesztelése, finomhangolása és értékelése.
- Továbbfejlesztési lehetőségek vizsgálata.
- A legígéretesebb 3D-modell továbbtanítási, finomhangolási és kézilabdás adatokra
   való testreszabási lehetőségeinek feltérképezése.
- Az eredmények összegzése és vizualizációk készítése.
- A bemutatható végső implementáció elkészítése.
- Az írásbeli beszámoló elkészítése, a technikai háttér és a kísérleti eredmények
   dokumentálása.

### 14. oktatási hét: Szóbeli beszámoló

- A félév során elkészített rendszer és a kísérleti eredmények bemutatásának
   előkészítése.
- A prezentáció elkészítése.
- Felkészülés a szóbeli beszámolóra.

## Fejlesztési állapot

- [x] Kutatási téma és féléves munkaterv rögzítése
- [ ] Szakirodalom és kapcsolódó módszerek feldolgozása
- [ ] Fejlesztői környezet és függőségek rögzítése
- [ ] SMPL-alapú inferencia- és fittingfolyamat megvalósítása
- [ ] Detekciós, rekonstrukciós és trackingkísérletek
- [ ] Ablációs és összehasonlító vizsgálatok
- [ ] Hibrid megoldás kialakítása
- [ ] Végső rendszer, vizualizációk és dokumentáció elkészítése

## Követelmények és használat

A fejlesztői környezet, a szükséges függőségek és a futtatási lépések a kísérleti
infrastruktúra véglegesítése után kerülnek dokumentálásra.

### Pályán kívüli terület kimaszkolása (`court_mask`)

A szkript a kézilabdapályán kívüli teret kimaszkolja, és csak a pályát, a
kapukat, a pályán lévő játékosokat/bírókat és a labdát hagyja meg. A pályán
álló játékos akkor is teljes egészében megmarad, ha a teste a képen túllóg a
vonalon (pl. a túlsó oldalvonalnál a feje már a cserepad fölé esik), mert a
döntés a játékos **talppontján** alapul, nem a képbeli pixeleken. A padon
ülők, az edzők, a zsűri és a nézők kimaszkolódnak.

Működés képkockánként:

1. **Pályageometria:** a 40 × 20 m-es pályamodellt homográfiával vetítjük a
   képre. A mozgó kamerát SIFT-alapú képkocka-követés követi, és rendszeresen
   a kalibrált referencianézetekhez igazítja (relokalizáció), hogy a sodródás
   ne gyűljön fel. Kis korrekciókat a festett vonalakhoz (6 m, 9 m, oldalvonal,
   felezővonal) való illesztés ad.
2. **Kapuk:** a homográfiából becsült kamerával a kapu 3D-s dobozát vetítjük
   (kapuváz + háló), mert ez a gólvonal mögött és fölött van.
3. **Személyek:** YOLO11-seg példányszegmentálás + egyszerű IoU-követés. Egy
   személy maszkja megmarad, ha a talppontja a pályán van (+0.3 m), illetve
   hiszterézissel (pl. felugrás, rövid kilépés) a pálya 2 m-es környezetében.

Futtatás (a `phmr_pt2.6` conda környezetben, a súlyfájl a `weights/` mappába
kerül: [yolo11x-seg.pt](https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11x-seg.pt)):

```bash
python -m court_mask.mask_video --video ../resources/teszt_video_mozgo.mp4 \
    --calib calib/hall.json --out outputs/mozgo_masked.mp4 \
    --debug-out outputs/mozgo_debug.mp4      # opcionális: vizualizáció
```

Hasznos kapcsolók: `--fill black|gray|dim|blur`, `--mask-out` (bináris maszk
videó), `--homography-out` (képkockánkénti pálya→kép homográfiák, pl. a játékosok
pályakoordinátáihoz), `--foot-margin`, `--court-margin`, `--no-goals`.

**Kalibráció (csarnokonként egyszer).** A `calib/hall.json` a tesztvideók
csarnokára készült, három referencianézettel: a +x kapu, a −x kapu és a pálya
közepe. Új csarnokhoz vagy kameraálláshoz egy JSON-ban meg kell adni néhány
ismert pályapont képkoordinátáját (pl. kapufák töve, sarok, a 9 m-es ív és az
oldalvonal metszéspontja; lásd `calib/hall_points.json`), a többit a
festett vonalakhoz illesztés pontosítja:

```bash
python -m court_mask.calibrate --video VIDEO --frame 0 --points pontok.json --out calib/uj.json
# a másik kapu felé fordított nézet (mozgó kameránál ajánlott):
python -m court_mask.calibrate --video VIDEO --frame N --points pontok2.json --out calib/uj.json --append
# további nézet kézi pontok nélkül (a meglévő referenciákból becsül):
python -m court_mask.calibrate --video VIDEO --frame M --out calib/uj.json --append
```

A pálya koordináta-rendszere: origó a pálya közepén, x ∈ [−20, 20] (gólvonalak),
y ∈ [−10, 10]; ebben a csarnokban y = −10 a kamera felőli (rózsaszín) oldalvonal,
y = +10 a cserepad felőli oldal. Minden kalibráció után érdemes megnézni a
`*_check.jpg` ellenőrző képet.

Ismert korlátok: a kalibráció csarnokspecifikus; a lencsetorzítást nem modellezzük
(a kép szélén ~0.3–0.5 m hiba); a pontosan a vonalon álló edzők/cserék határesetek;
a sebesség A100-on kb. 3–4 képkocka/s.

## Projektstruktúra

```text
msc_onlab2_source/
├── README.md
├── court_mask/            # pályán kívüli terület kimaszkolása
│   ├── mask_video.py      # fő szkript (videó -> maszkolt videó)
│   ├── calibrate.py       # egyszeri pályakalibráció referencianézetekre
│   ├── court_model.py     # IHF pályamodell (vonalak, kapuk)
│   ├── geometry.py        # homográfia, vonalillesztés, kamera, maszkok
│   ├── camera_tracker.py  # kamerakövetés + relokalizáció
│   └── players.py         # szegmentálás, követés, „pályán van-e” döntés
├── calib/                 # a tesztcsarnok kalibrációja
├── weights/               # modellsúlyok (nincs verziókezelve)
└── outputs/               # kimenetek (nincs verziókezelve)
```

## Kipróbált modellek és kiértékelés

A hat kipróbált modell (PromptHMR, WHAM, GVHMR, NLF, CoMotion, SAM 3D Body) az
upstream repójuk klónjaiban fut (`~/WHAM/WHAM`, `~/GVHMR/GVHMR`, ...). Az ott
végzett saját munka ebben a repóban van, a `models/<modell>/` mappákban:

- `UPSTREAM`: az upstream repó URL-je és a rögzített commit,
- `upstream.patch`: az upstream fájlokon végzett módosítások (ha vannak),
- `overlay/`: a saját fájlok (szkriptek, kalibráció) a klónbeli útvonalukon,
- `docs/`, `setup/`: telepítési jegyzetek és eredmények, környezeti fájlok.

A klónokban dolgozunk tovább; commit előtt ezt kell futtatni:

```bash
tools/sync_models.sh            # vagy: tools/sync_models.sh WHAM GVHMR
```

Új gépen a klónok visszaépítése (súlyok letöltése a `docs/` szerint):

```bash
tools/setup_models.sh                 # a $HOME alá
tools/setup_models.sh -d /cel/mappa   # máshová
```

A modellek összehasonlító kiértékelése a `ModelEval/` mappában van (a `~/ModelEval`
erre mutató symlink). A nagy generált adatok (`bench/`, `raw/`, `videos/`,
`common*/`) nincsenek verziókezelve, a bennük lévő `.md` jegyzetek viszont igen.

## Szerző

**Név:** _Név helye_

## Licenc

A projekt jelenleg nem rendelkezik külön licenccel.