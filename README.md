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

## Projektstruktúra

```text
onlab_source/
├── README.md
└── ...
```

## Szerző

**Név:** _Név helye_

## Licenc

A projekt jelenleg nem rendelkezik külön licenccel.