# Teendők

Megcsinálandó, de még el nem kezdett feladatok. Részletek a hivatkozott dokumentumokban.

## 1. Track vágása a mezklaszter tartós váltásánál (felvéve: 2026-11-11)

**Probléma:** a SAM2 néha átviszi az ID-t egy másik emberre, aki másik mezt visel. Ilyenkor a track egyik része a bírón, a másik egy játékoson van.

**Mért eset:** 5 perces 1080p Tatabánya-futás, 14-es track. Részletek: `HOSSZU_FUTAS.md`, 4. fejezet.
- A 0–2049. képkockán a track a bírón van.
- 2052–2064 között (kb. 1:08) a bíró elfut egy TAT-játékos mellett, és a track átugrik rá.
- A végeredményben a bíró is „88 Krakovszki” feliratot kap.

**Miért nem kapja el most semmi:**
- `team_classify.py`: képkockánként helyes a klaszter (`team_frame`). A szerep viszont a track többségéből jön (`team_track`), így az egész track „TAT mezőnyjátékos” lett. A < 0,8 szavazati arányt csak kiírja, semmi nem használja.
- `jersey_track_fix.py`: csak két olvasott mezszám ütközésénél vág. A bírónak nincs száma, ezért nincs mi ütközzön. A kizárásos lépés így az egész trackre ráírja a számot.

**Javasolt megoldás:**
- A mezszám-javítás előtt a tracket szét kell vágni, ahol a `team_frame` tartósan átvált.
- Tartós: legalább ~1 s mindkét oldalon, rövid zajszűréssel, például mozgó mediánnal.
- Mely váltásoknál: bíró/egyéb ↔ csapat, illetve csapat ↔ csapat.
- A kapus kivétel, mert a képkockánkénti kapusklaszter megbízhatatlan. A kapusok ma is `team_track` alapján mennek.
- Hely: a `jersey_track_fix.py` első lépése, új kapcsolóval. Másik lehetőség egy külön lépés a `team_classify` után.
- A vágott darabok a meglévő szabályokkal (csapat + szám + távolság) később újra összevonhatók.

**Ellenőrzés:**
- A 14-es track a 2052. képkocka körül két részre esik szét. A bíró szám nélkül marad, a játékos #88 lesz.
- Le kell futtatni a régi GT-ablak kiértékelését (`hosszu_futas/scripts/eval_window.py`). A MOTA/IDF1 nem romolhat.
- A régi 3 videó (`tatabanya`, `teszt_video_5mp`, `teszt_video_mozgo`) mezszám-eredménye nem romolhat.

**Becsült munka:** kb. fél-egy óra, plusz a trackjavítás és az overlay újrafuttatása (néhány perc).

## 2. További nyitott pontok az 5 perces futásból

Részletek: `HOSSZU_FUTAS.md`.

- **Kameraváltás / áttűnés felismerése** (pl. 4995–4999. képkocka). Ott lazítani kell a trackösszevonás távolsági feltételét: a #34 két darabban maradt egy 5,7 m-es „ugrás” miatt.
- **Sodródó track** (201-es, #9 SZK): a track a háttérre csúszik, ami számütközést okoz egy másik trackkel. Felismerni és levágni kellene, például olvasás nélküli, elmosódott szakasz vagy zsugorodó doboz alapján.
- **A homográfia gyorsítása:** 11,5 óra volt 9000 képkockára. Lehetőségek: darabolt párhuzamos futás, csak minden 3. képkocka interpolálással, vagy a GPU-s lépésektől elkülönítve futtatni.
- **`jersey_read`:** a kivágás magasságát korlátozni, vagy a batch-méretet a felbontásból választani. A 32-es batch 1080p-n kifogyott a GPU-memóriából.
- **Overlay:** ékezetes nevek (PIL-lel rajzolni vagy ékezetteleníteni); a minden 3. képkockás kimenetek visszatöltésének beépítése (`hosszu_futas/scripts/fill_every_frame.py`).
- **Végigfutó reggeli szkript:** csapat → pálya → mezszám → trackjavítás → overlay, exit kód ellenőrzésével, a GPU-s lépések sorba rendezve.
- **Tiszta 720p–1080p mezszám-összevetés:** ugyanaz az 5 perc lekicsinyítve, a kulcspontok ×2/3-ra skálázva.
- **Háló renderelése `--drop_vertices` pkl-ből** (egyelőre elhalasztva):
  - A háló a tárolt MHR-paraméterekből visszaszámolható: `head_pose.mhr_forward(global_trans=0, global_rot, body_pose, hand, scale, shape, expr)`, utána y, z előjelcsere, ahogy a `sam3d_body.py` végső újrafuttatása is csinálja.
  - Ellenőrzés: a stream-teszt csúcspontokat is tartalmazó pkl-jével.
  - Bekötés: `team_overlay.py` és `court_mesh_render.py`, menet közben számolva.
  - Nyitott kérdés: 10 fps, vagy kitartott háló a minden 3. képkockás 3DB miatt.
  - Hiányzik: az `overlay_from_results.py` (csak a `.sh` maradt meg).
