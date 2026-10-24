# Ablation F – mennyire függ a rangsor magától a kiértékeléstől?

A hat modell kimenete rögzített, csak a mérés módja változik. A pontszám min–max normált a hat modell között (ugyanaz a séma, mint az `evaluate.py`-ban). Alapértelmezésben a `config.json` minőségi súlyaival számol, sebesség nélkül: Lefedettség 0.15, 2D illeszkedés 0.25, Időbeli stabilitás 0.2, 3D konzisztencia 0.3. A Kendall τ = 1 azt jelenti, hogy a sorrend azonos az alappal, a τ = −1 pedig azt, hogy fordított.

**Alap sorrend:** GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion

## 1. Mérési protokoll

| Változat | SAM 3D Body | WHAM | GVHMR | NLF | CoMotion | PromptHMR | sorrend | Kendall τ az alaphoz |
|---|---|---|---|---|---|---|---|---|
| alap (IoU 0,4; közös emberek; RANSAC seed 0; Keypoint R-CNN) | 0.84 | 0.65 | 0.86 | 0.58 | 0.37 | 0.47 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| illesztési IoU 0.3 | 0.85 | 0.64 | 0.84 | 0.57 | 0.36 | 0.45 | SAM 3D Body > GVHMR > WHAM > NLF > PromptHMR > CoMotion | +0.87 |
| illesztési IoU 0.5 | 0.82 | 0.64 | 0.86 | 0.59 | 0.39 | 0.46 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| minden modell a saját illesztett emberein (--all_people) | 0.79 | 0.60 | 0.80 | 0.49 | 0.63 | 0.52 | GVHMR > SAM 3D Body > CoMotion > WHAM > PromptHMR > NLF | +0.47 |
| talajsík: RANSAC seed 1 | 0.84 | 0.66 | 0.86 | 0.58 | 0.38 | 0.47 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| talajsík: RANSAC seed 2 | 0.84 | 0.65 | 0.85 | 0.58 | 0.38 | 0.46 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| talajsík: LMedS (2000 iteráció) | 0.84 | 0.67 | 0.88 | 0.58 | 0.39 | 0.49 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| 2D referencia: ViTPose-H (a WHAM/GVHMR/PromptHMR bemenete!) | 0.84 | 0.67 | 0.85 | 0.57 | 0.34 | 0.47 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |

## 2. Pontozás: súlyok és normálás

| Változat | SAM 3D Body | WHAM | GVHMR | NLF | CoMotion | PromptHMR | sorrend | Kendall τ az alaphoz |
|---|---|---|---|---|---|---|---|---|
| config.json súlyai, régi (zavart) sebességgel | 0.84 | 0.60 | 0.77 | 0.53 | 0.44 | 0.47 | SAM 3D Body > GVHMR > WHAM > NLF > PromptHMR > CoMotion | +0.87 |
| config.json súlyai, sebesség nélkül | 0.84 | 0.65 | 0.86 | 0.58 | 0.37 | 0.47 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| config.json súlyai, tiszta sebességméréssel (offline s/frame, +SAM2) | 0.75 | 0.61 | 0.80 | 0.56 | 0.44 | 0.44 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| config.json súlyai, tiszta sebesség, állandósult (élő) s/frame | 0.75 | 0.60 | 0.79 | 0.57 | 0.44 | 0.44 | GVHMR > SAM 3D Body > WHAM > NLF > CoMotion > PromptHMR | +0.87 |
| egyenlő súlyok (4 minőségi csoport) | 0.83 | 0.70 | 0.88 | 0.59 | 0.34 | 0.50 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| Lefedettség domináns (0,55; a többi 0,15) | 0.89 | 0.82 | 0.93 | 0.72 | 0.20 | 0.51 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |
| 2D illeszkedés domináns (0,55; a többi 0,15) | 0.89 | 0.68 | 0.90 | 0.72 | 0.38 | 0.30 | GVHMR > SAM 3D Body > NLF > WHAM > CoMotion > PromptHMR | +0.73 |
| Időbeli stabilitás domináns (0,55; a többi 0,15) | 0.72 | 0.71 | 0.91 | 0.35 | 0.41 | 0.70 | GVHMR > SAM 3D Body > WHAM > PromptHMR > CoMotion > NLF | +0.73 |
| 3D konzisztencia domináns (0,55; a többi 0,15) | 0.84 | 0.59 | 0.79 | 0.55 | 0.38 | 0.49 | SAM 3D Body > GVHMR > WHAM > NLF > PromptHMR > CoMotion | +0.87 |
| rang-normálás (min–max helyett) | 0.64 | 0.48 | 0.79 | 0.42 | 0.24 | 0.42 | GVHMR > SAM 3D Body > WHAM > PromptHMR > NLF > CoMotion | +0.87 |
| z-score normálás | 0.68 | 0.53 | 0.73 | 0.50 | 0.31 | 0.41 | GVHMR > SAM 3D Body > WHAM > NLF > PromptHMR > CoMotion | +1.00 |

## 3. Véletlen súlyok (Dirichlet, egyenletes eloszlás a súlyok szimplexén)

Milyen gyakran lenne egy modell első, ha a csoportsúlyokat véletlenszerűen választanánk?

| Súlytér | SAM 3D Body | WHAM | GVHMR | NLF | CoMotion | PromptHMR |
|---|---|---|---|---|---|---|
| 4 minőségi csoport: 1. hely | 35% | 0% | 65% | 0% | 0% | 0% |
| 4 minőségi csoport: átlagos helyezés | 1.9 | 3.3 | 1.3 | 4.2 | 5.7 | 4.6 |
| 4 minőségi csoport + tiszta sebesség: 1. hely | 15% | 0% | 73% | 0% | 12% | 0% |
| 4 minőségi csoport + tiszta sebesség: átlagos helyezés | 2.7 | 3.5 | 1.3 | 4.1 | 4.5 | 5.0 |

## 4. Mintavételi bizonytalanság (blokkos bootstrap a frame-eken, alap protokoll és súlyok)

Ha a két videót újramintavételeznénk (10 frame-es blokkokban), milyen gyakran lenne egy modell első?

| | SAM 3D Body | WHAM | GVHMR | NLF | CoMotion | PromptHMR |
|---|---|---|---|---|---|---|
| 1. hely | 16% | 0% | 84% | 0% | 0% | 0% |
| átlagos helyezés | 1.8 | 3.0 | 1.2 | 4.0 | 6.0 | 5.0 |
| helyezés 95%-os tartománya | 1–2 | 3–3 | 1–2 | 4–4 | 6–6 | 5–5 |

## 5. A talajsík-metrika érzékenysége a RANSAC véletlenszámaira

Az `evaluate.py` frame-enként RANSAC-kal illeszt síkot a bokákra (200 iteráció). Ha a játékosok közel egy vonalban állnak, a sík a vonal körül elfordulhat, ezért az eredmény a véletlen mintavételtől is függ. Itt 10 különböző seeddel ismételtük meg (a két videó átlaga):

| Modell | ground_med átlag ± szórás (cm) | min–max | ground_inl átlag ± szórás (%) |
|---|---|---|---|
| SAM 3D Body | 12.35 ± 0.25 | 11.94–12.79 | 58.1 ± 0.1 |
| WHAM | 20.77 ± 0.44 | 20.03–21.77 | 54.1 ± 0.1 |
| GVHMR | 15.50 ± 0.34 | 15.10–16.35 | 55.0 ± 0.1 |
| NLF | 15.60 ± 0.27 | 15.25–16.04 | 56.7 ± 0.1 |
| CoMotion | 20.85 ± 0.73 | 19.43–21.74 | 54.3 ± 0.1 |
| PromptHMR | 21.59 ± 0.54 | 20.37–22.50 | 53.5 ± 0.1 |

Az első hely a 10 seed közül: GVHMR 10×

**Megjegyzés az `evaluate.py`-hoz:** a `fit_plane_ransac` alapértelmezett `rng` argumentuma egyetlen közös generátor, amelyet minden hívás továbbléptet. Így egy modell talajsík-értéke attól is függ, hányadikként értékelődik ki. Az ablation-kód minden frame-hez saját, rögzített seedet ad.

## 6. ViTPose-referencia: kinek kedvez?

PCK@0.1 a Keypoint R-CNN-hez, illetve a ViTPose-H-hoz mérve (a két videó átlaga). A WHAM, a GVHMR és a PromptHMR a ViTPose kulcspontjait bemenetként kapja, ezért a ViTPose-referencia nekik kedvez. A ViTPose-pontok a referencia-sorok 98%-ára vannak meg (a WHAM 30 frame-nél hosszabb SAM2-trackjei). Fontos különbség: a ViTPose 0,3-as megbízhatósági küszöbnél a pontok kb. 99%-át adja láthatónak, a Keypoint R-CNN 0,05-ös küszöbnél csak kb. 59%-át. A mérés szerint ennek ellenére minden modell PCK-ja nő: a ViTPose pontjai közelebb esnek a mesh-ből számolt kulcspontokhoz, mint a Keypoint R-CNN-éi. A modellek közötti *különbség* változása a lényeges.

| Modell | PCK@0.1 Keypoint R-CNN | PCK@0.1 ViTPose | Δ |
|---|---|---|---|
| SAM 3D Body | 89.5 | 98.3 | +8.8 |
| WHAM | 83.2 | 92.9 | +9.7 |
| GVHMR | 89.4 | 97.9 | +8.5 |
| NLF | 88.6 | 96.7 | +8.0 |
| CoMotion | 80.7 | 82.2 | +1.4 |
| PromptHMR | 69.4 | 73.2 | +3.8 |
