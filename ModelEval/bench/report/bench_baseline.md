# Futásidő-mérés – `baseline`

Renderelés nélkül; a s/frame a modellbetöltés nélküli idő osztva a frame-ek számával. RT-faktor = s/frame × 30 fps (1,0 = valós idő; 10 = tízszer lassabb a valós időnél). A `+SAM2` oszlop a SAM2-trackeket használó modelleknél a tracker idejét is tartalmazza. Medián az ismétlésekből, zárójelben min–max. **Állandósult s/frame:** a frame-enkénti idők mediánja, vagyis a bemelegítés (TorchScript-optimalizálás, cuDNN-hangolás az első frame-eken és új bemeneti méreteknél) nélkül; ez számít élő futtatásnál. Csak a frame-enként mért (képenkénti / online) modelleknél van. **Bemelegítés:** amennyivel a frame-ek összideje több, mint állandósult s/frame × frame-szám. **ms/fő:** s/frame osztva a feldolgozott fő/frame-mel; a különböző trackerek más-más számú embert adnak, ezért a s/frame önmagában nem összevethető.

## teszt_video_5mp

| Modell | ism. | s/frame | fps | RT-faktor | s/frame +SAM2 | RT +SAM2 | állandósult s/frame | RT állandósult | bemelegítés (s) | betöltés (s) | GPU csúcs (MiB) | RAM csúcs (MiB) | fő/frame | ms/fő |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SAM2 tracker | 3/3 | 0.753 (0.727–1.080) | 1.33 | 22.6× | – | – | – | – | – | 39 | 12481 | 9064 | 18.8 | 40 |
| SAM 3D Body | 3/3 | 2.794 (2.781–2.836) | 0.36 | 83.8× | 3.547 | 106.4× | 2.743 | 82.3× | 5 | 43 | 10114 | 7825 | 18.8 | 149 |
| GVHMR | 3/3 | 1.179 (1.178–1.180) | 0.85 | 35.4× | 1.932 | 58.0× | – | – | – | 34 | 6910 | 6260 | 18.8 | 63 |
| WHAM | 3/3 | 1.426 (1.344–1.443) | 0.70 | 42.8× | 2.179 | 65.4× | – | – | – | 32 | 8510 | 10768 | 18.8 | 76 |
| NLF | 3/3 | 0.912 (0.868–0.914) | 1.10 | 27.4× | 1.665 | 49.9× | 0.164 | 4.9× | 112 | 5 | 3158 | 7791 | 18.8 | 49 |
| PromptHMR | 3/3 | 2.732 (2.689–2.794) | 0.37 | 82.0× | – | – | – | – | – | 1 | 14476 | 20836 | 23.0 | 119 |
| CoMotion | 3/3 | 0.375 (0.369–0.383) | 2.67 | 11.3× | – | – | 0.227 | 6.8× | 11 | 13 | 3250 | 6813 | 10.2 | 37 |
| SAM 3D Body (saját detektor) | 3/3 | 3.214 (3.211–3.269) | 0.31 | 96.4× | – | – | 3.141 | 94.2× | 8 | 56 | 11879 | 8002 | 17.5 | 184 |
| GVHMR (saját tracker) | 3/3 | 0.932 (0.929–0.947) | 1.07 | 27.9× | – | – | – | – | – | 34 | 7070 | 6315 | 13.3 | 70 |
| WHAM (saját tracker) | 3/3 | 0.883 (0.866–1.041) | 1.13 | 26.5× | – | – | – | – | – | 31 | 8696 | 10901 | 9.1 | 97 |
| NLF (saját detektor) | 3/3 | 0.949 (0.934–0.987) | 1.05 | 28.5× | – | – | 0.166 | 5.0× | 119 | 5 | 3156 | 7732 | 15.3 | 62 |

**Szakaszok** (a számítási idő %-ában):

- **SAM2 tracker:** sam2_propagate 63%, egyéb 17%, sam2_init_state 12%, detect_vitdet 8%, read_frames 1%
- **SAM 3D Body:** model 99%, fov_moge2 0%, egyéb 0%, read_frames 0%
- **GVHMR:** vitpose 56%, features_hmr2 30%, gvhmr 6%, camera_simplevo 4%, crop 2%, smplx_mesh 1%, egyéb 1%, read_frames 0%
- **WHAM:** features_hmr2 66%, vitpose 26%, wham 5%, camera_dpvo 2%, egyéb 1%, decode 1%, track_postprocess 0%
- **NLF:** model 94%, egyéb 5%, decode 1%
- **PromptHMR:** vitpose 49%, detect+track_sam2 20%, prompthmr 12%, egyéb 7%, camera_droid_slam 5%, post_optimization 3%, read_frames 1%, camera_spec_calib 1%, world_coords 1%, camera_naive 0%
- **CoMotion:** model 78%, postprocess 9%, egyéb 8%, decode 4%
- **SAM 3D Body (saját detektor):** detect+model 99%, fov_moge2 0%, egyéb 0%, read_frames 0%
- **GVHMR (saját tracker):** vitpose 50%, features_hmr2 27%, detect+track_yolo 8%, gvhmr 6%, camera_simplevo 5%, crop 2%, smplx_mesh 1%, egyéb 1%, read_frames 0%
- **WHAM (saját tracker):** features_hmr2 53%, detect+track+vitpose 38%, wham 5%, camera_dpvo 3%, decode 1%, egyéb 1%, track_postprocess 0%
- **NLF (saját detektor):** detect+model 95%, egyéb 4%, decode 1%

**Frame-enkénti késleltetés** (képenkénti / online modellek, az első 5 frame nélkül):

| Modell | p50 (ms) | p95 (ms) | +1 fő (ms) | alap (ms) |
|---|---|---|---|---|
| SAM 3D Body | 2748 | 2972 | – | – |
| NLF | 164 | 198 | – | – |
| CoMotion | 227 | 297 | -3.8 | 275 |
| SAM 3D Body (saját detektor) | 3140 | 3445 | 137.1 | 789 |
| NLF (saját detektor) | 165 | 209 | -55.6 | 1084 |

## teszt_video_mozgo

| Modell | ism. | s/frame | fps | RT-faktor | s/frame +SAM2 | RT +SAM2 | állandósult s/frame | RT állandósult | bemelegítés (s) | betöltés (s) | GPU csúcs (MiB) | RAM csúcs (MiB) | fő/frame | ms/fő |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SAM2 tracker | 3/3 | 0.860 (0.813–0.861) | 1.16 | 25.8× | – | – | – | – | – | 37 | 10255 | 10461 | 21.4 | 40 |
| SAM 3D Body | 3/3 | 3.096 (3.074–3.124) | 0.32 | 92.9× | 3.956 | 118.7× | 3.059 | 91.8× | 5 | 49 | 11082 | 7870 | 21.4 | 145 |
| GVHMR | 3/3 | 1.299 (1.297–1.316) | 0.77 | 39.0× | 2.159 | 64.8× | – | – | – | 37 | 7078 | 6254 | 20.6 | 63 |
| WHAM | 3/3 | 1.596 (1.579–1.622) | 0.63 | 47.9× | 2.456 | 73.7× | – | – | – | 32 | 9848 | 10845 | 20.6 | 78 |
| NLF | 3/3 | 0.740 (0.730–0.768) | 1.35 | 22.2× | 1.599 | 48.0× | 0.181 | 5.4× | 113 | 5 | 4536 | 8119 | 21.4 | 35 |
| PromptHMR | 3/3 | 1.939 (1.863–1.950) | 0.52 | 58.2× | – | – | – | – | – | 1 | 13160 | 14401 | 12.9 | 150 |
| CoMotion | 3/3 | 0.395 (0.377–0.397) | 2.53 | 11.8× | – | – | 0.238 | 7.1× | 12 | 13 | 3250 | 9052 | 10.3 | 39 |
| SAM 3D Body (saját detektor) | 3/3 | 3.202 (3.117–3.209) | 0.31 | 96.1× | – | – | 3.115 | 93.4× | 15 | 55 | 11879 | 7978 | 17.7 | 181 |
| GVHMR (saját tracker) | 3/3 | 0.831 (0.828–0.831) | 1.20 | 24.9× | – | – | – | – | – | 34 | 7240 | 6305 | 11.8 | 71 |
| WHAM (saját tracker) | 3/3 | 0.890 (0.859–0.922) | 1.12 | 26.7× | – | – | – | – | – | 32 | 9236 | 10899 | 8.5 | 104 |
| NLF (saját detektor) | 3/3 | 0.769 (0.753–0.835) | 1.30 | 23.1× | – | – | 0.167 | 5.0× | 122 | 5 | 3184 | 7814 | 13.3 | 58 |

**Szakaszok** (a számítási idő %-ában):

- **SAM2 tracker:** sam2_propagate 67%, egyéb 17%, sam2_init_state 9%, detect_vitdet 7%, read_frames 1%
- **SAM 3D Body:** model 99%, egyéb 0%, fov_moge2 0%, read_frames 0%
- **GVHMR:** vitpose 55%, features_hmr2 30%, gvhmr 7%, camera_simplevo 4%, crop 2%, smplx_mesh 1%, egyéb 1%, read_frames 0%
- **WHAM:** features_hmr2 65%, vitpose 26%, wham 5%, camera_dpvo 3%, egyéb 1%, decode 0%, track_postprocess 0%
- **NLF:** model 95%, egyéb 4%, decode 1%
- **PromptHMR:** vitpose 40%, detect+track_sam2 24%, prompthmr 14%, camera_droid_slam 8%, egyéb 8%, post_optimization 3%, read_frames 2%, camera_spec_calib 1%, world_coords 1%, camera_naive 0%
- **CoMotion:** model 75%, postprocess 16%, egyéb 6%, decode 3%
- **SAM 3D Body (saját detektor):** detect+model 99%, egyéb 0%, fov_moge2 0%, read_frames 0%
- **GVHMR (saját tracker):** vitpose 49%, features_hmr2 27%, detect+track_yolo 9%, gvhmr 6%, camera_simplevo 6%, crop 2%, smplx_mesh 1%, egyéb 1%, read_frames 0%
- **WHAM (saját tracker):** features_hmr2 48%, detect+track+vitpose 40%, wham 5%, camera_dpvo 5%, decode 1%, egyéb 1%, track_postprocess 0%
- **NLF (saját detektor):** detect+model 95%, egyéb 3%, decode 2%

**Frame-enkénti késleltetés** (képenkénti / online modellek, az első 5 frame nélkül):

| Modell | p50 (ms) | p95 (ms) | +1 fő (ms) | alap (ms) |
|---|---|---|---|---|
| SAM 3D Body | 3077 | 3661 | 106.9 | 781 |
| NLF | 181 | 229 | 16.3 | -79 |
| CoMotion | 237 | 324 | -0.8 | 257 |
| SAM 3D Body (saját detektor) | 3109 | 3653 | 106.7 | 1235 |
| NLF (saját detektor) | 167 | 200 | 1.1 | 158 |

⚠ = legalább egy ismétlésnél a GPU nem volt szabad az indításkor (más folyamat futott).

Megjegyzések:
- A PromptHMR a hálózatait a lépéseken belül tölti be, ezért nála a betöltési idő a szakaszokba számít bele (a s/frame így felülbecsült).
- A SAM 3D Body a MoGe-2 fókuszbecslést is maga futtatja (`fov_moge2` szakasz); a többiek a kész fókuszt kapják.
- A GPU-csúcs a teljes eszköz memóriája az indítás előtti üresjárati értékhez képest (a vGPU nem ad folyamatonkénti adatot); a CSV-ben a torch saját csúcsa (`torch_reserved_peak_mib`) is szerepel.
