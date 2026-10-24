# Futásidő-mérés – `smoke`

Renderelés nélkül; a s/frame a modellbetöltés nélküli idő osztva a frame-ek számával. RT-faktor = s/frame × 30 fps (1,0 = valós idő; 10 = tízszer lassabb a valós időnél). A `+SAM2` oszlop a SAM2-trackeket használó modelleknél a tracker idejét is tartalmazza. Medián az ismétlésekből, zárójelben min–max. **Állandósult s/frame:** a frame-enkénti idők mediánja, vagyis a bemelegítés (TorchScript-optimalizálás, cuDNN-hangolás az első frame-eken és új bemeneti méreteknél) nélkül; ez számít élő futtatásnál. Csak a frame-enként mért (képenkénti / online) modelleknél van. **Bemelegítés:** amennyivel a frame-ek összideje több, mint állandósult s/frame × frame-szám. **ms/fő:** s/frame osztva a feldolgozott fő/frame-mel; a különböző trackerek más-más számú embert adnak, ezért a s/frame önmagában nem összevethető.

## smoke30

| Modell | ism. | s/frame | fps | RT-faktor | s/frame +SAM2 | RT +SAM2 | állandósult s/frame | RT állandósult | bemelegítés (s) | betöltés (s) | GPU csúcs (MiB) | RAM csúcs (MiB) | fő/frame | ms/fő |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SAM2 tracker | 1/1 | 0.894 (0.894–0.894) | 1.12 | 26.8× | – | – | – | – | – | 30 | 10253 | 6866 | 18.3 | 49 |
| SAM 3D Body | 1/1 | 2.843 (2.843–2.843) | 0.35 | 85.3× | 3.737 | 112.1× | 2.480 | 74.4× | 8 | 45 | 10765 | 7869 | 17.7 | 161 |
| GVHMR | 1/1 | 1.354 (1.354–1.354) | 0.74 | 40.6× | 2.248 | 67.4× | – | – | – | 29 | 6900 | 6256 | 17.0 | 80 |
| WHAM | 1/1 | 1.802 (1.802–1.802) | 0.56 | 54.0× | 2.696 | 80.9× | – | – | – | 36 | 8361 | 10688 | 17.0 | 106 |
| NLF | 1/1 | 4.184 (4.184–4.184) | 0.24 | 125.5× | 5.078 | 152.3× | 0.162 | 4.9× | 113 | 5 | 3046 | 7160 | 17.7 | 237 |
| PromptHMR | 1/1 | 5.110 (5.110–5.110) | 0.20 | 153.3× | – | – | – | – | – | 1 | 10390 | 8581 | 22.0 | 232 |
| CoMotion | 1/1 | 0.801 (0.801–0.801) | 1.25 | 24.0× | – | – | 0.233 | 7.0× | 10 | 15 | 3246 | 5626 | 17.5 | 46 |
| SAM 3D Body (saját detektor) | 1/1 | 3.589 (3.589–3.589) | 0.28 | 107.7× | – | – | 3.277 | 98.3× | 7 | 45 | 11879 | 7543 | 18.5 | 194 |
| GVHMR (saját tracker) | 1/1 | 1.030 (1.030–1.030) | 0.97 | 30.9× | – | – | – | – | – | 32 | 7064 | 6287 | 10.0 | 103 |
| WHAM (saját tracker) | 1/1 | 1.058 (1.058–1.058) | 0.95 | 31.7× | – | – | – | – | – | 29 | 8730 | 10806 | 10.0 | 106 |
| NLF (saját detektor) | 1/1 | 4.655 (4.655–4.655) | 0.21 | 139.6× | – | – | 0.179 | 5.4× | 127 | 5 | 3043 | 7127 | 15.3 | 304 |

**Szakaszok** (a számítási idő %-ában):

- **SAM2 tracker:** sam2_propagate 34%, sam2_init_state 31%, egyéb 28%, detect_vitdet 7%, read_frames 0%
- **SAM 3D Body:** model 97%, fov_moge2 3%, egyéb 0%, read_frames 0%
- **GVHMR:** vitpose 46%, features_hmr2 23%, gvhmr 21%, camera_simplevo 4%, crop 2%, smplx_mesh 2%, egyéb 1%, read_frames 0%
- **WHAM:** features_hmr2 48%, vitpose 38%, wham 9%, camera_dpvo 2%, egyéb 1%, decode 1%, track_postprocess 0%
- **NLF:** model 94%, egyéb 6%, decode 0%
- **PromptHMR:** vitpose 30%, prompthmr 23%, detect+track_sam2 14%, egyéb 12%, post_optimization 8%, camera_droid_slam 7%, camera_spec_calib 3%, world_coords 1%, read_frames 1%, camera_naive 0%
- **CoMotion:** model 69%, egyéb 20%, postprocess 8%, decode 3%
- **SAM 3D Body (saját detektor):** detect+model 98%, fov_moge2 2%, egyéb 0%, read_frames 0%
- **GVHMR (saját tracker):** vitpose 34%, detect+track_yolo 20%, features_hmr2 18%, gvhmr 16%, camera_simplevo 6%, egyéb 3%, smplx_mesh 1%, crop 1%, read_frames 0%
- **WHAM (saját tracker):** features_hmr2 48%, detect+track+vitpose 38%, wham 8%, camera_dpvo 3%, egyéb 1%, decode 1%, track_postprocess 0%
- **NLF (saját detektor):** detect+model 95%, egyéb 5%, decode 0%

**Frame-enkénti késleltetés** (képenkénti / online modellek, az első 5 frame nélkül):

| Modell | p50 (ms) | p95 (ms) | +1 fő (ms) | alap (ms) |
|---|---|---|---|---|
| SAM 3D Body | 2477 | 3851 | – | – |
| NLF | 162 | 676 | – | – |
| CoMotion | 231 | 280 | -1.8 | 263 |
| SAM 3D Body (saját detektor) | 3265 | 3569 | – | – |
| NLF (saját detektor) | 176 | 1585 | – | – |

⚠ = legalább egy ismétlésnél a GPU nem volt szabad az indításkor (más folyamat futott).

Megjegyzések:
- A PromptHMR a hálózatait a lépéseken belül tölti be, ezért nála a betöltési idő a szakaszokba számít bele (a s/frame így felülbecsült).
- A SAM 3D Body a MoGe-2 fókuszbecslést is maga futtatja (`fov_moge2` szakasz); a többiek a kész fókuszt kapják.
- A GPU-csúcs a teljes eszköz memóriája az indítás előtti üresjárati értékhez képest (a vGPU nem ad folyamatonkénti adatot); a CSV-ben a torch saját csúcsa (`torch_reserved_peak_mib`) is szerepel.
