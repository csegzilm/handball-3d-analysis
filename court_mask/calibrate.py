"""Egyszeri pályakalibráció egy referenciaképre.

Bemenet: egy videó + képkockaindex, és egy JSON fájl néhány (legalább 4, nem
egy egyenesre eső) pont-megfeleltetéssel pályakoordináták (méter) és
képkoordináták (pixel) között. A kezdeti homográfiát ezután automatikusan
finomítjuk a festett vonalakhoz (6 m, 9 m, oldalvonal, felezővonal), így a
kézzel megadott pontoknak csak néhány pixel pontosnak kell lenniük.

A kimeneti kalibráció ugyanarról a kameráról / csarnokról készült más
videókhoz is használható: a maszkoló szkript az első képkockát automatikusan
a referenciaképekhez illeszti, és követés közben is rendszeresen hozzájuk
igazít (relokalizáció), hogy a sodródás ne gyűljön fel. Mozgó kameránál
érdemes mindkét kapuról felvenni egy-egy referencianézetet (--append).

Példa:
    python -m court_mask.calibrate --video ../resources/teszt_video_short.mp4 \\
        --frame 0 --points calib/hall_points.json --out calib/hall.json
    # második referencianézet a másik kapunál (ajánlott mozgó kameránál):
    python -m court_mask.calibrate --video ../resources/teszt_video_mozgo.mp4 \\
        --frame 216 --points calib/hall_points_far.json --out calib/hall.json --append
    # további nézet (pl. a pálya közepe) kézi pontok nélkül: a meglévő referenciákból
    # becsül, majd a festett vonalakhoz igazít – az ellenőrző képet érdemes megnézni!
    python -m court_mask.calibrate --video ../resources/teszt_video_short.mp4 \\
        --frame 300 --out calib/hall.json --append
"""

import argparse
import json
import os

import cv2
import numpy as np

from . import geometry as g


def read_frame(video, idx):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'Nem olvasható a(z) {idx}. képkocka: {video}')
    return frame


def auto_init(frame, calib_path):
    """Kezdeti court->kép H a meglévő referenciaképekhez való képillesztésből."""
    from .camera_tracker import CameraTracker
    calib = json.load(open(calib_path))
    base = os.path.dirname(os.path.abspath(calib_path))
    refs = [dict(image=cv2.imread(os.path.join(base, r['image'])), H=np.array(r['H_court_to_image']))
            for r in calib['references']]
    return CameraTracker(refs).init(frame)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True)
    ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--points',
                    help='JSON: [{"court": [x, y], "image": [u, v], "name": "..."}, ...]. '
                         'Ha hiányzik (csak --append mellett), a kezdeti becslés a meglévő '
                         'referenciákhoz való képillesztésből jön.')
    ap.add_argument('--out', required=True, help='kimeneti kalibrációs JSON')
    ap.add_argument('--no-refine', action='store_true', help='ne finomítson a festett vonalakhoz')
    ap.add_argument('--anchor-px', type=float, default=5.0,
                    help='a kézi pontok várható pontatlansága (px) a vonal-finomítás során')
    ap.add_argument('--append', action='store_true',
                    help='új referencianézet hozzáadása egy meglévő kalibrációhoz (pl. a másik kapuhoz)')
    args = ap.parse_args()

    frame = read_frame(args.video, args.frame)
    if args.points:
        pts = json.load(open(args.points))
        court = np.array([p['court'] for p in pts], np.float32)
        img = np.array([p['image'] for p in pts], np.float32)
        if len(pts) < 4:
            raise SystemExit('Legalább 4 pont kell.')
        H0, _ = cv2.findHomography(court, img, 0)
        H0 = g.normalize_h(H0, frame.shape)
        err0 = np.linalg.norm(g.project(H0, court) - img, axis=1)
        print(f'Kezdeti illesztés: pontonkénti hiba (px): {np.round(err0, 1).tolist()}')
        anchors = (court, img)
        schedules = ((40.0, 15.0, 6.0), (15.0, 6.0), (6.0,))
    else:
        if not (args.append and os.path.exists(args.out)):
            raise SystemExit('Pontok nélkül csak egy meglévő kalibráció bővíthető (--append).')
        H0, n = auto_init(frame, args.out)
        print(f'Kezdeti becslés a meglévő referenciákból ({n} inlier).')
        pts, img, anchors = [], np.zeros((0, 2)), None
        # a képillesztésből jövő becslés pontatlanabb lehet: szélesebb befogási tartomány
        schedules = ((120.0, 40.0, 15.0, 6.0), (40.0, 15.0, 6.0), (15.0, 6.0))

    H = H0
    if not args.no_refine:
        H, info = g.refine_homography(frame, H0, schedules=schedules, anchors=anchors,
                                      anchor_px=args.anchor_px, region_margin=4.0)
        print(f"Vonal-finomítás: költség {info['cost0']:.1f} -> {info['cost']:.1f} px^2, "
              f"2 px-en belüli modellvonal-pontok: {100 * info['inlier_frac']:.0f}%")
        if anchors is not None:
            err = np.linalg.norm(g.project(H, anchors[0]) - anchors[1], axis=1)
            print(f'A kézi pontok eltérése a finomított modelltől (px): {np.round(err, 1).tolist()}')

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.out))[0]
    calib = dict(references=[])
    if args.append and os.path.exists(args.out):
        calib = json.load(open(args.out))
    k = len(calib['references'])
    ref_name = f'{stem}_ref{k}.jpg'
    cv2.imwrite(os.path.join(out_dir, ref_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    calib['references'].append(dict(
        image=ref_name, image_size=[frame.shape[1], frame.shape[0]], H_court_to_image=H.tolist(),
        source_video=os.path.abspath(args.video), source_frame=args.frame, points=pts))
    json.dump(calib, open(args.out, 'w'), indent=2, ensure_ascii=False)

    vis = g.draw_court(frame.copy(), H, (0, 255, 255), 2)
    for (u, v) in img:
        cv2.circle(vis, (int(u), int(v)), 6, (0, 0, 255), 2)
    vis_path = os.path.join(out_dir, f'{stem}_ref{k}_check.jpg')
    cv2.imwrite(vis_path, vis)
    print(f'Mentve: {args.out}\nEllenőrző kép (sárga = modell, piros = kézi pontok): {vis_path}')


if __name__ == '__main__':
    main()
