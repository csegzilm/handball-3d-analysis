"""A kézilabdapályán kívüli terület kimaszkolása videón.

Megtartja:
  - a pálya területét (a pályamodell vetítése a kalibrált + követett homográfiával),
  - a két kaput (kapuváz + háló; 3D doboz vetítése a homográfiából becsült kamerával),
  - minden olyan személyt (teljes szegmentálási maszkkal), akinek a talppontja a pályán
    van – így a pályavonalon *túllógó* testrészek (pl. a túlsó oldalvonalnál álló
    játékos feje) sem vágódnak le, a padon ülők, edzők és nézők viszont igen,
  - a labdát (ha detektálva van), mivel a levegőben a pálya fölött is lehet.

Lépések képkockánként:
  1. személyek/labda szegmentálása (YOLO-seg) + egyszerű IoU-követés,
  2. kameramozgás követése (SIFT + homográfia, kulcskockákkal; a játékosok kizárva),
     rendszeres relokalizációval a kalibrált referenciaképekhez (a sodródás ellen),
  3. időnként kis finomítás a festett pályavonalakhoz,
  4. maszk = pálya ∪ kapuk ∪ pályán lévő személyek ∪ labda.

Példa:
    python -m court_mask.mask_video --video ../resources/teszt_video_mozgo.mp4 \\
        --calib calib/hall.json --out outputs/mozgo_masked.mp4 --debug-out outputs/mozgo_debug.mp4
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from . import geometry as g
from .camera_tracker import CameraTracker
from .players import BALL, IoUTracker, OnCourtFilter, Segmenter

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(__file__), '..', 'weights', 'yolo11x-seg.pt')


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True)
    ap.add_argument('--calib', required=True, help='a court_mask.calibrate kimenete')
    ap.add_argument('--out', required=True, help='kimaszkolt videó')
    ap.add_argument('--mask-out', help='opcionális: a bináris maszk videóként')
    ap.add_argument('--debug-out', help='opcionális: vizualizáció (pályamodell, talppontok, döntések)')
    ap.add_argument('--homography-out', help='opcionális: képkockánkénti court->kép homográfiák (.npy)')
    ap.add_argument('--fill', default='black', choices=['black', 'gray', 'blur', 'dim'],
                    help='mivel töltse ki a kimaszkolt részt')
    ap.add_argument('--court-margin', type=float, default=0.3,
                    help='ráhagyás a pálya körül méterben (a vonalak/talpak miatt)')
    ap.add_argument('--foot-margin', type=float, default=0.3,
                    help='a talppont legfeljebb ennyivel (m) lehet a pályán kívül')
    ap.add_argument('--hold', type=int, default=15,
                    help='ennyi képkockáig marad meg egy játékos, miután elhagyta a pályát...')
    ap.add_argument('--hold-margin', type=float, default=2.0,
                    help='...ha legfeljebb ennyi méterre van a pályától')
    ap.add_argument('--no-goals', action='store_true', help='a kapukat ne tartsa meg')
    ap.add_argument('--reloc-every', type=int, default=5,
                    help='ennyi képkockánként próbál a referenciaképekhez illeszteni (0 = soha)')
    ap.add_argument('--refine-every', type=int, default=10,
                    help='ennyi képkockánként igazít a festett vonalakhoz (0 = soha)')
    ap.add_argument('--weights', default=DEFAULT_WEIGHTS)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--device', default='0')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--max-frames', type=int, default=0)
    return ap.parse_args()


def load_references(path, W, H):
    """A kalibrált referencianézetek, a videó felbontására skálázva."""
    calib = json.load(open(path))
    base = os.path.dirname(os.path.abspath(path))
    refs = []
    for r in calib['references']:
        img = cv2.imread(os.path.join(base, r['image']))
        if img is None:
            raise SystemExit(f"Nem található a referenciakép: {r['image']}")
        Hr = np.array(r['H_court_to_image'], float)
        if img.shape[:2] != (H, W):
            # a kalibráció más felbontáson készült: a homográfiát átskálázzuk
            Hr = np.diag([W / img.shape[1], H / img.shape[0], 1.0]) @ Hr
            img = cv2.resize(img, (W, H))
        refs.append(dict(image=img, H=Hr))
    return refs


def apply_fill(frame, keep, mode):
    """A maszkon kívüli rész kitöltése (cv2-műveletekkel – a bool indexelés lassú)."""
    if mode == 'black':
        return cv2.bitwise_and(frame, frame, mask=keep)
    if mode == 'gray':
        bg = np.full_like(frame, 128)
    elif mode == 'dim':
        bg = cv2.convertScaleAbs(frame, alpha=0.25)
    else:  # blur
        small = cv2.resize(frame, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
        bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (frame.shape[1], frame.shape[0]))
    return cv2.copyTo(frame, keep, bg)


def draw_debug(frame, keep, H, dets, info):
    vis = apply_fill(frame, keep, 'dim')
    g.draw_court(vis, H, (0, 255, 255), 2)
    for d in dets:
        x1, y1, x2, y2 = d['box'].astype(int)
        col = (0, 220, 0) if d.get('on_court') else (0, 0, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        if d['cls'] != BALL and d.get('foot') is not None:
            cv2.circle(vis, tuple(np.round(d['foot']).astype(int)), 6, col, -1)
            cv2.putText(vis, str(d['track_id']), (x1, y1 - 4), 0, 0.6, col, 2)
    cv2.putText(vis, info, (20, 40), 0, 1.0, (255, 255, 255), 2)
    return vis


def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'Nem nyitható meg: {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, Hh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    refs = load_references(args.calib, W, Hh)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(args.out, fourcc, fps, (W, Hh))
    mask_writer = cv2.VideoWriter(args.mask_out, fourcc, fps, (W, Hh), False) if args.mask_out else None
    dbg_writer = cv2.VideoWriter(args.debug_out, fourcc, fps, (W, Hh)) if args.debug_out else None

    device = int(args.device) if args.device.isdigit() else args.device
    seg = Segmenter(args.weights, device=device, conf=args.conf, imgsz=args.imgsz)
    trk = IoUTracker(max_age=args.hold)
    on_court = OnCourtFilter(margin=args.foot_margin, hold=args.hold, hold_margin=args.hold_margin)
    cam = CameraTracker(refs)

    Hs = []
    i, t0 = 0, time.time()
    n_refined = 0
    while True:
        if args.max_frames and i >= args.max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        idx = args.start + i

        dets = trk.update(seg(frame), idx)
        person_mask = np.zeros((Hh, W), np.uint8)
        for d in dets:
            person_mask[d['mask']] = 255
        ignore = cv2.dilate(person_mask, np.ones((15, 15), np.uint8))

        # --- kamera / pálya homográfia ---
        if i == 0:
            H, n_inl = cam.init(frame, ignore)
            state = 'reloc'
        else:
            try_reloc = args.reloc_every > 0 and i % args.reloc_every == 0
            H, n_inl, state = cam.update(frame, ignore, try_reloc)
            if state == 'lost':
                print(f'[{idx}] figyelem: a kamerakövetés nem sikerült, az előző becslést használom')
        if args.refine_every > 0 and i % args.refine_every == 0:
            # kis korrekció a festett vonalakhoz; a priorral nem ugorhat messzire
            H2, info = g.refine_homography(frame, H, schedules=((12.0, 5.0),), prior_px=25.0,
                                           exclude_mask=ignore, region_margin=1.0)
            if info['improved'] and info['inlier_frac'] >= 0.4 and info['shift_px'] < 25:
                H = H2
                cam.set_current_as_key(H)
                n_refined += 1
        Hs.append(H)

        # --- maszk összeállítása ---
        keep = g.court_mask_from_h(H, frame.shape, margin=args.court_margin)
        if not args.no_goals:
            keep |= g.goal_mask(g.camera_from_homography(H, frame.shape), frame.shape)
        dets = on_court(dets, H, idx, frame.shape)
        for d in dets:
            if d.get('on_court'):
                m = d['mask'].astype(np.uint8) * 255
                if d['cls'] == BALL:
                    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
                keep |= m
        # apró lyukak / szegélyek a maszkok között
        keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        writer.write(apply_fill(frame, keep, args.fill))
        if mask_writer is not None:
            mask_writer.write(keep)
        if dbg_writer is not None:
            n_on = sum(1 for d in dets if d.get('on_court') and d['cls'] != BALL)
            n_all = sum(1 for d in dets if d['cls'] != BALL)
            dbg_writer.write(draw_debug(frame, keep, H, dets,
                                        f'frame {idx}  {state} ({n_inl})  persons kept {n_on}/{n_all}'))

        i += 1
        if i % 100 == 0:
            el = time.time() - t0
            print(f'{i}/{n_total - args.start} képkocka, {i / el:.1f} fps, '
                  f'kulcskocka-váltások: {cam.n_rekeys}, relokalizációk: {cam.n_relocs}, '
                  f'vonal-finomítások: {n_refined}', flush=True)

    for w in (writer, mask_writer, dbg_writer):
        if w is not None:
            w.release()
    if args.homography_out:
        np.save(args.homography_out, np.array(Hs))
    print(f'Kész: {i} képkocka, {time.time() - t0:.0f} s. Kimenet: {args.out}')


if __name__ == '__main__':
    main()
