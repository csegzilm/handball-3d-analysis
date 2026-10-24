"""Emberek (és labda) példányszegmentálása, egyszerű követése és a pályán lévők kiválasztása."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import in_court

PERSON, BALL = 0, 32


class Segmenter:
    """YOLO példányszegmentáló (ultralytics) – teljes felbontású maszkokkal."""

    def __init__(self, weights, device=0, conf=0.25, imgsz=1280):
        import cv2
        n_threads = cv2.getNumThreads()
        from ultralytics import YOLO
        # az ultralytics importáláskor egyszálúra állítja az OpenCV-t (cv2.setNumThreads(0)),
        # ami a SIFT-et többszörösére lassítaná -> visszaállítjuk
        cv2.setNumThreads(n_threads)
        self.model = YOLO(weights)
        self.device, self.conf, self.imgsz = device, conf, imgsz

    def __call__(self, frame):
        r = self.model.predict(frame, classes=[PERSON, BALL], conf=self.conf, imgsz=self.imgsz,
                               device=self.device, retina_masks=True, verbose=False)[0]
        dets = []
        if r.masks is None:
            return dets
        # a küszöbölés még a GPU-n: a teljes felbontású float maszkok másolása nagyon lassú
        masks = (r.masks.data > 0.5).cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        for m, b, c, s in zip(masks, boxes, cls, conf):
            dets.append(dict(mask=m, box=b, cls=int(c), conf=float(s), track_id=None))
        return dets


def _iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


class IoUTracker:
    """Minimális IoU-alapú követő (Hungarian párosítás), csak személyekre.

    Nem kell hozzá extra csomag; a cél csak az, hogy egy játékos rövid ideig
    (pl. ugrás, takarás) megtartsa az azonosítóját a hiszterézishez.
    """

    def __init__(self, iou_thr=0.3, max_age=15):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks = {}      # id -> (box, utoljára látott frame)
        self.next_id = 0

    def update(self, dets, frame_idx):
        persons = [d for d in dets if d['cls'] == PERSON]
        self.tracks = {k: v for k, v in self.tracks.items() if frame_idx - v[1] <= self.max_age}
        ids = list(self.tracks)
        matched = set()
        if persons and ids:
            iou = _iou(np.array([d['box'] for d in persons]), np.array([self.tracks[k][0] for k in ids]))
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.iou_thr:
                    persons[r]['track_id'] = ids[c]
                    matched.add(r)
        for i, d in enumerate(persons):
            if i not in matched:
                d['track_id'] = self.next_id
                self.next_id += 1
            self.tracks[d['track_id']] = (d['box'], frame_idx)
        return dets


class OnCourtFilter:
    """Eldönti, mely detekciók tartoznak a pályán zajló játékhoz.

    Egy személy akkor marad meg, ha a *talppontja* (a befoglaló doboz alsó
    közepe) a pályasíkra visszavetítve a pályán van (+ ráhagyás). Így a vonalon
    túllógó test is látszik, a padon ülők és a nézők viszont nem.
    Hiszterézis: ha egy követett személy az utolsó `hold` képkockán belül a
    pályán volt, és most is legfeljebb `hold_margin` méterre van tőle, akkor is
    megtartjuk (felugrás – ilyenkor a talppont „távolabbra” vetül –, rövid
    kilépés, detektálási zaj). A távolabb lévőket (pl. cserepad) nem, még ha
    az azonosítójuk korábban a pályán is volt (ID-csere a követésben).
    """

    def __init__(self, margin=0.5, hold=15, hold_margin=2.0):
        self.margin, self.hold, self.hold_margin = margin, hold, hold_margin
        self.last_on = {}

    def __call__(self, dets, H, frame_idx, shape):
        h = shape[0]
        H_inv = np.linalg.inv(H)
        persons = [d for d in dets if d['cls'] == PERSON]
        feet = np.array([[(d['box'][0] + d['box'][2]) / 2, min(d['box'][3], h - 1)] for d in persons])
        on = in_court(H_inv, feet, self.margin) if len(persons) else []
        near = in_court(H_inv, feet, self.hold_margin) if len(persons) else []
        for d, o, nr, ft in zip(persons, on, near, feet):
            tid = d['track_id']
            if o and tid is not None:
                self.last_on[tid] = frame_idx
            recent = tid is not None and frame_idx - self.last_on.get(tid, -10 ** 9) <= self.hold
            d['on_court'] = bool(o) or (recent and bool(nr))
            d['foot'] = ft
        for d in dets:
            if d['cls'] == BALL:
                d['on_court'] = True    # a labda a levegőben a pálya fölött is lehet
        return dets
