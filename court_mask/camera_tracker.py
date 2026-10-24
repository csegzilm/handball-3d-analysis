"""Mozgó kamera követése képkockák közötti homográfiával.

A teljes kép jellemzőpontjait használjuk (a játékosok kizárva). Tisztán forgó
kameránál ez egzakt; ha a kamera el is mozdul (parallaxis), a láncolt becslés
fokozatosan sodródik. Ezért:
  - minden képkockát a legutóbbi *kulcskockához* illesztünk (nem az előzőhöz),
    és csak akkor veszünk fel új kulcskockát, ha az illeszkedés már gyenge;
  - rendszeresen megpróbáljuk a képkockát közvetlenül a kalibrált
    *referenciaképekhez* illeszteni (relokalizáció) – ha sikerül, a sodródás
    nullázódik.
(`floor_margin` megadásával csak a pálya környékén keresnénk pontot, de a
fényes padló tükröződései miatt ez a gyakorlatban rosszabb.)
"""

import cv2
import numpy as np

from .geometry import court_mask_from_h, normalize_h


class CameraTracker:
    def __init__(self, refs, scale=0.5, min_inliers=60, rekey_inliers=250, reloc_inliers=150,
                 nfeatures=4000, floor_margin=None):
        """`refs`: lista {'image': BGR kép, 'H': court->kép homográfia} elemekkel."""
        self.refs = refs
        self.scale = scale
        self.min_inliers = min_inliers
        self.rekey_inliers = rekey_inliers
        self.reloc_inliers = reloc_inliers
        self.floor_margin = floor_margin
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
        self.key = None          # (kp_xy, desc, H) – a kulcskocka
        self.prev = None         # (kp_xy, desc, H) – az előző képkocka
        self.n_rekeys = 0
        self.n_relocs = 0
        for ref in self.refs:
            ref['feat'] = self._features(ref['image'])

    def _features(self, frame, ignore_mask=None, H=None):
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        m = np.full(frame.shape[:2], 255, np.uint8)
        if H is not None and self.floor_margin is not None:
            m = court_mask_from_h(H, frame.shape, margin=self.floor_margin)
        if ignore_mask is not None:
            m[ignore_mask > 0] = 0
        m = cv2.resize(m, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        kp, desc = self.sift.detectAndCompute(gray, m)
        xy = np.array([k.pt for k in kp], np.float32) / self.scale
        return xy, desc

    def _match(self, a, b):
        """a -> b képpont-homográfia és az inlierek száma."""
        xa, da = a[0], a[1]
        xb, db = b[0], b[1]
        if da is None or db is None or len(xa) < 8 or len(xb) < 8:
            return None, 0
        knn = self.matcher.knnMatch(da, db, k=2)
        good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            return None, 0
        src = xa[[m.queryIdx for m in good]]
        dst = xb[[m.trainIdx for m in good]]
        H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.999)
        if H is None:
            return None, 0
        return H, int(inl.sum())

    def _relocalize(self, f, shape):
        """A legjobban illeszkedő referencia alapján számolt court->kép H (vagy None)."""
        best = (None, 0)
        for ref in self.refs:
            H_rf, n = self._match(ref['feat'], f)
            if H_rf is not None and n > best[1]:
                best = (normalize_h(H_rf @ ref['H'], shape), n)
        return best

    def _set_key(self, f, H):
        self.prev = (f[0], f[1], H)
        self.key = self.prev

    def init(self, frame, ignore_mask=None):
        """Kezdés: az első képkocka illesztése a referenciaképekhez."""
        f = self._features(frame, ignore_mask)
        H, n = self._relocalize(f, frame.shape)
        if H is None or n < self.min_inliers:
            raise RuntimeError(f'Nem sikerült egyik referenciaképhez sem illeszteni (inlierek: {n}). '
                               'Kalibrálj erre a nézetre is (court_mask.calibrate --append).')
        self._set_key(f, H)
        return H, n

    def update(self, frame, ignore_mask=None, try_reloc=False):
        """A court->kép homográfia a következő képkockára.

        Visszatér: (H, inlierek, állapot), ahol állapot: 'track', 'reloc' vagy 'lost'.
        """
        f = self._features(frame, ignore_mask)
        if try_reloc:
            H, n = self._relocalize(f, frame.shape)
            if H is not None and n >= self.reloc_inliers:
                self._set_key(f, H)
                self.n_relocs += 1
                return H, n, 'reloc'
        H_kf, n = self._match(self.key, f)
        if (H_kf is None or n < self.rekey_inliers) and self.prev is not self.key:
            # a kulcskocka már túl messze van: az előző képkocka lesz az új kulcskocka
            self.key = self.prev
            self.n_rekeys += 1
            H_kf, n = self._match(self.key, f)
        if H_kf is None or n < self.min_inliers:
            # nem sikerült (pl. vágás a felvételben): megtartjuk az előző becslést
            H = self.prev[2]
            self.prev = (f[0], f[1], H)
            return H, n, 'lost'
        H = normalize_h(H_kf @ self.key[2], frame.shape)
        self.prev = (f[0], f[1], H)
        return H, n, 'track'

    def set_current_as_key(self, H):
        """Az aktuális képkocka legyen kulcskocka egy (pl. vonalakhoz finomított) H-val."""
        self._set_key(self.prev, H)
