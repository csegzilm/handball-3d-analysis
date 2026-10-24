"""Homográfia- és kamerageometriai segédfüggvények."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import court_model as cm


def project(H, pts):
    """Síkbeli pontok (N x 2) vetítése a H homográfiával."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def normalize_h(H, shape=(1080, 1920)):
    """Skála és előjel rögzítése: a képközéppont pályabeli ősképére w > 0 legyen.

    (A H / H[2, 2] normalizálás itt hibás lenne: ha a pálya origója a kamera mögé
    esik, H[2, 2] < 0, és az osztás megfordítaná az előjelet.)
    """
    h, w = shape[:2]
    q = np.linalg.solve(H, np.array([w / 2, h / 2, 1.0]))
    q = q / q[2]
    H = H / np.linalg.norm(H)
    return H if H[2] @ q > 0 else -H


def project_w(H, pts):
    """Mint `project`, de a homogén w-t is visszaadja (w <= 0: a kamera mögött van)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    w = ph[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = ph[:, :2] / w[:, None]
    return uv, w


def _clip_halfplane(poly, a):
    """Sutherland–Hodgman: a sokszög azon része, ahol a·[x, y, 1] >= 0."""
    if len(poly) == 0:
        return poly
    s = np.c_[poly, np.ones(len(poly))] @ a
    out = []
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        pi, pj, si, sj = poly[i], poly[j], s[i], s[j]
        if si >= 0:
            out.append(pi)
        if (si >= 0) != (sj >= 0):
            t = si / (si - sj)
            out.append(pi + t * (pj - pi))
    return np.array(out).reshape(-1, 2)


def visible_court_polygon(H, shape, margin=0.0, pad=0.05):
    """A pálya azon része képkoordinátákban, amely a kamera előtt és a kép (kissé
    kibővített) területén belül van.

    A kamera a pálya fölött van, így a pálya egy része a kamera *mögé* eshet; ezeket
    a pontokat a homográfia „átfordítva” a képre vetítené. Ezért még a vetítés előtt,
    pályakoordinátákban vágunk a w > 0 és a képhatár félsíkjaival (ezek a homogén
    koordinátákban lineárisak).
    """
    h, w = shape[:2]
    mx, my = pad * w, pad * h
    r0, r1, r2 = H[0], H[1], H[2]
    eps = 1e-6 * np.linalg.norm(r2)
    planes = [
        r2 - np.array([0, 0, eps]),         # w > 0 (a kamera előtt)
        r0 + mx * r2,                       # u >= -mx
        (w + mx) * r2 - r0,                 # u <= w + mx
        r1 + my * r2,                       # v >= -my
        (h + my) * r2 - r1,                 # v <= h + my
    ]
    poly = cm.court_polygon(margin)
    for a in planes:
        poly = _clip_halfplane(poly, a)
        if len(poly) < 3:
            return np.zeros((0, 2))
    return project(H, poly)


def court_mask_from_h(H, shape, margin=0.0):
    """A pálya (opcionális méteres ráhagyással) bináris maszkja a képen."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    poly = visible_court_polygon(H, shape, margin)
    if len(poly) >= 3:
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    return mask


def in_court(H_inv, img_pts, margin=0.0):
    """Igaz azokra a képpontokra, amelyek a pályasíkra visszavetítve a pályán vannak."""
    if len(img_pts) == 0:
        return np.zeros(0, bool)
    c = project(H_inv, img_pts)
    return (np.abs(c[:, 0]) <= cm.HALF_L + margin) & (np.abs(c[:, 1]) <= cm.HALF_W + margin)


# ---------------------------------------------------------------------------
# Vonaldetektálás és chamfer-alapú homográfia-finomítás
# ---------------------------------------------------------------------------

def line_masks(frame):
    """Festett pályavonalak bináris maszkjai, típus szerint külön.

      - 'dark': vékony sötét vonalak (a sötétvörös 6 m / 9 m / 7 m) -> black-hat az L-en,
      - 'pink': vékony rózsaszín vonalak (oldalvonal, felezővonal) -> top-hat az a*-on.
    A külön csatornák miatt pl. a sötét logók nem vonzzák a rózsaszín modellvonalakat.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    a = lab[..., 1].astype(np.int16) - 128
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dark = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k) > 35
    a8 = np.clip(a + 64, 0, 255).astype(np.uint8)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    pink = (cv2.morphologyEx(a8, cv2.MORPH_TOPHAT, k2) > 6) & (a > 6)
    return {'dark': dark.astype(np.uint8) * 255, 'pink': pink.astype(np.uint8) * 255}


# Csak a biztosan festett, jól látható vonalakat használjuk az illesztéshez, a
# vonal színe szerint csoportosítva. (A pad felőli oldalvonal és a gólvonalak
# ebben a csarnokban csak színhatárok, ezért kimaradnak.)
REFINE_LINES = {
    'pink': ('sideline_neg', 'center_line'),
    'dark': ('6m_pos', '6m_neg', '9m_pos', '9m_neg', '7m_pos', '7m_neg'),
}


def refine_homography(frame, H0, lines=REFINE_LINES,
                      schedules=((40.0, 15.0, 6.0), (15.0, 6.0), (6.0,)),
                      prior_px=0.0, exclude_mask=None, region_margin=2.0,
                      anchors=None, anchor_px=5.0):
    """H0 finomítása úgy, hogy a modellvonalak a detektált vonalpixelekre essenek
    (csonkolt chamfer-távolság, durvától a finom felé). Több csonkolási ütemtervet
    is kipróbálunk, és a legkisebb végső költségűt tartjuk meg – a durva lépés
    néha zavaró struktúrák (logók, játékosok) felé húz.

    A homográfiát 4 kontrollpont képbeli helyzetével paraméterezzük (8 paraméter,
    pixelben), ami jól kondicionált optimalizálást ad. `prior_px` > 0 esetén a
    kontrollpontok elmozdulását is bünteti (pl. követés közbeni finomításhoz).
    `exclude_mask`: itt nem keresünk vonalat (pl. játékosok maszkja).
    `anchors`: opcionális (court_pts, image_pts) kézi pontpárok; ezek eltérését
    `anchor_px` szórással büntetjük (kalibrációnál a pontok rögzítenek, a vonalak finomítanak).
    Visszatér: (H, info), ahol info: improved, cost0/cost (a legfinomabb csonkolással
    mért átlagos négyzetes távolság, px^2), inlier_frac (a látható modellpontok
    hányada, amely 2 px-en belül van egy detektált vonalhoz), shift_px.
    """
    h, w = frame.shape[:2]
    # csak a pálya környékén keresünk vonalat (háló, nézőtér, reklámok kizárva)
    region = court_mask_from_h(H0, frame.shape, margin=region_margin) > 0
    if exclude_mask is not None:
        region &= exclude_mask == 0
    model = cm.court_lines()
    groups = []      # (modellpontok, távolságtérkép) típusonként
    for kind, m in line_masks(frame).items():
        if kind not in lines:
            continue
        m[~region] = 0
        dist = cv2.distanceTransform(255 - m, cv2.DIST_L2, 5).astype(np.float32)
        groups.append((np.concatenate([model[n] for n in lines[kind]], 0), dist))

    corners_img = np.array([[0.2 * w, 0.2 * h], [0.8 * w, 0.2 * h],
                            [0.8 * w, 0.8 * h], [0.2 * w, 0.8 * h]])
    ctrl_court = project(np.linalg.inv(H0), corners_img).astype(np.float32)
    ctrl_img0 = corners_img.astype(np.float64)

    def H_of(p):
        H = cv2.getPerspectiveTransform(ctrl_court, p.reshape(4, 2).astype(np.float32))
        return normalize_h(H, frame.shape)

    def sample(H, trunc):
        """Csonkolt távolság minden modellpontra + láthatóság (típusonként összefűzve)."""
        rs, oks = [], []
        for pts, dist in groups:
            uv, ww = project_w(H, pts)
            ok = (ww > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
            r = np.full(len(pts), trunc, np.float32)
            if ok.any():
                r[ok] = np.minimum(cv2.remap(dist, uv[ok, 0].astype(np.float32).reshape(-1, 1),
                                             uv[ok, 1].astype(np.float32).reshape(-1, 1),
                                             cv2.INTER_LINEAR).ravel(), trunc)
            rs.append(r)
            oks.append(ok)
        return np.concatenate(rs), np.concatenate(oks)

    _, vis0 = sample(H0, 1.0)
    if vis0.sum() < 50:
        return H0, dict(improved=False, cost0=None, cost=None, inlier_frac=0.0)

    def make_resid(trunc):
        def resid(p):
            # csak a kezdetben látható pontok -> a költség nem ugrál a képszélen
            H = H_of(p)
            out = sample(H, trunc)[0][vis0]
            if anchors is not None:
                # anchor_px eltérés ~ egy f_scale-nyi vonaltávolság; a sok vonalponthoz
                # képest kevés horgonyt felskálázzuk (összsúlyuk kb. a vonalak ~10%-a)
                d = (project(H, anchors[0]) - anchors[1]).ravel() / anchor_px * (trunc / 4)
                out = np.concatenate([out, d * 0.3 * np.sqrt(vis0.sum() / len(d))])
            if prior_px > 0:
                out = np.concatenate([out, (p - ctrl_img0.ravel()) / prior_px])
            return out
        return resid

    fine = min(min(s) for s in schedules)

    def score(p):
        r = sample(H_of(p), fine)[0][vis0]
        return float(np.mean(r ** 2)), float(np.mean(r < 2.0))

    p0 = ctrl_img0.ravel()
    c0, f0 = score(p0)
    p, (c1, f1) = p0, (c0, f0)
    for truncs in schedules:
        q = p0
        for trunc in truncs:
            q = least_squares(make_resid(trunc), q, method='trf', loss='soft_l1',
                              f_scale=trunc / 4, diff_step=1e-3, max_nfev=300).x
        cq, fq = score(q)
        if cq < c1:
            p, c1, f1 = q, cq, fq
    if c1 >= c0:
        return H0, dict(improved=False, cost0=c0, cost=c0, inlier_frac=f0, shift_px=0.0)
    return H_of(p), dict(improved=True, cost0=c0, cost=c1, inlier_frac=f1,
                         shift_px=float(np.abs(p - p0).max()))


# ---------------------------------------------------------------------------
# Kamera visszaállítása a homográfiából (a kapuk 3D-s vetítéséhez)
# ---------------------------------------------------------------------------

def camera_from_homography(H, shape):
    """P = K [R | t] becslése a padlósík homográfiájából.

    Feltételezés: a főpont a kép közepén van, négyzetes pixelek, nincs torzítás.
    Ekkor a fókusztávolság a forgatási mátrix oszlopainak ortogonalitásából és
    azonos normájából számolható (Zhang-féle kalibráció egyetlen nézetre).
    Visszatér: 3x4 vetítési mátrix vagy None, ha a becslés nem értelmes.
    """
    h, w = shape[:2]
    cx, cy = w / 2.0, h / 2.0
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float)
    Hc = T @ H
    a, b = Hc[:, 0], Hc[:, 1]
    cands = []
    den = a[2] * b[2]
    if abs(den) > 1e-12:
        cands.append(-(a[0] * b[0] + a[1] * b[1]) / den)
    den = b[2] ** 2 - a[2] ** 2
    if abs(den) > 1e-12:
        cands.append((a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2) / den)
    cands = [c for c in cands if c > 0]
    if not cands:
        return None
    f = float(np.sqrt(np.mean(cands)))
    if not (0.2 * w < f < 20 * w):
        return None
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
    # normalize_h után a látható pontok mélysége (w) pozitív, így nincs előjel-kétértelműség
    M = np.linalg.inv(K) @ normalize_h(H, shape)
    lam = (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
    M = M / lam
    r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
    R = np.stack([r1, r2, np.cross(r1, r2)], 1)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    # a z tengely felfelé mutasson: a kamera a padló fölött van
    if (-R.T @ t)[2] < 0:
        R[:, 2] = -R[:, 2]
    # a padlóra eső oszlopokat pontosan a homográfiából vesszük (nem az ortonormalizált
    # R-ből), így a z = 0 pontok vetítése egyezik H-val; csak a függőleges irány becsült
    return np.concatenate([K @ M[:, :2], (K @ R[:, 2])[:, None], (K @ t)[:, None]], 1)


def project_3d(P, X):
    Xh = np.concatenate([X, np.ones((len(X), 1))], 1)
    x = (P @ Xh.T).T
    return x[:, :2] / x[:, 2:3], x[:, 2]


def goal_mask(P, shape):
    """A két kapu (kapuváz + háló) vetített konvex burka maszkként."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if P is None:
        return mask
    for side in (1, -1):
        uv, depth = project_3d(P, cm.goal_box(side))
        if not np.all(depth > 0):          # (részben) a kamera mögött van
            continue
        if uv[:, 0].max() < 0 or uv[:, 0].min() > w or uv[:, 1].max() < 0 or uv[:, 1].min() > h:
            continue
        hull = cv2.convexHull(np.round(uv).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
    return mask


def draw_court(frame, H, color=(0, 255, 255), thickness=2):
    h, w = frame.shape[:2]
    for pts in cm.court_lines().values():
        uv, ww = project_w(H, pts)
        ok = (ww > 0) & np.all(np.abs(uv) < 4 * max(h, w), axis=1)
        # csak az összefüggő, kamera előtti szakaszokat rajzoljuk
        for seg in np.split(np.arange(len(uv)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1):
            if len(seg) >= 2 and ok[seg[0]]:
                cv2.polylines(frame, [np.round(uv[seg]).astype(np.int32)], False, color,
                              thickness, cv2.LINE_AA)
    return frame
