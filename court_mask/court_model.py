"""Kézilabdapálya geometriai modellje (IHF szabvány, méterben).

Koordináta-rendszer:
    - origó a pálya közepén,
    - x a hosszanti tengely mentén: [-20, 20] (gólvonalak x = ±20),
    - y a keresztirányú tengely mentén: [-10, 10] (oldalvonalak y = ±10),
    - z függőlegesen felfelé (a padló z = 0).
"""

import numpy as np

COURT_LENGTH = 40.0
COURT_WIDTH = 20.0
HALF_L = COURT_LENGTH / 2
HALF_W = COURT_WIDTH / 2

GOAL_HALF_WIDTH = 1.5   # a kapu belső szélessége 3 m
GOAL_HEIGHT = 2.0
GOAL_DEPTH = 1.0        # a háló kb. ennyire nyúlik a gólvonal mögé


def court_polygon(margin=0.0, step=0.5):
    """A pálya körvonala sűrűn mintavételezve (N x 2), opcionális ráhagyással.

    A sűrű mintavétel azért kell, hogy a vetített sokszög a képszélen kívül
    eső részeknél is pontos maradjon.
    """
    hl, hw = HALF_L + margin, HALF_W + margin
    xs = np.arange(-hl, hl, step)
    ys = np.arange(-hw, hw, step)
    top = np.stack([xs, np.full_like(xs, -hw)], 1)
    right = np.stack([np.full_like(ys, hl), ys], 1)
    bottom = np.stack([xs[::-1] + step, np.full_like(xs, hw)], 1)
    left = np.stack([np.full_like(ys, -hl), ys[::-1] + step], 1)
    return np.concatenate([top, right, bottom, left], 0)


def _arc(cx, cy, r, a0, a1, step=0.1):
    n = max(2, int(abs(a1 - a0) * r / step))
    a = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def _segment(p0, p1, step=0.1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(np.linalg.norm(p1 - p0) / step))
    t = np.linspace(0, 1, n)[:, None]
    return p0 + t * (p1 - p0)


def _goal_area_line(side, r):
    """6 m-es (r=6) vagy 9 m-es (r=9) vonal az x = side*20 kapu előtt.

    Két negyedkör a kapufák körül + egy egyenes szakasz a kapufák között;
    a pálya határán túli részt levágjuk (a 9 m-es ív az oldalvonalba fut).
    """
    gx = side * HALF_L
    # a pálya belseje felé eső szög: +x kapunál pi, -x kapunál 0
    a_in = np.pi if side > 0 else 0.0
    arc_pos = _arc(gx, GOAL_HALF_WIDTH, r, np.pi / 2, a_in)
    straight = _segment((gx - side * r, GOAL_HALF_WIDTH), (gx - side * r, -GOAL_HALF_WIDTH))
    arc_neg = _arc(gx, -GOAL_HALF_WIDTH, r, a_in, a_in + side * np.pi / 2)
    pts = np.concatenate([arc_pos, straight, arc_neg], 0)
    inside = (np.abs(pts[:, 1]) <= HALF_W) & (np.abs(pts[:, 0]) <= HALF_L)
    return pts[inside]


def court_lines():
    """A pálya festett vonalai névvel ellátott polilánc-listaként (court coords)."""
    lines = {
        'sideline_neg': _segment((-HALF_L, -HALF_W), (HALF_L, -HALF_W)),
        'sideline_pos': _segment((-HALF_L, HALF_W), (HALF_L, HALF_W)),
        'goalline_neg': _segment((-HALF_L, -HALF_W), (-HALF_L, HALF_W)),
        'goalline_pos': _segment((HALF_L, -HALF_W), (HALF_L, HALF_W)),
        'center_line': _segment((0, -HALF_W), (0, HALF_W)),
    }
    for side, name in [(1, 'pos'), (-1, 'neg')]:
        lines[f'6m_{name}'] = _goal_area_line(side, 6.0)
        lines[f'9m_{name}'] = _goal_area_line(side, 9.0)
        x7 = side * (HALF_L - 7.0)
        lines[f'7m_{name}'] = _segment((x7, -0.5), (x7, 0.5))
    return lines


def goal_box(side):
    """A kapu (háló) 3D befoglaló doboza: 8 csúcs (x, y, z) méterben."""
    gx = side * HALF_L
    xb = gx + side * GOAL_DEPTH
    pts = []
    for x in (gx, xb):
        for y in (-GOAL_HALF_WIDTH - 0.1, GOAL_HALF_WIDTH + 0.1):
            for z in (0.0, GOAL_HEIGHT + 0.1):
                pts.append((x, y, z))
    return np.array(pts, float)
