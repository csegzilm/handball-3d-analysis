# One frame of jersey_overlay.py's render, with labels drawn by PIL (DejaVu Sans Bold) so accented names show.
# Usage (from ~/Sam3DBody/sam-3d-body): python jersey_frame.py <video> <frame> <out.png> [font px]
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
import jersey_overlay as jo  # noqa: E402

VIDEO, FRAME, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                          int(sys.argv[4]) if len(sys.argv) > 4 else 15)


def draw_label(frame, text, x, y, colour, scale):
    if Grab.n != FRAME:  # only the wanted frame needs labels
        return
    img = Image.fromarray(frame[..., ::-1])
    d = ImageDraw.Draw(img)
    l, t, r, b = d.textbbox((0, 0), text, font=FONT)
    tw, th, pad = r - l, b - t, 3
    x1 = int(np.clip(x - tw / 2 - pad, 0, frame.shape[1] - tw - 2 * pad))
    y2 = int(max(y, th + 2 * pad))
    y1 = y2 - th - 2 * pad
    bb, g, rr = colour
    ink = (0, 0, 0) if 0.114 * bb + 0.587 * g + 0.299 * rr > 110 else (255, 255, 255)
    d.rectangle([x1, y1, x1 + tw + 2 * pad, y2], fill=(rr, g, bb), outline=(0, 0, 0))
    d.text((x1 + pad - l, y1 + pad - t), text, font=FONT, fill=ink)
    frame[:] = np.asarray(img)[..., ::-1]


class Grab:
    n = 0

    def __init__(self, *a, **k):
        pass

    def write(self, f):
        if Grab.n == FRAME:
            cv2.imwrite(OUT, f)
            raise SystemExit(0)
        Grab.n += 1

    def release(self):
        pass


jo.draw_label = draw_label
jo.cv2.VideoWriter = Grab
jo.main(type("A", (), dict(videos=[VIDEO], tracks_dir="./tracks_jersey", teams_folder="./output/teams",
                           output_folder="/tmp/claude-1003/-home-csegzilm/6c37f026-fd9c-48db-b142-fa92cca40612/scratchpad",
                           names=True))())
