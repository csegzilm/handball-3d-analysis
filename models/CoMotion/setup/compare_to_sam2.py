# How many of the SAM2-tracked people does CoMotion reconstruct? Per frame, CoMotion's boxes (projected SMPL
# mesh, from <name>_mot.txt) are matched to the SAM2 track boxes (Hungarian, IoU >= 0.5). SAM2 tracks are a
# reference here, not ground truth.
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None] - inter + 1e-9)

for name in sys.argv[1:]:
    s = np.load(f"/home/csegzilm/WHAM/WHAM/tracks/{name}.npz")
    m = np.loadtxt(f"/home/csegzilm/CoMotion/ml-comotion/output/videos/{name}_mot.txt", delimiter=",")
    m_frame = m[:, 0].astype(int) - 1
    m_box = np.c_[m[:, 2], m[:, 3], m[:, 2] + m[:, 4], m[:, 3] + m[:, 5]]
    T = int(s["num_frames"])
    matched, n_sam2, n_com, heights_hit, heights_miss = 0, 0, 0, [], []
    for t in range(T):
        a, b = s["bbox"][s["frame"] == t], m_box[m_frame == t]
        n_sam2 += len(a); n_com += len(b)
        hit = np.zeros(len(a), bool)
        if len(a) and len(b):
            M = iou(a, b); r, c = linear_sum_assignment(-M); ok = M[r, c] >= 0.5; hit[r[ok]] = True
        matched += hit.sum()
        h = a[:, 3] - a[:, 1]; heights_hit += h[hit].tolist(); heights_miss += h[~hit].tolist()
    print(f"{name}: SAM2 people/frame {n_sam2 / T:.1f}, CoMotion people/frame {n_com / T:.1f}, "
          f"SAM2 people also found by CoMotion: {matched / n_sam2:.0%}, "
          f"CoMotion boxes without SAM2 match: {(n_com - matched) / max(n_com, 1):.0%}; "
          f"median box height found {np.median(heights_hit):.0f}px vs missed {np.median(heights_miss):.0f}px")
