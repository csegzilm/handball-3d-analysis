# SAM2-based multi-person tracking. Runs in the sam_3d_body env (torch 2.6 + SAM2), see sam2_track.sh; the tracks
# are read by run_video.py --tracks_dir (SAM 3D Body) and, for the old comparisons, by WHAM's run_video.py
# --tracker sam2 (~/WHAM/WHAM/sam2_track.* and tracks/ are symlinks to this folder).
#
# Every --det_every frames ViTDet-H (same detector and threshold as the SAM 3D Body run) detects people and
# SAM2.1 propagates their masks to the next detection frame. SAM2 cannot add objects once propagation has
# started, so the video is processed in chunks: at each detection frame the detections are matched to the
# propagated masks (Hungarian on box IoU), and SAM2 is re-prompted with
#   - matched people: the fresh detection box, under their old ID,
#   - unmatched people (occluded / missed detection): their propagated mask, under their old ID,
#   - recently lost people: re-identified if a detection overlaps their last box,
#   - remaining detections: new IDs (unless they are mostly covered by an existing mask),
#   - a detection covering two tracked masks (one box over two overlapping people) is not used at all.
#
# Outputs in --output_folder:
#   <name>.npz       frame, track_id, bbox (x1, y1, x2, y2), det_score (-1 if not a detection frame), area
#   <name>_mot.txt   the same in MOTChallenge format (1-based frames), e.g. for TrackEval
#   <name>_sam2.mp4  colored masks + boxes + IDs, for checking the tracking by eye
#
# --stream: for long videos. By default all frames are decoded into RAM and SAM2 gets one state over the whole video
# (SAM2 keeps every frame as a 1024x1024 float tensor: ~12 MB/frame, 5 min of video ~110 GB). With --stream only
# the current chunk (det_every + 1 frames) is held: the frames are decoded on the fly and SAM2 gets a fresh state
# per chunk. Same result, since the state is reset at every chunk anyway.
import argparse
import os
import os.path as osp
import sys
import time
import warnings

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

HERE = osp.dirname(osp.realpath(__file__))
SAM3DB_TOOLS = osp.join(HERE, "tools")
sys.path.insert(0, SAM3DB_TOOLS)
from id_colors import id_color_bgr

sys.path.insert(0, osp.expanduser("~/ModelEval/bench"))
from stagetimer import bench  # no-op unless run by ~/ModelEval/bench/bench_run.py

SAM2_CONFIGS = {
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", osp.join(HERE, "checkpoints/sam2/sam2.1_hiera_large.pt")),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", osp.join(HERE, "checkpoints/sam2/sam2.1_hiera_base_plus.pt")),
}


def read_frames(path, max_frames=0):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames > 0 and len(frames) >= max_frames):
            break
        frames.append(frame)
    cap.release()
    return frames, fps


class FrameStream:
    """frames[t] for a video read front to back, keeping only the frames from trim(t) on (--stream)."""

    def __init__(self, path, max_frames=0):
        cap = cv2.VideoCapture(path)
        n = 0
        while cap.grab() and (max_frames <= 0 or n < max_frames):  # exact count (CAP_PROP_FRAME_COUNT can be off)
            n += 1
        cap.release()
        self.n, self.cap, self.buf, self.next = n, cv2.VideoCapture(path), {}, 0
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

    def __len__(self):
        return self.n

    def __getitem__(self, t):
        if not 0 <= t < self.n:
            raise IndexError(t)
        while self.next <= t:
            ok, f = self.cap.read()
            if not ok:
                raise IndexError(t)
            self.buf[self.next] = f
            self.next += 1
        return self.buf[t]

    def trim(self, t):
        for k in [k for k in self.buf if k < t]:
            del self.buf[k]


@torch.no_grad()
def detect(detector, img_bgr, thresh):
    """ViTDet-H person boxes and scores (as tools/build_detector.run_detectron2_vitdet, plus scores and
    without the whole-image fallback box)."""
    import detectron2.data.transforms as T

    h, w = img_bgr.shape[:2]
    tf = T.ResizeShortestEdge(short_edge_length=1024, max_size=1024)
    img = tf(T.AugInput(img_bgr)).apply_image(img_bgr)
    inst = detector([{"image": torch.as_tensor(img.astype("float32").transpose(2, 0, 1)), "height": h, "width": w}])[0]["instances"]
    keep = (inst.pred_classes == 0) & (inst.scores > thresh)
    return inst.pred_boxes.tensor[keep].cpu().numpy(), inst.scores[keep].cpu().numpy()


def box_iou(a, b):
    """IoU matrix between (N, 4) and (M, 4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def hungarian(iou, thresh):
    if iou.size == 0:
        return []
    rows, cols = linear_sum_assignment(-iou)
    return [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= thresh]


def merged_detections(det_boxes, masks, mask_boxes, min_cover):
    """Detections whose box holds at least min_cover of the pixels of two or more tracked masks: ViTDet's one
    box over two overlapping players (tatabanya frame 40: GT 25 and 41)."""
    merged = np.zeros(len(det_boxes), bool)
    if min_cover <= 0 or len(masks) < 2:
        return merged
    areas = [m.sum().item() for m in masks]
    for d, (x1, y1, x2, y2) in enumerate(np.round(det_boxes).astype(int)):
        x1, y1 = max(x1, 0), max(y1, 0)
        n = 0
        for m, a, b in zip(masks, areas, mask_boxes):
            if b[0] < x2 and b[2] > x1 and b[1] < y2 and b[3] > y1 and m[y1:y2, x1:x2].sum().item() >= min_cover * a:
                n += 1
        merged[d] = n >= 2
    return merged


def mask_box(mask):
    """Box around a (H, W) bool GPU mask, ignoring the outermost 0.5% of pixels on each side so that a
    stray blob does not blow up the box."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    q = torch.tensor([0.005, 0.995], device=mask.device)
    x1, x2 = torch.quantile(xs.float(), q).tolist()
    y1, y2 = torch.quantile(ys.float(), q).tolist()
    return np.array([x1, y1, x2 + 1, y2 + 1], dtype=np.float32)


def draw_tracks(frame, masks, ids, boxes):
    vis = frame.copy()
    for m, i in zip(masks, ids):
        vis[m] = (0.45 * vis[m] + 0.55 * np.array(id_color_bgr(i))).astype(np.uint8)
    for b, i in zip(boxes, ids):
        c = id_color_bgr(i)
        x1, y1, x2, y2 = b.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        cv2.putText(vis, str(i), (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, str(i), (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)
    return vis


def track_video(video, args, detector, predictor):
    name = osp.splitext(osp.basename(video))[0]
    with bench.stage("read_frames"):
        if args.stream:
            frames = FrameStream(video, args.max_frames)
            fps = frames.fps
        else:
            frames, fps = read_frames(video, args.max_frames)
    T_, (H, W) = len(frames), frames[0].shape[:2]
    K = args.det_every
    print(f"{name}: {T_} frames, {W}x{H} @ {fps:.2f} fps, detection every {K} frames")

    def init_state(frame_list):
        with bench.stage("sam2_init_state"):
            return predictor.init_state(video_frames=[f[..., ::-1].copy() for f in frame_list],
                                        offload_video_to_cpu=True, offload_state_to_cpu=True)

    state = None if args.stream else init_state(frames)
    o = 0
    vis_writer = None if args.no_vis else cv2.VideoWriter(osp.join(args.output_folder, f"{name}_sam2.mp4"),
                                                          cv2.VideoWriter_fourcc(*"mp4v"), fps, (W // 2, H // 2))

    rows = []            # (frame, id, x1, y1, x2, y2, det_score, area)
    cur = {}             # id -> (mask on GPU, box) at the current chunk start
    lost = {}            # id -> (last box, last frame seen)
    first_seen = {}      # id -> frame the ID was created (older ID wins when two masks merge)
    merged_log = []      # (detection frame, number of detections dropped as covering two tracked masks)
    next_id = 1

    for s in tqdm(range(0, T_, K), desc=f"{name} chunks"):
        e = min(s + K, T_ - 1)
        with bench.stage("detect_vitdet"):
            det_boxes, det_scores = detect(detector, frames[s], args.bbox_thresh)

        # 1) detections <-> propagated masks. A detection covering two tracked masks is dropped: re-prompted with
        # it, SAM2 segments only the front player under the matched ID, both IDs end up on the same person and
        # swap at the next detection frame. The tracks under it carry their propagated masks over instead.
        cur_ids = list(cur)
        cur_boxes = np.array([cur[i][1] for i in cur_ids]).reshape(-1, 4)
        merged = merged_detections(det_boxes, [cur[i][0] for i in cur_ids], cur_boxes, args.merged_cover)
        if merged.any():
            merged_log.append((s, int(merged.sum())))
        iou = box_iou(det_boxes, cur_boxes)
        iou[merged] = 0.0
        matches = hungarian(iou, args.match_iou)
        det_to_id = {d: cur_ids[c] for d, c in matches}

        # 2) leftover detections <-> recently lost tracks
        free = [d for d in range(len(det_boxes)) if d not in det_to_id and not merged[d]]
        lost = {i: v for i, v in lost.items() if s - v[1] <= args.max_lost}
        lost_ids = list(lost)
        lost_boxes = np.array([lost[i][0] for i in lost_ids]).reshape(-1, 4)
        for d, c in hungarian(box_iou(det_boxes[free], lost_boxes), args.match_iou):
            det_to_id[free[d]] = lost_ids[c]
            lost.pop(lost_ids[c])

        # 3) still unmatched detections -> new IDs, unless already mostly covered by a tracked mask
        if cur:
            union = torch.stack([m for m, _ in cur.values()]).any(0)
        for d in range(len(det_boxes)):
            if d in det_to_id or merged[d]:
                continue
            x1, y1, x2, y2 = np.round(det_boxes[d]).astype(int)
            if cur and union[max(y1, 0):y2, max(x1, 0):x2].float().mean().item() > args.max_covered:
                continue
            det_to_id[d] = next_id
            first_seen[next_id] = s
            next_id += 1

        # 4) re-prompt SAM2 at frame s and propagate to the next detection frame
        # (--stream: a fresh state over frames s..e only, SAM2 frame indices shifted by o = s)
        if args.stream:
            frames.trim(s)
            prev, prev_o = state, o
            state, o = init_state([frames[t] for t in range(s, e + 1)]), s
            # Make the per-chunk state behave exactly like the reset full-video state:
            # - SAM2 scales the temporal encoding of its object pointers by min(num_frames, 16): report the whole
            #   video's length (otherwise only used as an upper frame bound);
            # - reset_state keeps the image-feature cache (frame s, computed at the end of the previous chunk) and
            #   the model constants, so carry them over instead of recomputing them (bf16 recomputation differs).
            state["num_frames"] = T_
            if prev is not None:
                if s - prev_o in prev["cached_features"]:
                    state["cached_features"] = {0: prev["cached_features"][s - prev_o]}
                state["constants"] = prev["constants"]
            del prev
        else:
            predictor.reset_state(state)
            o = 0
        prompted = set()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for d, i in det_to_id.items():
                predictor.add_new_points_or_box(state, frame_idx=s - o, obj_id=i, box=det_boxes[d])
                prompted.add(i)
            for i, (m, _) in cur.items():
                if i not in prompted:  # tracked but not detected here: carry the mask over
                    predictor.add_new_mask(state, frame_idx=s - o, obj_id=i, mask=m)
                    prompted.add(i)
            if not prompted:
                for t in range(s, min(s + K, T_)) if vis_writer else []:
                    vis_writer.write(cv2.resize(frames[t], (W // 2, H // 2), interpolation=cv2.INTER_AREA))
                continue

            score_of = {i: float(det_scores[d]) for d, i in det_to_id.items()}
            nxt = {}
            prop_stage = bench.stage("sam2_propagate")
            prop_stage.__enter__()
            for t, obj_ids, logits in predictor.propagate_in_video(state, start_frame_idx=s - o, max_frame_num_to_track=e - s):
                t += o
                masks = (logits[:, 0] > 0.0)
                areas = masks.flatten(1).sum(1).tolist()
                vis_m, vis_i, vis_b = [], [], []
                for i, m, a in zip(obj_ids, masks, areas):
                    if a < args.min_area:
                        continue
                    b = mask_box(m)
                    if t == s + K:
                        nxt[i] = (m, b)  # start state of the next chunk, recorded there
                        continue
                    rows.append((t, i, *b, score_of.get(i, -1.0) if t == s else -1.0, a))
                    if vis_writer:
                        vis_m.append(m.cpu().numpy()); vis_i.append(i); vis_b.append(b)
                if t < s + K and vis_writer:
                    vis_writer.write(cv2.resize(draw_tracks(frames[t], vis_m, vis_i, vis_b), (W // 2, H // 2),
                                                interpolation=cv2.INTER_AREA))
            prop_stage.__exit__(None, None, None)

        # 5) two IDs collapsing onto the same person -> keep the older one
        ids = sorted(nxt, key=lambda i: first_seen[i])
        for a_i, a in enumerate(ids):
            for b in ids[a_i + 1:]:
                if a in nxt and b in nxt:
                    ma, mb = nxt[a][0], nxt[b][0]
                    iou = (ma & mb).sum().item() / max((ma | mb).sum().item(), 1)
                    if iou > args.merge_iou:
                        nxt.pop(b)
        for i in prompted:
            if i not in nxt and s + K < T_:
                last = [r for r in rows if r[1] == i]
                if last:
                    lost[i] = (np.array(last[-1][2:6]), last[-1][0])
        cur = nxt

    if vis_writer:
        vis_writer.release()
    rows = np.array(rows, dtype=np.float64).reshape(-1, 8)
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    np.savez(osp.join(args.output_folder, f"{name}.npz"),
             frame=rows[:, 0].astype(np.int32), track_id=rows[:, 1].astype(np.int32),
             bbox=rows[:, 2:6].astype(np.float32), det_score=rows[:, 6].astype(np.float32),
             area=rows[:, 7].astype(np.int32), fps=fps, width=W, height=H, num_frames=T_, det_every=K)
    with open(osp.join(args.output_folder, f"{name}_mot.txt"), "w") as f:
        for t, i, x1, y1, x2, y2, sc, _ in rows:
            f.write(f"{int(t) + 1},{int(i)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{sc if sc >= 0 else 1.0:.3f},-1,-1,-1\n")

    ids, lengths = np.unique(rows[:, 1], return_counts=True)
    per_frame = np.bincount(rows[:, 0].astype(int), minlength=T_)
    bench.meta(num_frames=T_, video=name, width=W, height=H, num_tracks=len(ids), det_every=K,
               people_per_frame_mean=float(per_frame.mean()), people_total=int(per_frame.sum()))
    print(f"  {len(ids)} tracks, persons/frame min {per_frame.min()} mean {per_frame.mean():.1f} max {per_frame.max()}, "
          f"tracks covering the whole video: {(lengths == T_).sum()}, track lengths: {sorted(lengths.tolist(), reverse=True)}")
    print(f"  detections dropped as covering two tracked masks: {sum(n for _, n in merged_log)} "
          f"(frame: count) {dict(merged_log) or 'none'}")


def main(args):
    warnings.filterwarnings("ignore", message=".*fill_holes.*")
    warnings.filterwarnings("ignore", message=".*_C.*")
    from build_detector import load_detectron2_vitdet
    from sam2.build_sam import build_sam2_video_predictor

    with bench.stage("load"):
        detector = load_detectron2_vitdet().cuda().eval()
        cfg, ckpt = SAM2_CONFIGS[args.sam2_model]
        predictor = build_sam2_video_predictor(cfg, ckpt)

    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        t0 = time.time()
        track_video(video, args, detector, predictor)
        print(f"  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--output_folder", default=osp.join(HERE, "tracks"))
    parser.add_argument("--sam2_model", default="large", choices=list(SAM2_CONFIGS))
    parser.add_argument("--bbox_thresh", default=0.5, type=float, help="ViTDet score threshold (SAM 3D Body run: 0.5)")
    parser.add_argument("--det_every", default=10, type=int, help="detect + re-prompt every N frames")
    parser.add_argument("--match_iou", default=0.3, type=float, help="min box IoU to keep an ID")
    parser.add_argument("--max_covered", default=0.5, type=float, help="no new ID if this much of the box is already tracked")
    parser.add_argument("--merged_cover", default=0.5, type=float,
                        help="drop a detection holding this share of two tracked masks (one box over two people); 0 = off")
    parser.add_argument("--merge_iou", default=0.7, type=float, help="mask IoU above which two IDs are merged")
    parser.add_argument("--max_lost", default=60, type=int, help="frames a lost ID can still be re-identified")
    parser.add_argument("--min_area", default=50, type=int, help="masks smaller than this (pixels) count as lost")
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    parser.add_argument("--no_vis", action="store_true", help="skip <name>_sam2.mp4 (timing runs)")
    parser.add_argument("--stream", action="store_true",
                        help="long videos: decode frames on the fly and hold only the current chunk in memory")
    main(parser.parse_args())
