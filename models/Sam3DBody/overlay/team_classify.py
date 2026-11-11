# Unsupervised team classification of the SAM2-tracked people, after the roboflow basketball notebook
# (sports.common.team.TeamClassifier: SigLIP embeddings -> UMAP (3D) -> KMeans), adapted to handball.
# Runs in the `handball` env (transformers, sklearn, umap-learn) - see team_classify.sh.
#
# Inputs per video <name>:
#   <tracks_dir>/<name>.npz                 SAM2 tracks (sam2_track.py): frame, track_id, bbox
#   <results_folder>/<name>_results.pkl     optional, run_video.py --tracks_dir: 2D keypoints -> torso crop
#   <court_folder>/<name>_court_positions.csv  optional, court_projection.py: court x/y (m) of the feet
# Differences from the notebook:
#   - crops are the torso (shoulders..hips from the SAM 3D Body keypoints), not the box centre, so less floor
#     and fewer neighbours get into the embedding (the SAM2 masks are not saved, so no background masking);
#   - every frame is used for the fit by default (the notebook: every 30th), these videos have only ~200 frames;
#   - crops are downscaled to 24x32 px before SigLIP: the crops are 15-90 px tall, and without this the
#     near-camera players' (sharp, big) crops landed in a different cluster than their far team-mates';
#   - the clustering is fitted on the people on the court only. Off the court means
#     more than --sideline_margin_m (0.1 m) beyond a sideline - the bench and the table are right behind it,
#     with an 1 m margin they still counted as on court - or more than --goalline_margin_m beyond a goal line.
#     The sideline margin was 0.2 m until 2026-11-09, tuned on the old foot point (mean of the foot keypoints,
#     ~0.5 m too far from the camera); with court_projection.py's sole point 0.2 m let staff standing at the far
#     bench in as players (teszt_video_mozgo 17, 19, 23, 31) and 0.1 m drops them (CSAPATFELISMERES.md 3.11).
#     Decided per frame, as a moving median over --court_window_s (1 s) of the track, so a player who walks
#     off and sits down is "sideline" only from then on; a track never on the court is "sideline" throughout
#     (subs, coaches, officials). The track's team is voted over its on-court frames;
#   - 4 clusters by default, not 2: two teams, referees, goalkeepers (with 2, the referees took one team's
#     cluster and merged the two teams); the two clusters with the most field tracks are the teams;
#   - one team per track: majority vote over the track's frames (frame-level labels are also written);
#   - goalkeepers get the team that defends their goal (the team whose players stand closer to that goal
#     when both teams are in that half). A goalkeeper is found by position, not kit: per goal, the track
#     with the most frames within 3 m in front of the goal (see goalkeepers()). Tracks in a non-team
#     cluster or far from all centres are "other" (referees).
#
# Outputs in --output_folder:
#   <name>_teams.csv         per track: team, role, frames, vote share, distance to the cluster centre
#   <name>_teams_frames.csv  per frame and person: frame-level team, the track's team, the role in that frame
#   <name>_teams_kits.json   median kit colour (BGR) of team 0 and 1, for team_overlay.py
#   <name>_teams.mp4         boxes coloured by team (in the team's median kit colour), for checking by eye
#   <name>_teams_crops.jpg   sample torso crops per cluster
import argparse
import csv
import json
import os
import pickle
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from tqdm import tqdm

SIGLIP = "google/siglip-base-patch16-224"
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 9, 10  # MHR70 (sam_3d_body/metadata/mhr70.py)
COURT_LENGTH_M, COURT_WIDTH_M = 40.0, 20.0
GOAL_HALF_WIDTH_M = 1.5
ROLE_CHAR = {"player": "", "goalkeeper": "GK", "other": "?"}


def load_people(tracks_path, results_path):
    """frame -> [(track_id, box, torso keypoints (4, 2) or None)]."""
    d = np.load(tracks_path)
    kps = {}
    if results_path and os.path.exists(results_path):
        with open(results_path, "rb") as f:
            res = pickle.load(f)
        for t, outs in enumerate(res["frames"]):
            for o in outs:
                kps[(t, o["track_id"])] = np.asarray(o["pred_keypoints_2d"])[[L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]]
        del res
    people = defaultdict(list)
    for f, i, b in zip(d["frame"], d["track_id"], d["bbox"]):
        people[int(f)].append((int(i), b.astype(np.float64), kps.get((int(f), int(i)))))
    return people, int(d["num_frames"]), float(d["fps"]), bool(kps)


def load_positions(path, sideline_margin, goalline_margin):
    """(frame, track_id) -> (x_m, y_m, on_court), on_court with the margins beyond the side and goal lines."""
    if not path or not os.path.exists(path):
        return {}
    positions = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            x, y = float(r["x_m"]), float(r["y_m"])
            on = (-goalline_margin <= x <= COURT_LENGTH_M + goalline_margin
                  and -sideline_margin <= y <= COURT_WIDTH_M + sideline_margin)
            positions[(int(r["frame"]), int(r["track_id"]))] = (x, y, on)
    return positions


def torso_box(box, kp, W, H):
    """Torso crop from the shoulder/hip keypoints, or from the box (upper-middle part) without them."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if kp is not None:
        tx1, ty1 = kp.min(0)
        tx2, ty2 = kp.max(0)
        pad_x, pad_y = 0.15 * max(tx2 - tx1, 1), 0.10 * max(ty2 - ty1, 1)
        tx1, tx2, ty1, ty2 = tx1 - pad_x, tx2 + pad_x, ty1 - pad_y, ty2 + pad_y
        # keypoints can collapse (side view) or run off the person: keep it inside the box and of usable size
        tx1, ty1, tx2, ty2 = max(tx1, x1), max(ty1, y1), min(tx2, x2), min(ty2, y2)
        if tx2 - tx1 >= 0.25 * bw and ty2 - ty1 >= 0.15 * bh:
            return _clip(tx1, ty1, tx2, ty2, W, H)
    return _clip(x1 + 0.2 * bw, y1 + 0.15 * bh, x2 - 0.2 * bw, y1 + 0.55 * bh, W, H)


def _clip(x1, y1, x2, y2, W, H):
    x1, y1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
    x2, y2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
    return (x1, y1, x2, y2) if x2 - x1 >= 4 and y2 - y1 >= 4 else None


def extract_crops(video, people, num_frames):
    """One torso crop per person and frame: lists of (frame, track_id, box), crops (RGB)."""
    cap = cv2.VideoCapture(video)
    H, W = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    index, crops = [], []
    for t in tqdm(range(num_frames), desc="crops"):
        ok, frame = cap.read()
        if not ok:
            break
        for tid, box, kp in people.get(t, []):
            tb = torso_box(box, kp, W, H)
            if tb is None:
                continue
            x1, y1, x2, y2 = tb
            index.append((t, tid, box))
            crops.append(frame[y1:y2, x1:x2, ::-1].copy())
    cap.release()
    return index, crops


@torch.no_grad()
def embed(crops, device, batch_size, embed_size):
    from transformers import AutoImageProcessor, SiglipVisionModel

    model = SiglipVisionModel.from_pretrained(SIGLIP).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(SIGLIP)
    out = []
    for i in tqdm(range(0, len(crops), batch_size), desc="siglip"):
        batch = crops[i : i + batch_size]
        if embed_size:  # same detail level near and far: down to embed_size, back up (the processor -> 224)
            batch = [cv2.resize(cv2.resize(c, embed_size, interpolation=cv2.INTER_AREA), (c.shape[1], c.shape[0]))
                     for c in batch]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        # mean over the patch tokens, as sports.common.team.TeamClassifier
        out.append(model(**inputs).last_hidden_state.mean(dim=1).cpu().numpy())
    out = np.concatenate(out)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def goal_area_distance(x, y):
    """Distance (m) from the nearer goal-line segment between the posts; < 6 m is inside the goal area."""
    gx = 0.0 if x < COURT_LENGTH_M / 2 else COURT_LENGTH_M
    dy = max(abs(y - COURT_WIDTH_M / 2) - GOAL_HALF_WIDTH_M, 0.0)
    return float(np.hypot(x - gx, dy)), "left" if gx == 0 else "right"


def goalkeepers(index, positions, min_frames, max_goal_dist, max_offcentre):
    """track_id -> goal side: per goal, the track with the most frames right in front of the goal (within
    max_goal_dist of the goal line between the posts and |y - 10| <= max_offcentre), if at least min_frames.
    Only goalkeepers stand there: field players land at 4-6 m after a jump shot (the pivot spent 85 frames in
    the goal area but none within 3 m), and the goal-line referee stands off to the side. A share-of-frames
    rule missed the goalkeeper who came out for a fast throw-off after 8 frames."""
    near = Counter()
    for t, tid, _ in index:
        p = positions.get((t, tid))
        if p and p[2]:
            dist, side = goal_area_distance(p[0], p[1])
            if dist < max_goal_dist and abs(p[1] - COURT_WIDTH_M / 2) <= max_offcentre:
                near[(tid, side)] += 1
    best = {}
    for (tid, side), n in near.items():
        if n >= min_frames and (side not in best or n > best[side][1]):
            best[side] = (tid, n)
    return {tid: side for side, (tid, _) in best.items()}


def defending_team_per_goal(index, on_court, positions, track_team):
    """goal side -> team that defends it: per frame, among the players in that half, the team standing closer
    to the goal on average (with at least 2 players of each team there) gets a vote."""
    votes = {"left": Counter(), "right": Counter()}
    by_frame = defaultdict(list)
    for (t, tid, _), on in zip(index, on_court):
        p = positions.get((t, tid))
        if p and on and track_team.get(tid, -1) >= 0:
            by_frame[t].append((track_team[tid], p[0], p[1]))
    for rows in by_frame.values():
        for side, gx in (("left", 0.0), ("right", COURT_LENGTH_M)):
            dists = defaultdict(list)
            for team, x, y in rows:
                if (x < COURT_LENGTH_M / 2) == (side == "left"):
                    dists[team].append(np.hypot(x - gx, y - COURT_WIDTH_M / 2))
            if len(dists) >= 2 and all(len(v) >= 2 for v in dists.values()):
                votes[side][min(dists, key=lambda k: np.mean(dists[k]))] += 1
    return {side: v.most_common(1)[0][0] for side, v in votes.items() if v}, votes


def court_presence(index, positions, window):
    """Per crop: on the court or not, as the moving median (majority) of the track's own per-frame on-court
    flags over `window` frames centred on it. A whole-track vote got wrong a substitute who walked along
    the sideline for 4 s and then sat down on the bench. Crops without a court position count as on."""
    raw = np.array([positions.get((t, tid), (0, 0, True))[2] for t, tid, _ in index])
    on = np.zeros(len(index), bool)
    per_track = defaultdict(list)
    for i, (t, tid, _) in enumerate(index):
        per_track[tid].append(i)
    half = window // 2
    for ids in per_track.values():
        ids = sorted(ids, key=lambda i: index[i][0])
        flags = raw[ids]
        for j, i in enumerate(ids):
            on[i] = flags[max(0, j - half) : j + half + 1].mean() >= 0.5
    return on


def classify(args, video):
    import umap

    name = os.path.splitext(os.path.basename(video))[0]
    people, num_frames, fps, have_kp = load_people(
        os.path.join(args.tracks_dir, f"{name}.npz"), os.path.join(args.results_folder, f"{name}_results.pkl"))
    positions = load_positions(os.path.join(args.court_folder, f"{name}_court_positions.csv"),
                               args.sideline_margin_m, args.goalline_margin_m)
    print(f"{name}: {num_frames} frames, keypoint torso crops: {have_kp}, court positions: {bool(positions)}")

    index, crops = extract_crops(video, people, num_frames)
    emb = embed(crops, args.device, args.batch_size, tuple(args.embed_size) if args.embed_size[0] > 0 else None)

    # fit on field players, every --stride-th frame (as the notebook), predict everyone
    gks = goalkeepers(index, positions, args.gk_min_frames, args.gk_goal_dist_m, args.gk_max_offcentre_m)
    on_court = court_presence(index, positions, 2 * int(round(args.court_window_s * fps / 2)) + 1)
    per_track = defaultdict(list)
    for i, (t, tid, _) in enumerate(index):
        per_track[tid].append(i)
    on_ids = {tid: [i for i in ids if on_court[i]] for tid, ids in per_track.items()}
    fit_ids = [i for i, (t, tid, _) in enumerate(index) if t % args.stride == 0 and on_court[i]]
    print(f"  {len(crops)} crops, fitting on {len(fit_ids)}; goalkeepers: {gks or 'none'}")
    reducer = umap.UMAP(n_components=3, random_state=args.seed)
    kmeans = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=args.seed)
    kmeans.fit(reducer.fit_transform(emb[fit_ids]))
    proj = reducer.transform(emb)
    frame_team = kmeans.predict(proj)
    centre_dist = np.linalg.norm(proj - kmeans.cluster_centers_[frame_team], axis=1)
    fit_mask = np.zeros(len(index), bool)
    fit_mask[fit_ids] = True
    outlier_dist = args.other_factor * np.median(centre_dist[fit_mask])

    # Renumber the clusters by how many field-player tracks they hold: 0 and 1 are the two teams, the rest
    # (with the default 3 clusters: the referees, whose kit would otherwise take a team's cluster) are "other".
    track_votes = Counter(Counter(frame_team[ids]).most_common(1)[0][0] for tid, ids in on_ids.items()
                          if tid not in gks and ids)
    order = sorted(range(args.n_clusters), key=lambda k: -track_votes[k])
    frame_team = np.argsort(order)[frame_team]

    # one team per track, voted over its on-court frames (all frames if it is never on the court); the role
    # is "sideline" in the frames where it is off the court (frame_role), and for the whole track if never on
    tracks = {}
    for tid, ids in per_track.items():
        vote_ids = on_ids[tid] or ids
        team, n = Counter(frame_team[vote_ids]).most_common(1)[0]
        role = "player" if on_ids[tid] else "sideline"
        dist = float(np.median(centre_dist[vote_ids]))
        if role == "player" and tid not in gks and (team >= 2 or dist > outlier_dist):
            role = "other"
        tracks[tid] = dict(team=int(team), role=role, frames=len(ids), on_frames=len(on_ids[tid]),
                           vote=n / len(vote_ids), dist=dist)
    track_team = {tid: (r["team"] if r["role"] == "player" and r["team"] < 2 and tid not in gks else -1)
                  for tid, r in tracks.items()}

    defenders, votes = defending_team_per_goal(index, on_court, positions, track_team)
    print(f"  defending-team votes per goal: { {s: dict(v) for s, v in votes.items()} }")
    for tid, side in gks.items():
        tracks[tid].update(role="goalkeeper", team=defenders.get(side, -1), goal=side)
    frame_role = [tracks[tid]["role"] if on_court[i] else "sideline" for i, (t, tid, _) in enumerate(index)]

    # team colours for drawing: median torso colour of each cluster's fitted crops
    kit_bgr = {}
    for k in range(args.n_clusters):
        cols = [np.median(crops[i].reshape(-1, 3), axis=0) for i in fit_ids if frame_team[i] == k]
        kit_bgr[k] = tuple(int(c) for c in np.median(cols, axis=0)[::-1]) if cols else (200, 200, 200)

    os.makedirs(args.output_folder, exist_ok=True)
    write_csvs(args.output_folder, name, index, frame_team, frame_role, tracks)
    with open(os.path.join(args.output_folder, f"{name}_teams_kits.json"), "w") as f:
        json.dump({str(k): list(kit_bgr[k]) for k in range(2)}, f)
    write_crop_sheet(os.path.join(args.output_folder, f"{name}_teams_crops.jpg"), crops, frame_team, fit_ids, args)
    if not args.no_video:
        write_video(video, os.path.join(args.output_folder, f"{name}_teams.mp4"), index, frame_role, tracks, kit_bgr, fps)

    for k in range(2):
        members = sorted(tid for tid, r in tracks.items() if r["team"] == k and r["role"] in ("player", "goalkeeper"))
        print(f"  team {k} (kit BGR {kit_bgr[k]}): {members}")
    for role in ("other", "sideline"):
        print(f"  {role}: {sorted(tid for tid, r in tracks.items() if r['role'] == role)}")
    partly = sorted(tid for tid, r in tracks.items() if r["role"] != "sideline" and r["on_frames"] < r["frames"])
    print("  partly off the court (on-court/all frames): "
          + (", ".join(f"{tid}: {tracks[tid]['on_frames']}/{tracks[tid]['frames']}" for tid in partly) or "none"))
    shaky = sorted(tid for tid, r in tracks.items() if r["role"] == "player" and r["vote"] < 0.8)
    print(f"  tracks with vote share < 0.8: {shaky or 'none'}")


def write_csvs(out_dir, name, index, frame_team, frame_role, tracks):
    with open(os.path.join(out_dir, f"{name}_teams.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "team", "role", "goal", "frames", "on_court_frames", "vote_share", "centre_dist"])
        for tid in sorted(tracks):
            r = tracks[tid]
            w.writerow([tid, r["team"], r["role"], r.get("goal", ""), r["frames"], r["on_frames"],
                        f"{r['vote']:.3f}", f"{r['dist']:.3f}"])
    with open(os.path.join(out_dir, f"{name}_teams_frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "team_frame", "team_track", "role"])
        for (t, tid, _), team, role in zip(index, frame_team, frame_role):
            w.writerow([t, tid, int(team), tracks[tid]["team"], role])


def write_crop_sheet(path, crops, frame_team, fit_ids, args, per_row=16, size=(48, 72)):
    rng = np.random.default_rng(args.seed)
    rows = []
    for k in range(args.n_clusters):
        ids = [i for i in fit_ids if frame_team[i] == k]
        pick = rng.choice(ids, size=min(per_row * 2, len(ids)), replace=False) if ids else []
        tiles = [cv2.resize(crops[i][..., ::-1], size) for i in pick]
        tiles += [np.zeros((size[1], size[0], 3), np.uint8)] * (per_row * 2 - len(tiles))
        label = np.zeros((size[1] * 2, 60, 3), np.uint8)
        cv2.putText(label, f"T{k}", (8, size[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        grid = np.vstack([np.hstack(tiles[:per_row]), np.hstack(tiles[per_row:])])
        rows.append(np.hstack([label, grid]))
    cv2.imwrite(path, np.vstack(rows))


def write_video(video, path, index, frame_role, tracks, kit_bgr, fps):
    by_frame = defaultdict(list)
    for (t, tid, box), role in zip(index, frame_role):
        by_frame[t].append((tid, box, role))
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for tid, box, role in by_frame.get(t, []):
            team = tracks[tid]["team"]
            x1, y1, x2, y2 = (int(v) for v in box)
            if role in ("player", "goalkeeper") and team >= 0:
                colour, label = kit_bgr[team], f"T{team}{ROLE_CHAR[role]} {tid}"
            else:
                colour, label = (128, 128, 128), f"{'?' if role == 'other' else 'side'} {tid}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
        writer.write(frame)
        t += 1
    cap.release()
    writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--tracks_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracks"))
    parser.add_argument("--results_folder", default="./output/videos_sam2", help="run_video.py --tracks_dir output (keypoints); optional")
    parser.add_argument("--court_folder", default="./output/court", help="court_projection.py output (positions); optional")
    parser.add_argument("--output_folder", default="./output/teams")
    parser.add_argument("--n_clusters", default=4, type=int, help="2 teams + referees + goalkeepers; the 2 clusters with most field tracks are the teams")
    parser.add_argument("--embed_size", default=[24, 32], type=int, nargs=2, help="crops are downscaled to this (w h) before SigLIP; 0 0 = off")
    parser.add_argument("--stride", default=1, type=int, help="fit on every n-th frame (the notebook uses 30; every crop is embedded anyway, and these videos are short)")
    parser.add_argument("--sideline_margin_m", default=0.1, type=float, help="beyond a sideline by more than this: off the court")
    parser.add_argument("--court_window_s", default=1.0, type=float, help="on/off the court: moving median over this long a window of the track")
    parser.add_argument("--goalline_margin_m", default=1.0, type=float, help="beyond a goal line by more than this: off the court")
    parser.add_argument("--gk_goal_dist_m", default=3.0, type=float, help="goalkeeper: within this of the goal line...")
    parser.add_argument("--gk_max_offcentre_m", default=2.5, type=float, help="...and this of the goal's centre line")
    parser.add_argument("--gk_min_frames", default=5, type=int, help="goalkeeper: at least this many frames there")
    parser.add_argument("--other_factor", default=3.0, type=float, help="'other' if a track's median distance to its centre exceeds this x the median")
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--no_video", action="store_true")
    args = parser.parse_args()
    for v in args.videos:
        classify(args, v)
