# Jersey-number based track repair: split tracks whose confident number changes for good, then merge tracks of the
# same team + same number that do not overlap in time (re-entry after leaving the frame / the court).
#
# Inputs
#   <tracks_dir>/<name>.npz                     sam2_track.py output (frame, track_id, bbox, ...)
#   <reads>                                     per-crop jersey reads: frame, track_id, <tag>, <tag>_conf (jersey_read)
#   <teams_folder>/<name>_teams_frames.csv      team_classify.py: per-frame team cluster (team_frame), track team
#                                               (team_track, used for goalkeepers) and role
#   <court_folder>/<name>_court_positions.csv   optional: court x/y in m, for the re-entry plausibility check
# Outputs (<output_folder>)
#   <name>.npz           same arrays as the input, track_id remapped; orig_track_id keeps the input id
#                        (the SAM 3D Body / court / team outputs stay keyed by (frame, orig_track_id))
#   <name>_jersey.csv    per final track: number, team, vote score, member segments; with a lineup also source
#                        (read / exclusion / exclusion+read), player name, free lineup numbers if still unknown
#   <name>_fixes.txt     every split / merge / conflict with its evidence
#
# Rules (all from confident reads only: conf >= --min_conf, weight = conf)
#   vote   : number with the highest summed weight, kept if weight >= --min_score and > 50% of the track's weight
#   split  : a track is cut where the reads before are number A and after are number B != A, each side with
#            weight >= --split_score and share >= --split_share (short foreign reads from occluders never qualify);
#            the cut moves to the biggest box jump between the last A and the first B read, if there is one;
#            numbers one digit apart (11/71, 7/17) never split: the 4B VLM confuses thin 1/7 strokes
#   unique : two segments of one team with one number that overlap in time -> the weaker loses its number
#   merge  : segments of one team with one number, no time overlap (<= --max_overlap frames) and, with court
#            positions, end -> start distance reachable at --max_speed m/s (+ --pos_slack m) -> one id
#
# Optional match lineup (--lineup, default <lineup_folder>/<name>.json if it exists; format: lineups/tatabanya.json):
#   mapping : each roster goes to the kit cluster whose confident reads fall into it most (logged with the margin)
#   filter  : a track only votes over its roster (goalkeepers: the gk numbers, on-court players: the others,
#             bench / sideline: all; clusters without a roster, e.g. a goalkeeper-kit or referee cluster: the
#             union, and a number in one roster only names the team) -> misreads outside the lineup vanish, so reads
#             down to --lineup_min_conf count, with --lineup_min_score; confident off-roster reads are logged
#   exclude : an on-court player / goalkeeper still without a number can only be a roster number that no teammate
#             segment overlapping it in time carries; one left -> that number, else the reads re-vote over the
#             free numbers (weight >= --exclusion_min_score), else the free numbers are written out (<= --max_candidates)
import argparse
import csv
import itertools
import json
import os
from collections import Counter, defaultdict

import numpy as np


def load_reads(path, tag, min_conf):
    reads = defaultdict(list)  # track -> [(frame, number, conf)]
    with open(path) as f:
        for r in csv.DictReader(f):
            v, c = r[tag], float(r.get(tag + "_conf") or 0)
            if v and c >= min_conf:
                reads[int(r["track_id"])].append((int(r["frame"]), v, c))
    for v in reads.values():
        v.sort()
    return reads


def vote(reads, min_score):
    sc = Counter()
    for _, v, c in reads:
        sc[v] += c
    if not sc:
        return "", 0.0
    top, s = sc.most_common(1)[0]
    return (top, s) if s >= min_score and s > 0.5 * sum(sc.values()) else ("", s)


def side_majority(reads):
    sc = Counter()
    for _, v, c in reads:
        sc[v] += c
    if not sc:
        return "", 0.0, 0.0
    top, s = sc.most_common(1)[0]
    return top, s, s / sum(sc.values())


def one_edit(a, b):
    """True if a and b differ by one digit substitution, insertion or deletion (11/71, 7/17): a misread is as likely
    as a real identity change, so such pairs never split a track."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def find_split(reads, score, share):
    """Frame where the confident number changes from A to B for good, or None."""
    best = None
    for k in range(1, len(reads)):
        if reads[k][0] == reads[k - 1][0]:
            continue
        a, sa, ha = side_majority(reads[:k])
        b, sb, hb = side_majority(reads[k:])
        if a and b and a != b and not one_edit(a, b) and sa >= score and sb >= score and ha >= share and hb >= share:
            m = min(sa, sb)
            if best is None or m > best[0]:
                # cut after the last A read before the first B read
                last_a = max(f for f, v, _ in reads[:k] if v == a)
                first_b = min(f for f, v, _ in reads[k:] if v == b)
                best = (m, (last_a + first_b + 1) // 2, a, b, sa, sb)
    return best


def refine_cut(boxes, fr, reads, a, b, cut):
    """Move the cut to the biggest box jump (centre shift / box height) between the last A and the first B read."""
    last_a = max(f for f, v, _ in reads if v == a and f < cut)
    first_b = min(f for f, v, _ in reads if v == b and f >= cut)
    order = np.argsort(fr)
    fr, boxes = fr[order], boxes[order]
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1)
    jump = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1) / h[1:]]
    win = (fr > last_a) & (fr <= first_b)
    if not win.any():
        return cut
    k = np.flatnonzero(win)[np.argmax(jump[win])]
    return int(fr[k]) if jump[k] > 0.15 else cut


def load_lineup(path):
    with open(path) as f:
        teams = json.load(f)["teams"]
    return [dict(name=t["name"], all={str(p["number"]) for p in t["players"]},
                 gk={str(p["number"]) for p in t["players"] if p.get("gk")},
                 names={str(p["number"]): p.get("name", "") for p in t["players"]}) for t in teams]


def map_lineup(lineup, kit_clusters, track_team, reads, min_conf, log):
    """Roster index per kit cluster: the assignment under which most confident read weight lands in the rosters."""
    w = defaultdict(float)
    for t, rs in reads.items():
        for _, v, c in rs:
            if c >= min_conf:
                for i, L in enumerate(lineup):
                    if v in L["all"]:
                        w[(track_team.get(t), i)] += c
    scored = sorted(((sum(w[(c, i)] for c, i in zip(kit_clusters, perm)), perm)
                     for perm in itertools.permutations(range(len(lineup)), len(kit_clusters))), reverse=True)
    best, perm = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    m = dict(zip(kit_clusters, perm))
    log.append("LINEUP " + ", ".join(f"cluster {c} = {lineup[i]['name']}" for c, i in m.items()) +
               f" (read weight in roster {best:.1f} vs {second:.1f} swapped)")
    return m


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    name = args.name
    d = dict(np.load(os.path.join(args.tracks_dir, f"{name}.npz")))
    frames, tids = d["frame"].astype(int), d["track_id"].astype(int)
    lineup_path = args.lineup or os.path.join(args.lineup_folder, f"{name}.json")
    lineup = load_lineup(lineup_path) if os.path.exists(lineup_path) else None
    reads = load_reads(args.reads, args.tag, min(args.min_conf, args.lineup_min_conf) if lineup else args.min_conf)
    min_score = args.lineup_min_score if lineup else args.min_score
    if args.fps is None:
        args.fps = float(d.get("fps", 30.0))
    log = []

    team_frame, team_track, role_frame = {}, {}, {}
    with open(os.path.join(args.teams_folder, f"{name}_teams_frames.csv")) as f:
        for r in csv.DictReader(f):
            key = (int(r["frame"]), int(r["track_id"]))
            team_frame[key], team_track[key], role_frame[key] = int(r["team_frame"]), int(r["team_track"]), r["role"]

    def majority(table, t, fr, default):
        c = Counter(table[(f, t)] for f in fr if (f, t) in table)
        return c.most_common(1)[0][0] if c else default

    def team_role(t, fr):
        """Kit cluster and role; goalkeepers wear their own kit, so their team is team_classify's track-level team
        (goal side), not the per-frame kit cluster."""
        role = majority(role_frame, t, fr, "other")
        return majority(team_track if role == "goalkeeper" else team_frame, t, fr, -1), role

    roster_of, cand_of = {}, lambda team, role: None
    if lineup:
        with open(os.path.join(args.teams_folder, f"{name}_teams_kits.json")) as f:
            kit_clusters = sorted(int(k) for k in json.load(f))
        track_tr = {t: team_role(t, frames[tids == t]) for t in set(tids)}
        track_team = {t: tr[0] for t, tr in track_tr.items()}
        roster_of = map_lineup(lineup, kit_clusters, track_team, reads, args.min_conf, log)
        union = set().union(*(L["all"] for L in lineup))

        def cand_of(team, role):
            if team in roster_of:
                L = lineup[roster_of[team]]
                return L["gk"] if role == "goalkeeper" else L["all"] - L["gk"] if role == "player" else L["all"]
            return union

        for t in sorted(reads):  # double check: confident reads that no roster allows
            cand = cand_of(*track_tr[t])
            off = Counter()
            for _, v, c in reads[t]:
                if c >= args.min_conf and v not in cand:
                    off[v] += c
            for v, s in off.items():
                if s >= args.min_score:
                    log.append(f"NOT IN LINEUP track {t} (cluster {track_team[t]}): #{v} weight {s:.1f} ignored")
            reads[t] = [x for x in reads[t] if x[1] in cand and x[2] >= args.lineup_min_conf]
    pos = {}
    pos_csv = os.path.join(args.court_folder, f"{name}_court_positions.csv")
    if os.path.exists(pos_csv):
        with open(pos_csv) as f:
            for r in csv.DictReader(f):
                pos[(int(r["frame"]), int(r["track_id"]))] = (float(r["x_m"]), float(r["y_m"]))

    # 1. segments: (orig track, first frame, last frame); split where the number changes for good
    segs = []
    for t in sorted(set(tids)):
        fr = frames[tids == t]
        lo, hi = int(fr.min()), int(fr.max())
        sp = find_split(reads.get(t, []), args.split_score, args.split_share)
        if sp:
            _, cut, a, b, sa, sb = sp
            cut = refine_cut(d["bbox"][tids == t], fr, reads[t], a, b, cut)
            segs += [(t, lo, cut - 1), (t, cut, hi)]
            log.append(f"SPLIT track {t} at frame {cut}: {a} (weight {sa:.1f}) -> {b} (weight {sb:.1f})")
        else:
            segs.append((t, lo, hi))

    # 2. per segment: number vote, team (majority of the per-frame team cluster), end points on the court
    info = []
    for t, lo, hi in segs:
        fr = [f for f in frames[tids == t] if lo <= f <= hi]
        team, role = team_role(t, fr)
        cand = cand_of(team, role)
        r = [x for x in reads.get(t, []) if lo <= x[0] <= hi and (cand is None or x[1] in cand)]
        num, s = vote(r, min_score)
        if num and lineup and team not in roster_of:  # e.g. goalkeeper-kit cluster: the number names the team
            owners = [c for c, i in roster_of.items() if num in lineup[i]["all"]]
            if len(owners) == 1:
                log.append(f"TEAM track {t} [{lo}-{hi}] cluster {team} -> {owners[0]}: #{num} only in "
                           f"{lineup[roster_of[owners[0]]]['name']}")
                team = owners[0]
                cand = cand_of(team, role)
        info.append(dict(orig=t, lo=lo, hi=hi, num=num, score=s, team=team, role=role, cand=cand, reads=r,
                         src="read" if num else "", cands=[],
                         start=pos.get((lo, t)), end=pos.get((hi, t)), n=len(fr)))

    # 3. uniqueness: one number per team at a time
    groups = defaultdict(list)
    for i, s in enumerate(info):
        if s["num"]:
            groups[(s["team"], s["num"])].append(i)
    for key, idx in groups.items():
        for i in idx:
            for j in idx:
                a, b = info[i], info[j]
                if i < j and a["num"] and b["num"]:
                    ov = min(a["hi"], b["hi"]) - max(a["lo"], b["lo"]) + 1
                    if ov > args.max_overlap:
                        lose = a if a["score"] < b["score"] else b
                        win = b if lose is a else a
                        log.append(f"CONFLICT team {key[0]} #{key[1]}: tracks {a['orig']} [{a['lo']}-{a['hi']}] and "
                                   f"{b['orig']} [{b['lo']}-{b['hi']}] overlap {ov} frames -> number kept on "
                                   f"{win['orig']} (weight {win['score']:.1f} vs {lose['score']:.1f})")
                        lose["num"] = ""
                        lose["src"] = ""

    # 3b. lineup exclusion: on-court people of a known team without a number
    def overlap(a, b):
        return min(a["hi"], b["hi"]) - max(a["lo"], b["lo"]) + 1

    if lineup:
        for s in sorted(info, key=lambda s: -s["n"]):
            if s["num"] or s["team"] not in roster_of or s["role"] not in ("player", "goalkeeper"):
                continue
            taken = {o["num"] for o in info if o is not s and o["num"] and o["team"] == s["team"]
                     and overlap(o, s) > args.max_overlap}
            cand = s["cand"] - taken
            s["cands"] = sorted(cand, key=int)
            if len(cand) == 1:
                s["num"], s["src"] = s["cands"][0], "exclusion"
                log.append(f"EXCLUSION track {s['orig']} [{s['lo']}-{s['hi']}] team {s['team']} {s['role']}: "
                           f"only #{s['num']} left of the lineup")
                continue
            num, sc = vote([x for x in s["reads"] if x[1] in cand], args.exclusion_min_score)
            if num:
                s["num"], s["score"], s["src"] = num, sc, "exclusion+read"
                log.append(f"EXCLUSION+READ track {s['orig']} [{s['lo']}-{s['hi']}] team {s['team']}: "
                           f"#{num} (weight {sc:.1f}) among {len(cand)} free numbers {'/'.join(s['cands'])}")

    # 4. merge: same team + number, consecutive in time, reachable
    new_id = {}
    next_id = int(tids.max()) + 1
    for i, s in enumerate(info):  # the first segment of an original track keeps its id, split-off parts get new ones
        if i > 0 and info[i - 1]["orig"] == s["orig"]:
            new_id[i] = next_id
            next_id += 1
        else:
            new_id[i] = s["orig"]
    groups = defaultdict(list)
    for i, s in enumerate(info):
        if s["num"]:
            groups[(s["team"], s["num"])].append(i)
    for (team, num), idx in groups.items():
        idx.sort(key=lambda i: info[i]["lo"])
        head = idx[0]
        chain_hi, chain_end, chain_orig = info[head]["hi"], info[head]["end"], info[head]["orig"]
        for j in idx[1:]:
            a, b = dict(info[head], hi=chain_hi, end=chain_end, orig=chain_orig), info[j]
            gap = b["lo"] - a["hi"]
            if gap < -args.max_overlap:
                log.append(f"NO MERGE team {team} #{num}: {a['orig']} and {b['orig']} overlap {-gap} frames")
                head = j
                chain_hi, chain_end, chain_orig = b["hi"], b["end"], b["orig"]
                continue
            if a["end"] and b["start"]:
                dist = float(np.hypot(a["end"][0] - b["start"][0], a["end"][1] - b["start"][1]))
                reach = args.max_speed * max(gap, 1) / args.fps + args.pos_slack
                if dist > reach:
                    log.append(f"NO MERGE team {team} #{num}: {a['orig']} -> {b['orig']} {dist:.1f} m in "
                               f"{gap} frames > {reach:.1f} m")
                    head = j
                    chain_hi, chain_end, chain_orig = b["hi"], b["end"], b["orig"]
                    continue
                where = f", {dist:.1f} m between end and start"
            else:
                where = ", no court positions"
            log.append(f"MERGE team {team} #{num}: track {b['orig']} [{b['lo']}-{b['hi']}] -> id {new_id[head]} "
                       f"(track {a['orig']} [{a['lo']}-{a['hi']}]), gap {gap} frames{where}")
            new_id[j] = new_id[head]
            chain_hi, chain_end, chain_orig = b["hi"], b["end"], b["orig"]  # the chain continues from here

    # 5. remap rows and write
    out_ids = tids.copy()
    for i, s in enumerate(info):
        m = (tids == s["orig"]) & (frames >= s["lo"]) & (frames <= s["hi"])
        out_ids[m] = new_id[i]
    d["orig_track_id"] = tids.astype(np.int32)
    d["track_id"] = out_ids.astype(d["track_id"].dtype)
    np.savez_compressed(os.path.join(args.output_folder, f"{name}.npz"), **d)

    per_final = defaultdict(list)
    for i, s in enumerate(info):
        per_final[new_id[i]].append(s)
    with open(os.path.join(args.output_folder, f"{name}_jersey.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "number", "team", "score", "segments", "source", "name", "candidates"])
        for fid in sorted(per_final):
            ss = per_final[fid]
            num = next((s["num"] for s in ss if s["num"]), "")
            src = next((s["src"] for s in ss if s["num"]), "")
            team = ss[0]["team"]
            nm = lineup[roster_of[team]]["names"].get(num, "") if num and team in roster_of else ""
            cands = ss[0]["cands"] if not num and len(ss[0]["cands"]) <= args.max_candidates else []
            w.writerow([fid, num, team, round(sum(s["score"] for s in ss if s["num"] == num), 2),
                        " ".join(f"{s['orig']}[{s['lo']}-{s['hi']}]" for s in ss), src, nm, "/".join(cands)])
    with open(os.path.join(args.output_folder, f"{name}_fixes.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    print(f"{name}: {len(set(tids))} tracks -> {len(set(out_ids))}; "
          f"{sum(1 for s in info if s['num'])} segments with a number")
    print("\n".join(log) if log else "no fixes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--reads", required=True, help="per-crop jersey reads csv")
    p.add_argument("--tag", default="q4b", help="column of the read number (and <tag>_conf)")
    p.add_argument("--tracks_dir", default="./tracks")
    p.add_argument("--teams_folder", default="./output/teams")
    p.add_argument("--court_folder", default="./output/court")
    p.add_argument("--output_folder", default="./tracks_jersey")
    p.add_argument("--min_conf", default=0.8, type=float)
    p.add_argument("--min_score", default=2.0, type=float)
    p.add_argument("--split_score", default=4.0, type=float)
    p.add_argument("--split_share", default=0.6, type=float)
    p.add_argument("--max_overlap", default=5, type=int, help="frames two segments may overlap and still be one person")
    p.add_argument("--max_speed", default=8.0, type=float, help="m/s, handball sprint ~8-9 m/s")
    p.add_argument("--pos_slack", default=2.0, type=float, help="m, court position noise")
    p.add_argument("--fps", default=None, type=float, help="default: the tracks file's fps")
    p.add_argument("--lineup", default=None, help="match lineup json (default <lineup_folder>/<name>.json if present)")
    p.add_argument("--lineup_folder", default="./lineups")
    p.add_argument("--lineup_min_conf", default=0.8, type=float, help="read confidence floor with a lineup")
    p.add_argument("--lineup_min_score", default=2.0, type=float, help="vote weight needed with a lineup")
    p.add_argument("--exclusion_min_score", default=1.0, type=float,
                   help="vote weight needed once the lineup + teammates leave only a few free numbers")
    p.add_argument("--max_candidates", default=3, type=int, help="write the free lineup numbers up to this many")
    main(p.parse_args())
