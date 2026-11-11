# Jersey-number reading per person and frame: torso crop from the SAM 3D Body 2D keypoints, zero-shot VLM
# (Qwen3-VL-4B-Instruct) reads the number, confidence = product of the digit-token probabilities.
#
# Inputs   <video>, <results_folder>/<name>_results.pkl (run_video.py --tracks_dir output: track_id, bbox, keypoints)
# Output   <output_folder>/<name>_jersey_reads.csv: frame, track_id, box_h, torso_h, facing, number, number_conf, raw
#          (read by jersey_track_fix.py --reads ... --tag number)
#
# Measured on tatabanya / teszt_video_5mp against hand-labelled track numbers (JATEKOS_DETEKCIO.md, sections 6-7):
# with conf >= 0.8 and a confidence-weighted vote per track, 14/15 and 5/6 numbered tracks right, 0 false numbers on
# referees/staff; Qwen3-VL-8B was no better and 5x slower. Torso below ~20 px is unreadable at any model size.
import argparse
import csv
import os
import pickle
import re
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

L_SH, R_SH, L_HIP, R_HIP = 5, 6, 9, 10  # MHR70
PROMPT = ("This is a crop of a handball player's torso. What is the jersey number printed on the shirt? "
          "Answer with the digits only. If no number is clearly readable, answer: none")


def facing(kp):
    """back / front / side from the 2D shoulders: left shoulder on the image left -> back to the camera."""
    dx = kp[L_SH, 0] - kp[R_SH, 0]
    torso_h = abs((kp[L_HIP, 1] + kp[R_HIP, 1]) / 2 - (kp[L_SH, 1] + kp[R_SH, 1]) / 2)
    if abs(dx) < 0.35 * max(torso_h, 1):
        return "side"
    return "back" if dx < 0 else "front"


def torso_crop_box(kp, box, W, H):
    pts = kp[[L_SH, R_SH, L_HIP, R_HIP]]
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    x1, x2, y1, y2 = x1 - 0.25 * w, x2 + 0.25 * w, y1 - 0.10 * h, y2 + 0.05 * h
    bx1, by1, bx2, by2 = box
    x1, y1, x2, y2 = max(x1, bx1), max(y1, by1), min(x2, bx2), min(y2, by2)
    x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
    return (x1, y1, x2, y2) if x2 - x1 >= 4 and y2 - y1 >= 4 else None


class Reader:
    def __init__(self, model_id, min_h):
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        self.min_h = min_h

    @torch.no_grad()
    def __call__(self, crops_bgr):
        imgs = []
        for c in crops_bgr:
            im = Image.fromarray(c[:, :, ::-1])
            if im.height < self.min_h:  # upscale small crops (bicubic)
                s = self.min_h / im.height
                im = im.resize((max(28, round(im.width * s)), self.min_h), Image.BICUBIC)
            imgs.append(im)
        inp = self.proc(text=[self.text] * len(imgs), images=imgs, return_tensors="pt", padding=True).to("cuda")
        out = self.model.generate(**inp, max_new_tokens=6, do_sample=False, output_scores=True,
                                  return_dict_in_generate=True)
        gen = out.sequences[:, inp["input_ids"].shape[1]:]
        probs = torch.stack([torch.softmax(sc.float(), -1).gather(1, gen[:, k:k + 1]).squeeze(1)
                             for k, sc in enumerate(out.scores)], 1).cpu()
        res = []
        for j, s in enumerate(self.proc.batch_decode(gen, skip_special_tokens=True)):
            m = re.search(r"\d{1,2}", s)
            num = m.group(0) if m and "none" not in s.lower() else ""
            toks = [self.proc.tokenizer.decode([int(t)]) for t in gen[j]]
            digit_p = [float(probs[j, k]) for k, t in enumerate(toks) if t.strip().isdigit()]
            conf = float(np.prod(digit_p)) if num and digit_p else 0.0
            res.append((num, round(conf, 4), s.strip()))
        return res


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    reader = Reader(args.model, args.min_h)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        with open(os.path.join(args.results_folder, f"{name}_results.pkl"), "rb") as f:
            res = pickle.load(f)
        people = {t: [(o["track_id"], np.asarray(o["bbox"]), np.asarray(o["pred_keypoints_2d"])) for o in outs]
                  for t, outs in enumerate(res["frames"]) if t % args.step == 0}
        del res
        cap = cv2.VideoCapture(video)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        meta, crops, rows = [], [], []
        t0, t = time.time(), 0

        def flush():
            for m, r in zip(meta, reader(crops)):
                rows.append(m + list(r))
            meta.clear()
            crops.clear()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for tid, box, kp in people.get(t, []):
                cb = torso_crop_box(kp, box, W, H)
                if cb is None:
                    continue
                x1, y1, x2, y2 = cb
                torso_h = abs((kp[L_HIP, 1] + kp[R_HIP, 1]) / 2 - (kp[L_SH, 1] + kp[R_SH, 1]) / 2)
                meta.append([t, int(tid), round(float(box[3] - box[1]), 1), round(float(torso_h), 1), facing(kp)])
                crops.append(frame[y1:y2, x1:x2].copy())
                if len(crops) == args.batch:
                    flush()
            t += 1
        if crops:
            flush()
        cap.release()
        out = os.path.join(args.output_folder, f"{name}_jersey_reads.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "box_h", "torso_h", "facing", "number", "number_conf", "raw"])
            w.writerows(rows)
        print(f"{name}: {len(rows)} crops, {sum(1 for r in rows if r[6] >= 0.8)} confident reads, "
              f"{time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--results_folder", default="./output/videos_sam2")
    p.add_argument("--output_folder", default="./output/jersey")
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--step", default=3, type=int, help="read every N-th frame")
    p.add_argument("--min_h", default=224, type=int, help="upscale crops to at least this height")
    p.add_argument("--batch", default=32, type=int)
    main(p.parse_args())
