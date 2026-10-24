"""Zero-shot ball detection with SAM 3 (text prompt), frame by frame.

The vision encoder runs once per frame; every text prompt reuses its features.
Writes per prompt: output/ball/<video>_sam3_<prompt>.npz (all candidates above --threshold),
<video>_sam3_<prompt>.mp4 (overlay) and one <video>_sam3_stats.json for the run.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm
from transformers import Sam3Model, Sam3Processor


def read_frames(path, start, n, stride):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, ids, t = [], [], start
    while n <= 0 or len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        if (t - start) % stride == 0:
            frames.append(f)
            ids.append(t)
        t += 1
    cap.release()
    return frames, ids, fps


def draw(frame, boxes, scores, show_thresh):
    vis = frame.copy()
    order = np.argsort(-scores)
    for rank, k in enumerate(order):
        if scores[k] < show_thresh:
            continue
        x1, y1, x2, y2 = boxes[k].astype(int)
        c = (0, 255, 255) if rank == 0 else (0, 140, 255)  # best: yellow, others: orange
        cv2.rectangle(vis, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), c, 2)
        cv2.putText(vis, f"{scores[k]:.2f}", (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
    return vis


def main_video(args):
    """Sam3VideoModel: text prompt, detection + tracking with object IDs (no box exemplars in this API)."""
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    device = "cuda"
    gpu_idle = torch.cuda.mem_get_info()
    t0 = time.time()
    processor = Sam3VideoProcessor.from_pretrained(args.model)
    model = Sam3VideoModel.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    load_s = time.time() - t0
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]

    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        frames, frame_ids, fps = read_frames(video, args.start, args.frames, args.stride)
        H, W = frames[0].shape[:2]
        for p in prompts:
            print(f"{name}: {len(frames)} frames, video mode, prompt '{p}'")
            torch.cuda.reset_peak_memory_stats()
            s = time.time()
            session = processor.init_video_session(video=[cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames],
                                                   inference_device=device, video_storage_device="cpu",
                                                   processing_device="cpu",  # fp32 preprocessing of all frames: ~5 GB on GPU
                                                   dtype=torch.bfloat16)
            processor.add_text_prompt(session, p)
            init_s = time.time() - s
            rows = []  # frame, obj_id, x1, y1, x2, y2, score, cx, cy, area
            tag = p.replace(" ", "_") + "_video"
            writer = cv2.VideoWriter(os.path.join(args.output_folder, f"{name}_sam3_{tag}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride, (W, H))
            s = time.time()
            with torch.inference_mode():
                for out in tqdm(model.propagate_in_video_iterator(session), total=len(frames), desc=p):
                    res = processor.postprocess_outputs(session, out)
                    k = out.frame_idx
                    ids = res["object_ids"].cpu().numpy().reshape(-1)
                    boxes = res["boxes"].float().cpu().numpy().reshape(-1, 4)
                    scores = res["scores"].float().cpu().numpy().reshape(-1)
                    masks = res["masks"].cpu().numpy().astype(bool)
                    for i, b, sc, m in zip(ids, boxes, scores, masks):
                        ys, xs = np.nonzero(m)
                        cx, cy = (xs.mean(), ys.mean()) if len(xs) else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                        rows.append((frame_ids[k], i, *b, sc, cx, cy, len(xs)))
                    vis = draw(frames[k], boxes, scores, 0.0)
                    for i, b in zip(ids, boxes):
                        cv2.putText(vis, f"id{i}", (int(b[0]), int(b[3]) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (255, 255, 255), 2, cv2.LINE_AA)
                    writer.write(vis)
            prop_s = time.time() - s
            writer.release()
            a = np.array(rows, dtype=np.float64).reshape(-1, 10)
            np.savez(os.path.join(args.output_folder, f"{name}_sam3_{tag}.npz"), rows=a,
                     columns=np.array(["frame", "obj_id", "x1", "y1", "x2", "y2", "score", "cx", "cy", "area"]),
                     frame_ids=np.array(frame_ids))
            n_per_frame = np.array([(a[:, 0] == t).sum() for t in frame_ids])
            stats = {"video": name, "prompt": p, "mode": "video", "frames": len(frames), "load_s": load_s,
                     "init_s": init_s, "s_per_frame": prop_s / len(frames),
                     "gpu_peak_torch_gb": torch.cuda.max_memory_reserved() / 1e9,
                     "gpu_used_minus_idle_gb": (gpu_idle[0] - torch.cuda.mem_get_info()[0]) / 1e9,
                     "objects": int(len(np.unique(a[:, 1]))) if len(a) else 0,
                     "frames_with_obj": float((n_per_frame > 0).mean()),
                     "objs_per_frame_mean": float(n_per_frame.mean()),
                     "frames_per_object": {int(i): int((a[:, 1] == i).sum()) for i in np.unique(a[:, 1])}}
            with open(os.path.join(args.output_folder, f"{name}_sam3_{tag}_stats.json"), "w") as fh:
                json.dump(stats, fh, indent=2)
            print(json.dumps(stats, indent=2))


def main(args):
    if args.video:
        return main_video(args)
    device = "cuda"
    gpu_idle = torch.cuda.mem_get_info()
    t0 = time.time()
    processor = Sam3Processor.from_pretrained(args.model)
    model = Sam3Model.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    load_s = time.time() - t0
    print(f"model loaded in {load_s:.1f} s")

    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    text = {}
    with torch.inference_mode():
        for p in prompts:
            ti = processor(text=p, return_tensors="pt").to(device)
            text[p] = (ti.input_ids, ti.attention_mask)

    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        frames, frame_ids, fps = read_frames(video, args.start, args.frames, args.stride)
        H, W = frames[0].shape[:2]
        print(f"{name}: {len(frames)} frames, {W}x{H} @ {fps:.2f} fps, prompts {prompts}")

        rows = {p: [] for p in prompts}  # frame, x1, y1, x2, y2, score, cx, cy, area
        writers = {p: cv2.VideoWriter(os.path.join(args.output_folder, f"{name}_sam3_{p.replace(' ', '_')}.mp4"),
                                      cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride, (W, H)) for p in prompts}
        t_vision, t_prompt = [], []
        torch.cuda.reset_peak_memory_stats()
        for f, t in zip(tqdm(frames, desc=name), frame_ids):
            torch.cuda.synchronize(); s = time.time()
            with torch.inference_mode():
                inp = processor(images=cv2.cvtColor(f, cv2.COLOR_BGR2RGB), return_tensors="pt").to(device)
                vis_emb = model.get_vision_features(pixel_values=inp.pixel_values.to(torch.bfloat16))
            torch.cuda.synchronize(); t_vision.append(time.time() - s)
            for p in prompts:
                s = time.time()
                with torch.inference_mode():
                    out = model(vision_embeds=vis_emb, input_ids=text[p][0], attention_mask=text[p][1])
                    res = processor.post_process_instance_segmentation(
                        out, threshold=args.threshold, mask_threshold=0.5,
                        target_sizes=inp.get("original_sizes").tolist())[0]
                torch.cuda.synchronize(); t_prompt.append(time.time() - s)
                boxes = res["boxes"].float().cpu().numpy().reshape(-1, 4)
                scores = res["scores"].float().cpu().numpy().reshape(-1)
                masks = res["masks"].cpu().numpy().astype(bool)
                for b, sc, m in zip(boxes, scores, masks):
                    ys, xs = np.nonzero(m)
                    cx, cy = (xs.mean(), ys.mean()) if len(xs) else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    rows[p].append((t, *b, sc, cx, cy, len(xs)))
                writers[p].write(draw(f, boxes, scores, args.show_threshold))

        for w in writers.values():
            w.release()
        stats = {"video": name, "frames": len(frames), "size": [W, H], "fps": fps, "stride": args.stride,
                 "threshold": args.threshold, "load_s": load_s,
                 "vision_s_per_frame": float(np.median(t_vision)),
                 "prompt_s_per_frame": float(np.median(t_prompt)),
                 "gpu_peak_torch_gb": torch.cuda.max_memory_reserved() / 1e9,
                 "gpu_used_minus_idle_gb": (gpu_idle[0] - torch.cuda.mem_get_info()[0]) / 1e9,
                 "prompts": {}}
        for p in prompts:
            a = np.array(rows[p], dtype=np.float64).reshape(-1, 9)
            np.savez(os.path.join(args.output_folder, f"{name}_sam3_{p.replace(' ', '_')}.npz"),
                     rows=a, columns=np.array(["frame", "x1", "y1", "x2", "y2", "score", "cx", "cy", "area"]),
                     frame_ids=np.array(frame_ids))
            best = {}
            for r in a:
                best[int(r[0])] = max(best.get(int(r[0]), 0.0), r[5])
            bs = np.array([best.get(t, 0.0) for t in frame_ids])
            sizes = np.sqrt(np.maximum((a[:, 3] - a[:, 1]) * (a[:, 4] - a[:, 2]), 0)) if len(a) else np.zeros(0)
            stats["prompts"][p] = {
                "candidates": int(len(a)),
                "frames_with_det": {str(th): float((bs >= th).mean()) for th in (0.1, 0.3, 0.5, 0.7)},
                "dets_per_frame_ge_0.5": float((a[:, 5] >= 0.5).sum() / len(frames)) if len(a) else 0.0,
                "best_score_median": float(np.median(bs)),
                "box_size_px_median": float(np.median(sizes)) if len(sizes) else None,
            }
        with open(os.path.join(args.output_folder, f"{name}_sam3_stats.json"), "w") as fh:
            json.dump(stats, fh, indent=2)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--output_folder", default="./output/ball")
    parser.add_argument("--model", default="facebook/sam3")
    parser.add_argument("--prompts", default="handball,ball", help="comma separated text prompts")
    parser.add_argument("--threshold", default=0.1, type=float, help="keep candidates above this score")
    parser.add_argument("--show_threshold", default=0.3, type=float, help="draw candidates above this score")
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--frames", default=0, type=int, help="0 = all")
    parser.add_argument("--stride", default=1, type=int)
    parser.add_argument("--video", action="store_true", help="Sam3VideoModel: detection + tracking with object IDs")
    main(parser.parse_args())
