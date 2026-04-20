#! /usr/bin/env python3
"""Simple 3D object detection from aligned RGB + depth images.

Usage:
    python detect3d.py --data_dir /path/to/data [--labels chair,table,sofa] [--max_n 20]

Input directory must contain:
    rgb_*.jpg              - RGB images
    depth_*.npy            - Aligned depth maps (float32, mm)
    camera_intrinsics.json - Pinhole intrinsics: fx, fy, cx, cy, width, height

Output is saved to output/<dir_name>/:
    <stem>_3d.jpg          - RGB image with projected 3D boxes
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from boxernet.boxernet import BoxerNet
from loaders.base_loader import BaseLoader
from owl.owl_wrapper import OwlWrapper
from utils.demo_utils import CKPT_PATH
_DEFAULT_CKPT = os.path.join(CKPT_PATH, "boxernet_hw960in4x6d768-wssxpf9p.ckpt")
from utils.image import draw_bb3s, put_text
from utils.taxonomy import load_text_labels
from utils.tw.obb import ObbTW
from utils.tw.pose import PoseTW
from utils.tw.tensor_utils import pad_string, string2tensor


def load_frame(rgb_path, depth_path, intr, resize, R_wc, t_wc):
    """Load one RGB+depth frame, return datum dict."""
    fx0, fy0, cx0, cy0 = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    W0, H0 = intr["width"], intr["height"]

    img = Image.open(rgb_path).convert("RGB")
    scale_x = resize / W0
    scale_y = resize / H0
    img = img.resize((resize, resize), Image.BILINEAR)
    img_np = np.array(img)
    img_torch = torch.from_numpy(img_np).permute(2, 0, 1).float()[None] / 255.0

    fx = fx0 * scale_x
    fy = fy0 * scale_y
    cx = cx0 * scale_x
    cy = cy0 * scale_y

    cam = BaseLoader.pinhole_from_K(resize, resize, fx, fy, cx, cy)

    depth_mm = np.load(depth_path).astype(np.float32)
    depth_m = depth_mm / 1000.0
    sdp_w = BaseLoader.sdp_from_depth(depth_m, fx0, fy0, cx0, cy0, R_wc, t_wc)

    T_wr_data = torch.tensor([1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0], dtype=torch.float32)

    return {
        "img0": img_torch.float(),
        "cam0": cam.float(),
        "T_world_rig0": PoseTW(T_wr_data),
        "sdp_w": sdp_w,
        "time_ns0": 0,
        "rotated0": torch.tensor([False]),
    }, img_np


def visualize(img_np, obb_pr_w, cam, T_wr, labels3d, scores3d, out_path):
    """Project 3D boxes onto RGB image and save."""
    viz = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Random-ish colors per label
    label_colors = {}
    palette = [
        (0, 200, 255), (0, 255, 100), (255, 100, 0),
        (200, 0, 255), (255, 200, 0), (0, 100, 255),
    ]
    for i, lab in enumerate(labels3d):
        if lab not in label_colors:
            label_colors[lab] = palette[len(label_colors) % len(palette)]
    colors = [label_colors[lab] for lab in labels3d]

    if len(obb_pr_w) > 0:
        texts = [f"{lab} {s:.2f}" for lab, s in zip(labels3d, scores3d.tolist())]
        viz = draw_bb3s(
            viz,
            T_world_rig=T_wr,
            cam=cam,
            obbs=obb_pr_w,
            draw_label=True,
            draw_score=False,
            prob_color=False,
            colors=colors,
            texts=texts,
            thickness=2,
            text_sz=0.5,
        )

    # Legend
    for i, (lab, clr) in enumerate(label_colors.items()):
        cv2.rectangle(viz, (8, 8 + i * 22), (22, 22 + i * 22), clr, -1)
        cv2.putText(viz, lab, (26, 20 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, viz)
    return viz


def main():
    parser = argparse.ArgumentParser(description="3D object detection from RGB+depth")
    parser.add_argument("--data_dir", required=True, help="Directory with rgb_*.jpg, depth_*.npy, camera_intrinsics.json")
    parser.add_argument("--labels", default="chair,table,sofa,bed,desk,cabinet,monitor,laptop,cup,bottle,plant", help="Comma-separated object labels")
    parser.add_argument("--thresh2d", type=float, default=0.2, help="2D detection threshold")
    parser.add_argument("--thresh3d", type=float, default=0.3, help="3D box confidence threshold")
    parser.add_argument("--max_n", type=int, default=None, help="Max frames to process")
    parser.add_argument("--skip_n", type=int, default=1, help="Process every N-th frame")
    parser.add_argument("--ckpt", default=_DEFAULT_CKPT, help="BoxerNet checkpoint path")
    parser.add_argument("--output_dir", default="output", help="Output directory")
    args = parser.parse_args()

    # --- Load intrinsics ---
    intr_path = os.path.join(args.data_dir, "camera_intrinsics.json")
    with open(intr_path) as f:
        intr = json.load(f)
    print(f"Intrinsics: fx={intr['fx']:.1f} fy={intr['fy']:.1f} "
          f"cx={intr['cx']:.1f} cy={intr['cy']:.1f}  [{intr['width']}x{intr['height']}]")

    # --- Find paired frames ---
    all_files = os.listdir(args.data_dir)
    rgb_stems = {f[4:-4] for f in all_files if f.startswith("rgb_") and f.endswith(".jpg")}
    depth_stems = {f[6:-4] for f in all_files if f.startswith("depth_") and f.endswith(".npy")}
    stems = sorted(rgb_stems & depth_stems)[::args.skip_n]
    if args.max_n:
        stems = stems[:args.max_n]
    print(f"Found {len(stems)} paired RGB+depth frames")

    # --- Setup output ---
    seq_name = os.path.basename(args.data_dir.rstrip("/"))
    out_dir = os.path.join(args.output_dir, seq_name)
    os.makedirs(out_dir, exist_ok=True)

    # --- Device ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Labels ---
    text_labels = load_text_labels(args.labels.split(","))
    sem_name_to_id = {lab: i for i, lab in enumerate(text_labels)}
    print(f"Labels: {text_labels}")

    # --- Models ---
    owl = OwlWrapper(device, text_prompts=text_labels, min_confidence=args.thresh2d)
    boxernet = BoxerNet.load_from_checkpoint(args.ckpt, device=device)
    resize = boxernet.hw
    print(f"BoxerNet input size: {resize}x{resize}")

    # Pose: identity + Y->Z swap (gravity assumption: camera Y-down → world Z-down)
    T_wr_data = torch.tensor([1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0], dtype=torch.float32)
    R_wc = T_wr_data[:9].reshape(3, 3).numpy().astype(np.float32)
    t_wc = T_wr_data[9:].numpy().astype(np.float32)

    # Precision
    if device == "cuda" and torch.cuda.is_bf16_supported():
        precision = torch.bfloat16
    else:
        precision = torch.float32

    processed = 0
    detected = 0

    for stem in stems:
        rgb_path = os.path.join(args.data_dir, f"rgb_{stem}.jpg")
        depth_path = os.path.join(args.data_dir, f"depth_{stem}.npy")

        datum, img_np = load_frame(rgb_path, depth_path, intr, resize, R_wc, t_wc)

        # 2D detection
        img_255 = datum["img0"].clone() * 255.0
        bb2d, scores2d, label_ints, _ = owl.forward(img_255, False, resize_to_HW=(resize, resize))
        labels2d = [text_labels[i] for i in label_ints]

        processed += 1

        if bb2d.shape[0] == 0:
            print(f"  [{stem}] 0 detections")
            continue

        # 3D lifting
        datum["bb2d"] = bb2d
        with torch.autocast(device_type=device, dtype=precision) if device != "cpu" else torch.no_grad():
            if device == "cpu":
                outputs = boxernet.forward(datum)
            else:
                with torch.autocast(device_type=device, dtype=precision):
                    outputs = boxernet.forward(datum)
        obb_pr_w = outputs["obbs_pr_w"].cpu()[0]

        # Set labels
        sem_ids = torch.tensor([sem_name_to_id.get(l, 0) for l in labels2d], dtype=torch.int32)
        obb_pr_w.set_sem_id(sem_ids)

        # Filter by 3D confidence
        scores3d = obb_pr_w.prob.squeeze(-1)
        keep = scores3d >= args.thresh3d
        obb_pr_w = obb_pr_w[keep]
        scores3d = scores3d[keep]
        labels3d = [labels2d[i] for i in range(len(labels2d)) if keep[i]]

        if len(obb_pr_w) > 0:
            text_data = torch.stack([string2tensor(pad_string(l, 128)) for l in labels3d])
            obb_pr_w.set_text(text_data)

        n3d = len(obb_pr_w)
        print(f"  [{stem}] {bb2d.shape[0]} 2D dets → {n3d} 3D boxes: {labels3d}")
        detected += n3d

        # Visualize
        cam = datum["cam0"].float()
        T_wr = datum["T_world_rig0"].float()
        out_path = os.path.join(out_dir, f"{stem}_3d.jpg")
        visualize(img_np, obb_pr_w, cam, T_wr, labels3d, scores3d, out_path)

    print(f"\nDone: {processed} frames, {detected} total 3D detections")
    print(f"Results saved to: {out_dir}/")


if __name__ == "__main__":
    main()
