# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe
import json
import os

import numpy as np
import torch
from PIL import Image

from loaders.base_loader import BaseLoader
from utils.tw.pose import PoseTW


class DepthCamLoader(BaseLoader):
    """
    Loader for aligned RGB + depth data from a depth camera.

    Expects a directory containing:
      - rgb_*.jpg  : RGB images
      - depth_*.npy: Aligned depth maps (float32, unit: mm)
      - camera_intrinsics.json: Pinhole intrinsics with keys fx, fy, cx, cy

    Depth and intrinsics are assumed to be in mm; depth is converted to meters
    internally. Intrinsics fx/fy/cx/cy are in pixels (standard convention).

    Since no 6DoF trajectory is available, each frame is processed independently
    with the camera frame treated as the world frame (identity pose). Gravity is
    assumed to point in the -Y direction of the camera frame (standard for a
    forward-facing camera), which is mapped to -Z world via a Y->Z swap rotation.
    """

    camera = "rgb"
    device_name = "DepthCamera"

    def __init__(
        self,
        data_dir: str,
        start_frame: int = 0,
        max_frames: int | None = None,
        skip_frames: int = 1,
    ):
        self.data_dir = data_dir
        self.resize = None  # set by BoxerNet after init

        # Load intrinsics
        intr_path = os.path.join(data_dir, "camera_intrinsics.json")
        with open(intr_path) as f:
            intr = json.load(f)
        self.fx = float(intr["fx"])
        self.fy = float(intr["fy"])
        self.cx = float(intr["cx"])
        self.cy = float(intr["cy"])
        self.img_w = int(intr["width"])
        self.img_h = int(intr["height"])

        # Pair RGB and depth files by filename stem
        all_files = os.listdir(data_dir)
        rgb_stems = {
            f[len("rgb_") : -len(".jpg")]
            for f in all_files
            if f.startswith("rgb_") and f.endswith(".jpg")
        }
        depth_stems = {
            f[len("depth_") : -len(".npy")]
            for f in all_files
            if f.startswith("depth_") and f.endswith(".npy")
        }
        common_stems = sorted(rgb_stems & depth_stems)
        if len(common_stems) == 0:
            raise RuntimeError(f"No matched RGB+depth pairs found in {data_dir}")

        # Apply skip / start / max
        common_stems = common_stems[start_frame::skip_frames]
        if max_frames is not None:
            common_stems = common_stems[:max_frames]

        self.stems = common_stems
        self.length = len(self.stems)
        self.index = 0

        print(f"==> DepthCamLoader: {self.length} frames from {data_dir}")
        print(f"    intrinsics: fx={self.fx:.2f} fy={self.fy:.2f} "
              f"cx={self.cx:.2f} cy={self.cy:.2f}  [{self.img_w}x{self.img_h}]")

        # Gravity assumption: camera Y-axis points down, gravity = -Y_cam.
        # We apply a Y->Z swap so that world-Z points down (Boxer convention).
        # R_world_cam = [[1,0,0],[0,0,1],[0,-1,0]]  (same as SUNRGBD)
        self._T_wr_data = torch.tensor(
            [1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0], dtype=torch.float32
        )
        self._R_wc = self._T_wr_data[:9].reshape(3, 3).numpy().astype(np.float32)
        self._t_wc = self._T_wr_data[9:].numpy().astype(np.float32)

        self._init_prefetch()

    def load(self, idx: int) -> dict:
        stem = self.stems[idx]
        rgb_path = os.path.join(self.data_dir, f"rgb_{stem}.jpg")
        depth_path = os.path.join(self.data_dir, f"depth_{stem}.npy")

        # --- RGB ---
        img = Image.open(rgb_path).convert("RGB")
        W, H = img.size

        # --- Intrinsics (scale if resized) ---
        if self.resize is not None:
            scale_x = self.resize / W
            scale_y = self.resize / H
            img = img.resize((self.resize, self.resize), Image.BILINEAR)
            resW, resH = self.resize, self.resize
        else:
            scale_x = scale_y = 1.0
            resW, resH = W, H

        fx = self.fx * scale_x
        fy = self.fy * scale_y
        cx = self.cx * scale_x
        cy = self.cy * scale_y

        img_np = np.array(img)
        img_torch = self.img_to_tensor(img_np)
        cam = self.pinhole_from_K(resW, resH, fx, fy, cx, cy)

        # --- Depth (mm -> meters) ---
        depth_mm = np.load(depth_path).astype(np.float32)
        depth_m = depth_mm / 1000.0  # convert mm to meters

        if self.resize is not None:
            depth_pil = Image.fromarray(depth_m)
            depth_pil = depth_pil.resize((self.resize, self.resize), Image.NEAREST)
            depth_m = np.array(depth_pil)

        # --- Semi-dense points in world frame ---
        sdp_w = self.sdp_from_depth(depth_m, fx, fy, cx, cy, self._R_wc, self._t_wc)

        # Use frame index as timestamp (nanoseconds placeholder)
        time_ns = idx * 100_000_000  # 10 Hz placeholder

        return {
            "img0": img_torch.float(),
            "cam0": cam.float(),
            "T_world_rig0": PoseTW(self._T_wr_data.clone()),
            "sdp_w": sdp_w,
            "time_ns0": time_ns,
            "rotated0": torch.tensor([False]),
        }
