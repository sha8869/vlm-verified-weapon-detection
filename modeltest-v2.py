import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLOWorld

# ==========================================
# KAGGLE & DEFAULT CONFIGURATION
# ==========================================
IS_KAGGLE = Path("/kaggle/working").exists()

DEFAULT_VIDEO_PATH = "/kaggle/input/your-dataset/input12.mp4" if IS_KAGGLE else "input12.mp4"
DEFAULT_OUTPUT_DIR = "/kaggle/working/dataset/yolo_world_mined" if IS_KAGGLE else "dataset/yolo_world_mined"
DEFAULT_WEIGHTS = "yolov8x-worldv2.pt"

IMGSZ = 1280                          # High-res for distant/handheld weapons
CONF_THRESHOLD = 0.12                 # Low threshold to catch blurry/small objects
FRAME_STRIDE = 4                      # Process every 4th frame
DEDUP_IOU_THRESH = 0.60               # Avoid saving duplicates of the same stationary object
DEDUP_FRAME_WINDOW = 12

# Target classes we want to mine
TARGET_CLASSES = [
    "handgun", "pistol", "revolver", "firearm", "rifle", "shotgun", "weapon", "knife"
]

# Distractor classes force YOLO-World to compete weapons against everyday lookalikes
DISTRACTOR_CLASSES = [
    "smartphone", "cell phone", "wallet", "remote control",
    "umbrella", "flashlight", "bottle", "bag", "person"
]


# ==========================================
# HELPERS
# ==========================================
def compute_iou(box_a, box_b) -> float:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def enhance_if_dark(frame: np.ndarray) -> np.ndarray:
    """Boost shadow visibility on dim CCTV footage without touching well-lit frames."""
    gray_mean = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
    if gray_mean >= 65.0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def parse_args():
    parser = argparse.ArgumentParser(description="Kaggle Headless YOLO-World v2 Hard-Sample Miner")
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO_PATH, help="Path to input video")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS, help="YOLO-World weights")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="Detection confidence threshold")
    parser.add_argument("--stride", type=int, default=FRAME_STRIDE, help="Process every Nth frame")
    parser.add_argument("--multi-class", action="store_true", help="Keep separate class IDs instead of single class 0")
    parser.add_argument("--save-preview", action="store_true", help="Save annotated frames to previews/ folder")
    return parser.parse_args()


# ==========================================
# MAIN MINING LOOP (HEADLESS KAGGLE-SAFE)
# ==========================================
def main():
    args = parse_args()

    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Video not found: {args.video}")

    save_root = Path(args.output)
    (save_root / "images").mkdir(parents=True, exist_ok=True)
    (save_root / "labels").mkdir(parents=True, exist_ok=True)
    (save_root / "crops").mkdir(parents=True, exist_ok=True)
    if args.save_preview:
        (save_root / "previews").mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading '{args.weights}' on {device} (imgsz={IMGSZ})...")
    model = YOLOWorld(args.weights)
    model.to(device)

    all_classes = TARGET_CLASSES + DISTRACTOR_CLASSES
    target_set = set(TARGET_CLASSES)
    model.set_classes(all_classes)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {args.video}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_idx = 0
    saved_frames = 0
    saved_boxes = 0
    recent_boxes = []
    t_start = time.time()

    print(f"Mining '{args.video}' ({total_frames} frames, stride={args.stride}) -> '{save_root}'")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % args.stride != 0:
            continue

        h, w = frame.shape[:2]
        infer_frame = enhance_if_dark(frame)
        preview_frame = frame.copy() if args.save_preview else None

        results = model.predict(
            infer_frame,
            imgsz=IMGSZ,
            conf=args.conf,
            iou=0.45,
            device=device,
            verbose=False,
        )

        recent_boxes = [(f, b) for (f, b) in recent_boxes if frame_idx - f <= DEDUP_FRAME_WINDOW]
        frame_labels = []

        for box_idx, box in enumerate(results[0].boxes):
            cls_idx = int(box.cls[0])
            cls_name = all_classes[cls_idx]
            conf = float(box.conf[0])

            if cls_name not in target_set:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 + 4 or y2 <= y1 + 4:
                continue

            coords = (x1, y1, x2, y2)

            if args.save_preview:
                cv2.rectangle(preview_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    preview_frame, f"{cls_name} {conf:.2f}",
                    (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
                )

            if any(compute_iou(coords, prev_box) >= DEDUP_IOU_THRESH for _, prev_box in recent_boxes):
                continue

            recent_boxes.append((frame_idx, coords))

            # Proportional crop from CLEAN original frame
            bw, bh = x2 - x1, y2 - y1
            pad_x, pad_y = max(60, int(bw * 0.5)), max(60, int(bh * 0.5))
            crop = frame[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]

            crop_name = f"f{frame_idx:06d}_b{box_idx:02d}_{cls_name}_{int(conf * 100)}.jpg"
            cv2.imwrite(str(save_root / "crops" / crop_name), crop)

            export_cls = cls_idx if args.multi_class else 0
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            nw = bw / w
            nh = bh / h
            frame_labels.append(f"{export_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            saved_boxes += 1

        if frame_labels:
            stem = f"f{frame_idx:06d}"
            cv2.imwrite(str(save_root / "images" / f"{stem}.jpg"), frame)
            (save_root / "labels" / f"{stem}.txt").write_text("\n".join(frame_labels) + "\n", encoding="utf-8")
            if args.save_preview:
                cv2.imwrite(str(save_root / "previews" / f"{stem}_vis.jpg"), preview_frame)
            saved_frames += 1

        if frame_idx % 300 == 0:
            pct = (100.0 * frame_idx / total_frames) if total_frames > 0 else 0.0
            print(f"  ... frame {frame_idx}/{total_frames} ({pct:.1f}%) | saved_frames={saved_frames} | boxes={saved_boxes}")

    cap.release()
    print(
        f"Done in {time.time() - t_start:.1f}s! "
        f"Saved {saved_frames} labeled full frames ({saved_boxes} unique boxes) to '{save_root}'."
    )


if __name__ == "__main__":
    main()
