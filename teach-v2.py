import argparse
import gc
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)
from ultralytics import RTDETR

# ==========================================
# KAGGLE & ENVIRONMENT SETUP
# ==========================================
IS_KAGGLE = Path("/kaggle/working").exists()

# Keep Hugging Face model cache out of /kaggle/working (19.5 GB cap)
if IS_KAGGLE and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = "/tmp/hf_cache"

# ==========================================
# DEFAULT CONFIGURATION
# ==========================================
DEFAULT_VIDEO_PATH = "/kaggle/input/your-dataset/input5.mp4" if IS_KAGGLE else "input5.mp4"
DEFAULT_STUDENT_MODEL = "/kaggle/input/your-dataset/test.pt" if IS_KAGGLE else "test.pt"
DEFAULT_OUTPUT_DIR = "/kaggle/working/dataset" if IS_KAGGLE else "dataset"

# Models tuned for Kaggle 15 GB T4 VRAM (4-bit NF4 quantization):
#   "Qwen/Qwen3-VL-8B-Instruct"  -> ~7.5 GB VRAM (fast, accurate, safest on 1x T4 15 GB)
#   "Qwen/Qwen3-VL-8B-Thinking"  -> ~7.5 GB VRAM (slower, step-by-step reasoning on blurry scenes)
DEFAULT_TEACHER_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

STUDENT_IMGSZ = 1280          # High-res prevents small weapons from vanishing
CONF_MIN = 0.15               # Low recall floor so clear & blurry items aren't missed
CONF_AUTO_ACCEPT = 0.92       # Only used when --skip-high-conf is passed
VERIFY_ALL_ABOVE_MIN = True   # True = Teacher verifies ALL detections >= CONF_MIN

FRAME_STRIDE = 3              # Process every Nth video frame
DEDUP_IOU_THRESH = 0.55       # Skip duplicate boxes of the same stationary object
DEDUP_FRAME_WINDOW = 15       # Re-verify same spot after N frames in case clarity improves
BLUR_ENHANCE_THRESH = 120.0   # Laplacian variance below this triggers sharpening
MIN_CROP_SIDE = 384           # Upscale small crops so VLM sees structure clearly
MAX_CROP_SIDE = 512           # Cap crop size to prevent VRAM spikes on 15 GB T4
MAX_CONTEXT_SIDE = 960        # Cap full-frame context size for 15 GB T4 KV-cache safety

# Qwen3-VL uses 32x32 visual patch factor; capping max_pixels keeps peak VRAM ~9-11 GB
VLM_MIN_PIXELS = 256 * 32 * 32
VLM_MAX_PIXELS = 768 * 32 * 32


# ==========================================
# HELPER UTILITIES
# ==========================================
def compute_iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def get_blur_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    scale = max_side / float(max(h, w))
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def build_dual_views(frame: np.ndarray, box: tuple):
    """
    Create two complementary views for the VLM:
    1) Context view: full frame with a crisp green box showing posture/scene.
    2) Enhanced crop: proportional padded zoom, upscaled + CLAHE/sharpened for blurry/dark video.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    # View 1: Context Frame (Visual Prompting)
    context = frame.copy()
    thickness = max(2, int(min(h, w) / 300))
    cv2.rectangle(context, (x1, y1), (x2, y2), (0, 255, 0), thickness)
    context = resize_max_side(context, MAX_CONTEXT_SIDE)

    # View 2: Adaptive Padded & Enhanced Crop
    pad_x = max(70, int(bw * 0.65))
    pad_y = max(70, int(bh * 0.65))
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    raw_crop = frame[cy1:cy2, cx1:cx2]

    blur_score = get_blur_score(raw_crop)
    enhanced = raw_crop.copy()

    # Upscale tiny crops, cap huge crops to protect 15 GB VRAM
    ch, cw = enhanced.shape[:2]
    if max(ch, cw) < MIN_CROP_SIDE:
        scale = MIN_CROP_SIDE / float(max(ch, cw))
        enhanced = cv2.resize(enhanced, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
    elif max(ch, cw) > MAX_CROP_SIDE:
        enhanced = resize_max_side(enhanced, MAX_CROP_SIDE)

    # Recover dark CCTV shadows via LAB-space CLAHE
    gray_mean = float(np.mean(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)))
    if gray_mean < 95.0:
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Gentle unsharp mask if motion-blurred
    if blur_score < BLUR_ENHANCE_THRESH:
        gaussian = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
        enhanced = cv2.addWeighted(enhanced, 1.45, gaussian, -0.45, 0)

    return context, raw_crop, enhanced, blur_score


def encode_jpg(img: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to encode image to JPEG.")
    return buf.tobytes()


def jpg_bytes_to_pil(jpg_bytes: bytes) -> Image.Image:
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def parse_teacher_json(raw_text: str) -> dict:
    # Strip <think>...</think> blocks if using a Thinking model variant
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    # Fallback heuristic if model ignored JSON formatting
    upper = cleaned.upper()
    if "WEAPON" in upper and "SAFE" not in upper:
        verdict = "WEAPON"
    elif "SAFE" in upper and "WEAPON" not in upper:
        verdict = "SAFE"
    else:
        verdict = "UNCERTAIN"
    return {
        "object_identified": "unparsed",
        "verdict": verdict,
        "confidence": 0.5,
        "reasoning": cleaned[:240],
    }


def save_training_sample(
    dataset_root: Path,
    split: str,
    sample_id: str,
    frame_bytes: bytes,
    crop_bytes: bytes,
    box: tuple,
    img_w: int,
    img_h: int,
    cls_id: int,
    write_box: bool,
):
    img_path = dataset_root / split / "images" / f"{sample_id}.jpg"
    crop_path = dataset_root / split / "crops" / f"{sample_id}_crop.jpg"
    lbl_path = dataset_root / split / "labels" / f"{sample_id}.txt"

    img_path.write_bytes(frame_bytes)
    crop_path.write_bytes(crop_bytes)

    if write_box:
        x1, y1, x2, y2 = box
        cx = ((x1 + x2) / 2.0) / img_w
        cy = ((y1 + y2) / 2.0) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
        bw, bh = min(max(bw, 0.0), 1.0), min(max(bh, 0.0), 1.0)
        lbl_path.write_text(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
    else:
        # Empty label file = verified hard-negative background for student retraining
        lbl_path.write_text("", encoding="utf-8")


def print_gpu_info():
    if not torch.cuda.is_available():
        print("[WARN] No CUDA GPU detected! Enable GPU T4 x2 in Kaggle Settings -> Accelerator.")
        return
    count = torch.cuda.device_count()
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"[GPU {i}] {props.name} | Total VRAM: {vram_gb:.2f} GB | bf16: {torch.cuda.is_bf16_supported()}")


# ==========================================
# STAGE 1: STUDENT DETECTION PASS (GPU)
# ==========================================
def run_student_stage(video_path: str, student_weights: str, conf_min: float, frame_stride: int):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(student_weights):
        raise FileNotFoundError(f"Student weights not found: {student_weights}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"\n[STAGE 1] Loading RT-DETR '{student_weights}' on {device} (imgsz={STUDENT_IMGSZ})...")
    model = RTDETR(student_weights)
    model.to(device)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    candidates = []
    recent_boxes = []
    frame_idx = 0
    total_raw_boxes = 0
    max_conf_seen = 0.0

    print(f"[STAGE 1] Scanning '{video_path}' ({total_frames} total frames, stride={frame_stride})...")
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % frame_stride != 0:
            continue

        h, w = frame.shape[:2]

        # Ultra-low internal floor (0.05) reveals if student model is failing silently
        results = model.predict(
            frame,
            imgsz=STUDENT_IMGSZ,
            conf=0.05,
            iou=0.45,
            device=device,
            verbose=False,
        )

        recent_boxes = [(f, b) for (f, b) in recent_boxes if frame_idx - f <= DEDUP_FRAME_WINDOW]

        for box_idx, box in enumerate(results[0].boxes):
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            max_conf_seen = max(max_conf_seen, conf)

            if conf < conf_min:
                continue

            total_raw_boxes += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 + 4 or y2 <= y1 + 4:
                continue

            coords = (x1, y1, x2, y2)

            if any(compute_iou(coords, prev_box) >= DEDUP_IOU_THRESH for _, prev_box in recent_boxes):
                continue

            recent_boxes.append((frame_idx, coords))
            context_img, raw_crop, enhanced_crop, blur_score = build_dual_views(frame, coords)

            candidates.append({
                "id": f"f{frame_idx:06d}_b{box_idx:02d}_c{int(conf * 100)}",
                "frame_idx": frame_idx,
                "box": coords,
                "img_w": w,
                "img_h": h,
                "cls_id": cls_id,
                "student_conf": conf,
                "blur_score": blur_score,
                "frame_bytes": encode_jpg(frame, 95),
                "raw_crop_bytes": encode_jpg(raw_crop, 95),
                "context_bytes": encode_jpg(context_img, 90),
                "enhanced_bytes": encode_jpg(enhanced_crop, 92),
            })

        if frame_idx % 300 == 0:
            pct = (100.0 * frame_idx / total_frames) if total_frames > 0 else 0.0
            print(f"  ... frame {frame_idx}/{total_frames} ({pct:.1f}%) | queued={len(candidates)} | max_conf={max_conf_seen:.3f}")

    cap.release()

    # Completely unload RT-DETR so 100% of Kaggle's 15 GB VRAM is free for the VLM
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"\n[STAGE 1 DONE] {time.time() - t_start:.1f}s | Frames: {frame_idx} | "
        f"Raw boxes >= {conf_min}: {total_raw_boxes} | Unique candidates: {len(candidates)} | "
        f"Max student conf seen: {max_conf_seen:.3f}"
    )

    if len(candidates) == 0:
        print(
            "\n[DIAGNOSTIC WARNING] Student model proposed 0 detections!\n"
            f"  - Highest raw confidence across the entire video was {max_conf_seen:.3f}.\n"
            "  - Your STUDENT weights (not the VLM) are failing to detect the object.\n"
            "  - Fix: Run 'modeltest-v2.py' (YOLO-World v2) first to mine labeled full-frame data and retrain."
        )

    return candidates


# ==========================================
# STAGE 2: TEACHER VLM VERIFICATION (4-BIT HF)
# ==========================================
def load_teacher_vlm(model_id: str, single_gpu_only: bool = True):
    """
    Load Qwen3-VL in 4-bit NF4 via BitsAndBytes.
    Uses float16 compute dtype on Kaggle T4 (Turing sm_75 does not natively support bf16 or FlashAttn2).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for 4-bit VLM inference. Enable GPU in Kaggle Settings.")

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    device_map = {"": 0} if single_gpu_only else "auto"

    print(
        f"\n[STAGE 2] Loading Teacher VLM '{model_id}' in 4-bit NF4 "
        f"(compute_dtype={compute_dtype}, device_map={device_map})..."
    )
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=VLM_MIN_PIXELS,
        max_pixels=VLM_MAX_PIXELS,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    model.eval()

    alloc_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    res_gb = torch.cuda.memory_reserved(0) / (1024 ** 3)
    print(f"[STAGE 2] Teacher loaded. GPU 0 allocated: {alloc_gb:.2f} GB | reserved: {res_gb:.2f} GB")
    return model, processor


def run_teacher_stage(
    candidates: list,
    teacher_model_id: str,
    dataset_root: Path,
    verify_all: bool = True,
    multi_gpu: bool = False,
):
    if not candidates:
        return

    for split in ["true_positives", "false_positives", "uncertain"]:
        (dataset_root / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_root / split / "labels").mkdir(parents=True, exist_ok=True)
        (dataset_root / split / "crops").mkdir(parents=True, exist_ok=True)

    log_file = dataset_root / "verification_log.jsonl"
    model, processor = load_teacher_vlm(teacher_model_id, single_gpu_only=not multi_gpu)
    input_device = next(model.parameters()).device

    is_thinking = "thinking" in teacher_model_id.lower()
    max_new_tokens = 512 if is_thinking else 160

    counts = {"WEAPON": 0, "SAFE": 0, "UNCERTAIN": 0, "ERROR": 0}
    print(f"[STAGE 2] Evaluating {len(candidates)} candidates...")

    with open(log_file, "a", encoding="utf-8") as log_fp:
        for idx, item in enumerate(candidates, start=1):
            sample_id = item["id"]

            if not verify_all and item["student_conf"] >= CONF_AUTO_ACCEPT:
                save_training_sample(
                    dataset_root, "true_positives", sample_id,
                    item["frame_bytes"], item["raw_crop_bytes"],
                    item["box"], item["img_w"], item["img_h"], item["cls_id"], write_box=True,
                )
                counts["WEAPON"] += 1
                print(f"[{idx}/{len(candidates)}] {sample_id} -> AUTO-ACCEPTED (s_conf={item['student_conf']:.2f})")
                continue

            blur_note = (
                "The zoomed crop is motion-blurred or low-resolution; rely heavily on Image 1 "
                "(hand posture, arm stance, and silhouette) together with Image 2."
                if item["blur_score"] < BLUR_ENHANCE_THRESH
                else "The zoomed crop is reasonably sharp; inspect exact geometry (barrel, slide, trigger guard, grip, or blade)."
            )

            prompt_text = (
                "You are a forensic CCTV security analyst verifying an object detector alert.\n"
                "You are given TWO images of the exact same detection:\n"
                "- Image 1: Full scene context with a GREEN bounding box marking the candidate object.\n"
                "- Image 2: Zoomed, contrast-enhanced close-up of that candidate object.\n\n"
                f"Image quality note: {blur_note}\n\n"
                "Decision Rules:\n"
                "1. verdict='WEAPON' if the object in the green box is a firearm (pistol, handgun, revolver, rifle, shotgun) "
                "or blade weapon (knife, machete) — including blurry/dark footage where shape + gripping/aiming posture indicate a weapon.\n"
                "2. verdict='SAFE' if it is clearly a harmless object (smartphone, wallet, remote, umbrella, flashlight, bottle, empty hand, bag, shadow, background clutter).\n"
                "3. verdict='UNCERTAIN' ONLY if completely obscured or indistinguishable even with full-body context.\n\n"
                "Reply ONLY with valid JSON (no markdown fences, no extra text):\n"
                '{"object_identified": "<short name>", "verdict": "WEAPON"|"SAFE"|"UNCERTAIN", "confidence": 0.0-1.0, "reasoning": "<1-2 sentences>"}'
            )

            t0 = time.time()
            try:
                context_pil = jpg_bytes_to_pil(item["context_bytes"])
                enhanced_pil = jpg_bytes_to_pil(item["enhanced_bytes"])

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "image"},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]

                chat_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = processor(
                    text=[chat_text],
                    images=[context_pil, enhanced_pil],
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {
                    k: v.to(input_device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }

                with torch.inference_mode():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=processor.tokenizer.eos_token_id,
                    )

                prompt_len = inputs["input_ids"].shape[1]
                trimmed_ids = generated_ids[:, prompt_len:]
                raw_output = processor.batch_decode(
                    trimmed_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()

                del inputs, generated_ids, trimmed_ids, context_pil, enhanced_pil
                if idx % 10 == 0:
                    torch.cuda.empty_cache()

                result = parse_teacher_json(raw_output)
                verdict = str(result.get("verdict", "UNCERTAIN")).upper().strip()
                t_conf = float(result.get("confidence", 0.0))
                obj_name = str(result.get("object_identified", "unknown"))
                reasoning = str(result.get("reasoning", ""))

                if verdict == "WEAPON":
                    save_training_sample(
                        dataset_root, "true_positives", sample_id,
                        item["frame_bytes"], item["raw_crop_bytes"],
                        item["box"], item["img_w"], item["img_h"], item["cls_id"], write_box=True,
                    )
                    tag = "WEAPON (TP)"
                elif verdict == "SAFE":
                    save_training_sample(
                        dataset_root, "false_positives", sample_id,
                        item["frame_bytes"], item["raw_crop_bytes"],
                        item["box"], item["img_w"], item["img_h"], item["cls_id"], write_box=False,
                    )
                    tag = "SAFE (FP)"
                else:
                    verdict = "UNCERTAIN"
                    save_training_sample(
                        dataset_root, "uncertain", sample_id,
                        item["frame_bytes"], item["raw_crop_bytes"],
                        item["box"], item["img_w"], item["img_h"], item["cls_id"], write_box=False,
                    )
                    tag = "UNCERTAIN"

                counts[verdict] += 1
                dt = time.time() - t0
                print(
                    f"[{idx}/{len(candidates)}] {sample_id} | {tag} | obj='{obj_name}' "
                    f"| s_conf={item['student_conf']:.2f} t_conf={t_conf:.2f} blur={item['blur_score']:.0f} ({dt:.1f}s)\n"
                    f"    -> {reasoning}"
                )

                log_fp.write(json.dumps({
                    "id": sample_id,
                    "frame_idx": item["frame_idx"],
                    "box": item["box"],
                    "student_conf": item["student_conf"],
                    "blur_score": round(item["blur_score"], 2),
                    "teacher_model": teacher_model_id,
                    "verdict": verdict,
                    "teacher_conf": t_conf,
                    "object_identified": obj_name,
                    "reasoning": reasoning,
                }) + "\n")
                log_fp.flush()

            except Exception as e:
                counts["ERROR"] += 1
                print(f"[{idx}/{len(candidates)}] {sample_id} | ERROR: {e}")
                torch.cuda.empty_cache()

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"\n[PIPELINE COMPLETE] Output: '{dataset_root}' | "
        f"WEAPON(TP): {counts['WEAPON']} | SAFE(FP): {counts['SAFE']} | "
        f"UNCERTAIN: {counts['UNCERTAIN']} | ERRORS: {counts['ERROR']}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Kaggle 15 GB VRAM Student-Teacher Verification Pipeline")
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO_PATH, help="Path to input video")
    parser.add_argument("--student", type=str, default=DEFAULT_STUDENT_MODEL, help="Path to RT-DETR .pt weights")
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER_MODEL, help="Hugging Face VLM model ID")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR, help="Output dataset directory")
    parser.add_argument("--conf-min", type=float, default=CONF_MIN, help="Minimum student confidence")
    parser.add_argument("--stride", type=int, default=FRAME_STRIDE, help="Process every Nth frame")
    parser.add_argument("--skip-high-conf", action="store_true", help="Auto-accept boxes >= 0.92 without VLM")
    parser.add_argument("--multi-gpu", action="store_true", help="Shard VLM across T4 x2 with device_map='auto'")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_gpu_info()
    queued = run_student_stage(
        video_path=args.video,
        student_weights=args.student,
        conf_min=args.conf_min,
        frame_stride=args.stride,
    )
    run_teacher_stage(
        candidates=queued,
        teacher_model_id=args.teacher,
        dataset_root=Path(args.output),
        verify_all=not args.skip_high_conf,
        multi_gpu=args.multi_gpu,
    )
