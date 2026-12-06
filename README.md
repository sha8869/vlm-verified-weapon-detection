# Student–Teacher Weapon Detection Pipeline (Kaggle 15 GB VRAM)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012-EE4C2C?logo=pytorch&logoColor=white)
![Student](https://img.shields.io/badge/Student-RT--DETR%20%2F%20YOLO--World%20v2-6941EE)
![Teacher](https://img.shields.io/badge/Teacher-Qwen3--VL--8B%204--bit-2828FF)
![Runtime](https://img.shields.io/badge/Runtime-Kaggle%20T4%2015GB-20BEFF?logo=kaggle&logoColor=white)

A closed-loop **Student–Teacher Computer Vision & Vision-Language Model (VLM)** verification architecture engineered to run cleanly inside **Kaggle's 15 GB T4 VRAM budget**.

The pipeline pairs a high-resolution object detector (**RT-DETR** student) with a 4-bit quantized multimodal verifier (**Qwen3-VL-8B-Instruct** teacher) and an open-vocabulary seed miner (**YOLO-World v2 XL**) to automatically filter false positives, capture blurred or dark CCTV weapons, and export clean full-frame YOLO datasets for iterative retraining.

---

## System Architecture

![Closed-Loop Student-Teacher Weapon Detection Architecture](diagrams/system_architecture.png)

### Key Design Upgrades
* **No High-Confidence Blind Spot:** Verifies *all* detections above `CONF_MIN` (0.15) by default so crisp detections (`>= 0.85`) are logged and exported instead of silently dropped.
* **1280px High-Resolution Inference:** Prevents small handheld weapons in 1080p/4K CCTV footage from collapsing to ~12 pixels at 640px.
* **Dual-View Visual Prompting:** Sends two synchronized views to the VLM—a **960px full-scene context frame** with a green bounding box (for arm/hand posture) and a **512px adaptive crop** enhanced with LAB-space CLAHE and unsharp masking (for low-light and motion-blurred objects).
* **Hard-Negative Feedback Loop:** Teacher-rejected detections (`SAFE`) are exported as full frames with **empty `.txt` label files**, directly teaching the student detector to ignore phones, wallets, and shadows during retraining.

---

## Kaggle 15 GB T4 VRAM Handoff

![Kaggle 15 GB T4 VRAM Handoff and Dual-View Pipeline](diagrams/vram_pipeline_flow.png)

Running RT-DETR and a VLM concurrently causes VRAM thrashing and CUDA OOM on 15 GB cards. `teach-v2.py` executes in two strict sequential stages:

| Phase | Active Model | Resolution / Precision | Peak VRAM | Action |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | RT-DETR (`test.pt`) | `imgsz=1280` (FP32/FP16) | ~2.5 GB | Scans video, deduplicates via IoU, caches JPEG views in RAM |
| **Handoff** | *None* | `del model` + `torch.cuda.empty_cache()` | ~0.3 GB | Releases 100% of GPU memory |
| **Stage 2** | `Qwen/Qwen3-VL-8B-Instruct` | 4-bit NF4 + FP16 compute + SDPA | ~9.5–11.0 GB | Verifies every candidate, writes YOLO dataset + JSONL audit log |

---

## Pretrained Weights vs. Base Models — Which Do You Need?

| Component | File / Model ID | Type Needed | Auto-Downloaded? | Why |
| :--- | :--- | :--- | :--- | :--- |
| **Student (`teach-v2.py`)** | `test.pt` *(fine-tuned from `rtdetr-l.pt`)* | **Fine-tuned custom weights** | No (train from `rtdetr-l.pt`) | Stock COCO `rtdetr-l.pt` has **no firearm/gun class** (only `knife`). Start from pretrained `rtdetr-l.pt` and fine-tune on weapon labels—never train from scratch (`rtdetr-l.yaml`). |
| **Teacher (`teach-v2.py`)** | `Qwen/Qwen3-VL-8B-Instruct` *(or `Thinking`)* | **Pretrained Instruct / Post-Trained VLM** | Yes (Hugging Face) | Do **not** use a raw Base checkpoint. Instruct/Thinking weights follow forensic rules and output structured JSON reliably. |
| **Zero-Shot Miner (`modeltest-v2.py`)** | `yolov8x-worldv2.pt` | **Pretrained open-vocabulary weights** | Yes (Ultralytics) | Detects custom text prompts (`handgun`, `pistol`, `rifle`, `knife`) vs. distractors (`smartphone`, `wallet`) with zero prior training. |

---

## Repository Structure

```text
student-teacher-weapon-detection/
├── diagrams/
│   ├── system_architecture.png      # End-to-end closed-loop architecture diagram
│   └── vram_pipeline_flow.png       # Kaggle 15 GB T4 VRAM handoff & dual-view diagram
├── dataset/
│   ├── true_positives/              # Verified WEAPON frames + YOLO box labels + crops
│   ├── false_positives/             # Verified SAFE frames + empty .txt (hard negatives)
│   ├── uncertain/                   # Ambiguous samples queued for human review
│   └── yolo_world_mined/            # Cold-start labeled frames from modeltest-v2.py
├── teach-v2.py                      # Two-stage RT-DETR + Qwen3-VL-8B verifier (Kaggle)
├── modeltest-v2.py                  # Headless YOLO-World v2 XL hard-sample miner
├── data.yaml                        # Ultralytics RT-DETR retraining config template
├── requirements.txt                 # Python dependencies
├── .gitignore
└── README.md
```

---

## Quickstart on Kaggle

1. Create a Kaggle Notebook and enable **Settings → Accelerator → GPU T4 x2** and **Internet → ON**.
2. Upload your videos (and `test.pt`, if already fine-tuned) as a Kaggle Dataset.
3. Upload or clone this repository into `/kaggle/working/student-teacher-weapon-detection`.

### Cell 1 — Install Dependencies
```bash
!pip -q install -r /kaggle/working/student-teacher-weapon-detection/requirements.txt
```

### Cell 2A — Run Student–Teacher Verification (`teach-v2.py`)
```bash
!python /kaggle/working/student-teacher-weapon-detection/teach-v2.py \
    --video /kaggle/input/YOUR-DATASET/input5.mp4 \
    --student /kaggle/input/YOUR-DATASET/test.pt \
    --teacher Qwen/Qwen3-VL-8B-Instruct \
    --output /kaggle/working/dataset
```

> **Tip for heavily blurred CCTV footage:** Swap the teacher to `--teacher Qwen/Qwen3-VL-8B-Thinking` for chain-of-thought visual reasoning inside the same 15 GB VRAM budget. `teach-v2.py` automatically strips `<think>` blocks before parsing JSON.

### Cell 2B — Cold-Start Mining (`modeltest-v2.py`)
If `teach-v2.py` prints `Max student conf seen: 0.0xx` (meaning `test.pt` is missing weapons), run `modeltest-v2.py` first to mine labeled full-frame seed data:

```bash
!python /kaggle/working/student-teacher-weapon-detection/modeltest-v2.py \
    --video /kaggle/input/YOUR-DATASET/input12.mp4 \
    --output /kaggle/working/dataset/yolo_world_mined \
    --save-preview
```

### Cell 3 — Package Results for Download
```bash
!zip -rq /kaggle/working/verified_dataset.zip /kaggle/working/dataset
```

---

## CLI Reference

### `teach-v2.py`
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--video` | `input5.mp4` | Path to input video file |
| `--student` | `test.pt` | Path to fine-tuned RT-DETR weights |
| `--teacher` | `Qwen/Qwen3-VL-8B-Instruct` | Hugging Face VLM repo ID |
| `--output` | `dataset` | Root directory for verified splits and audit log |
| `--conf-min` | `0.15` | Minimum RT-DETR confidence queued for Teacher |
| `--stride` | `3` | Process every Nth video frame |
| `--skip-high-conf` | `False` | Auto-accept detections `>= 0.92` without calling VLM |
| `--multi-gpu` | `False` | Shard VLM across Kaggle T4 x2 via `device_map="auto"` |

### `modeltest-v2.py`
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--video` | `input12.mp4` | Path to input video file |
| `--weights` | `yolov8x-worldv2.pt` | Pretrained YOLO-World v2 weights |
| `--output` | `dataset/yolo_world_mined` | Output directory |
| `--conf` | `0.12` | Open-vocabulary detection confidence threshold |
| `--stride` | `4` | Process every Nth video frame |
| `--multi-class` | `False` | Export per-prompt class IDs instead of unified class `0` |
| `--save-preview` | `False` | Save annotated visual inspection frames to `previews/` |

---

## Retraining the Student Model (`test.pt`)

Once you have mined seed frames (`modeltest-v2.py`) and verified TP/FP samples (`teach-v2.py`), merge your `images/` and `labels/` into a `train/` and `val/` split, update `data.yaml`, and fine-tune from Ultralytics' pretrained COCO checkpoint (`rtdetr-l.pt`):

```python
from ultralytics import RTDETR

# Start from pretrained COCO weights (first round) or your previous test.pt (next rounds)
model = RTDETR("rtdetr-l.pt")
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=1280,
    batch=4,        # Safe for 15 GB T4 at 1280px
    device=0,
    project="/kaggle/working/runs",
    name="rtdetr_weapon_v2",
)
```

---

## Output Audit Log Schema (`verification_log.jsonl`)

Every VLM decision is appended as a JSON line for transparent error analysis:

```json
{
  "id": "f000420_b00_c61",
  "frame_idx": 420,
  "box": [512, 284, 598, 341],
  "student_conf": 0.61,
  "blur_score": 84.35,
  "teacher_model": "Qwen/Qwen3-VL-8B-Instruct",
  "verdict": "WEAPON",
  "teacher_conf": 0.91,
  "object_identified": "handgun",
  "reasoning": "The person is holding a dark L-shaped metallic object with a two-handed extended aiming stance consistent with a pistol."
}
```
