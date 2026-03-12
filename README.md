# MMP_Tracker — Multi-Camera Multiple People Tracker

A complete implementation of the **Global Graph-Based Multi-Camera People Tracking** pipeline from the ICCV 2021 Workshop methodology.

---

## Project Structure

```
MMP_Tracker/
├── main.py                     # Entry point — runs the full pipeline
├── requirements.txt            # Python dependencies
├── configs/
│   └── camera_params.yaml      # Camera paths, homography points, hyper-params
├── models/
│   ├── yolov8n.pt              # YOLOv8 weights (auto-downloaded if missing)
│   └── reid_osnet.pth          # OSNet Re-ID weights (download separately)
├── trackers/
│   ├── single_cam_track.py     # Phase 2: Kalman + Hungarian local tracking
│   └── multi_cam_assoc.py      # Phase 3: Cross-camera correlation clustering
├── utils/
│   ├── detector.py             # YOLOv8 wrapper
│   ├── extractor.py            # Re-ID embedding (OSNet / ResNet-50 fallback)
│   ├── homography.py           # Ground-plane projection math
│   └── visualizer.py           # OpenCV drawing & multi-window display
└── data/
    └── videos/                 # Put your .mp4 / .avi files here
```

---

## Pipeline Overview

| Phase | Module | What it does |
|-------|--------|-------------|
| **1 — Detection & Embedding** | `detector.py` + `extractor.py` | YOLOv8 finds people; OSNet extracts 512-d Re-ID fingerprints |
| **2 — Single-Camera Tracking** | `single_cam_track.py` | Kalman Filter prediction + Hungarian Algorithm assignment per camera |
| **3 — Cross-Camera Association** | `multi_cam_assoc.py` | Re-ID similarity + Spatio-Temporal constraints + Correlation Clustering → Global IDs |
| **4 — Visualisation** | `visualizer.py` | Annotated camera windows + top-down ground-plane map with trails |

---

## Installation

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Download model weights

**YOLOv8** is auto-downloaded by `ultralytics` on first run.

**OSNet Re-ID weights** (recommended: trained on Market-1501 + DukeMTMC):
```bash
# Option A — from torchreid model zoo
python -c "
import torchreid
torchreid.utils.load_pretrained_weights(
    torchreid.models.build_model('osnet_x1_0', num_classes=751),
    'models/reid_osnet.pth'
)"

# Option B — download manually from the torchreid GitHub releases page
# https://github.com/KaiyangZhou/deep-person-reid/releases
# Place the .pth file in models/reid_osnet.pth
```

> **Fallback:** If torchreid is not installed the code automatically uses a ResNet-50
> with ImageNet weights. Re-ID accuracy will be lower but the system will still run.

---

## Configuration

Edit `configs/camera_params.yaml` to point to your video files and set the homography calibration points.

### Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `detector_conf_threshold` | 0.45 | Min YOLO confidence to accept a detection |
| `reid_similarity_threshold` | 0.55 | Min cosine similarity for cross-camera match |
| `local_max_age` | 30 | Frames a local track survives without a detection |
| `local_min_hits` | 3 | Frames before a track is reported as confirmed |
| `ground_plane_max_dist_cm` | 150 | Max ground-plane distance for same-person hypothesis |

### Homography calibration

For each camera you need **4 point-pairs**:
- `src_points`: pixel coordinates of floor points in the camera image
- `dst_points`: the corresponding positions on a shared top-down grid (in cm)

Use a checkerboard, marked tape on the floor, or known room dimensions.

---

## Running

```bash
# Basic run (default config, CPU)
python main.py

# With GPU acceleration
python main.py --device cuda

# Custom config file
python main.py --config configs/my_scene.yaml

# Without the ground-plane window
python main.py --no-groundplane
```

Press **`q`** to quit.

---

## Core Algorithm Details

### Phase 2 — Kalman Filter + Hungarian Assignment

The cost matrix between existing tracks and new detections is:

```
cost(i, j) = iou_weight × (1 - IoU) + reid_weight × cosine_distance
```

If the Re-ID distance alone exceeds `reid_threshold` the assignment is gated (rejected regardless of IoU).

### Phase 3 — Spatio-Temporal Constraints

Before linking tracklet A (last seen in Cam 1 at time t₁) to tracklet B (first seen in Cam 2 at time t₂), the system checks:

```
min_travel_time ≤ (t₂ − t₁) ≤ max_travel_time
```

This prevents physically impossible identity matches (e.g. person teleporting between cameras).

### Phase 3 — Correlation Clustering

After building a pairwise Re-ID similarity matrix for all unresolved tracklets, a greedy pivot algorithm partitions them into clusters.  Each cluster is assigned a single monotonically increasing **Global ID**.

---

## Extending the Project

- **Add more cameras**: append entries to `cameras:` in `camera_params.yaml` and add the corresponding transition constraint.
- **Swap the detector**: replace `PersonDetector` with any model that returns `[x1, y1, x2, y2]` bounding boxes.
- **Improve Re-ID**: drop in any model that produces an L2-normalised embedding vector.
- **Offline batch mode**: collect all tracklets from a full video and run `MultiCameraAssociator` once at the end for higher accuracy.

---

## License

MIT
