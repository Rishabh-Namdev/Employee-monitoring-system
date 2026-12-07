# 🏭 AI-Powered Employee Monitoring System

Computer-vision analytics for industrial workspaces. From a camera feed or recorded video, the system **detects people**, **estimates their pose**, classifies each person as **Working / Idle / Sitting**, tracks when they enter and leave **machine zones**, and computes **machine utilization**. Everything is logged to CSV/JSON and explored in an interactive **Streamlit dashboard**.

---

## ✨ Features

- **Person detection:** YOLOv8 (any variant, from `n` to `x`)
- **Pose estimation:** YOLOv8-Pose, 17 COCO keypoints per person
- **Activity classification:** rule-based Working / Idle / Sitting from body posture and arm/body movement over the last N frames
- **Machine zones:** polygon zones drawn with an interactive mapper, with entry/exit events per person
- **Machine utilization:** usage time vs. idle time and utilization % per machine
- **Logging:** per-session activity logs, utilization reports and raw detections (CSV + JSON)
- **Annotated video:** bounding boxes, skeletons, activity labels and zone overlays
- **Dashboard (Streamlit + Plotly):** overview KPIs, detailed analysis, data explorer with CSV export, zone heatmaps, and video analysis
- **Configurable:** a single `config/config.py` controls the video source (file, webcam, RTSP), models, thresholds and features

## 🧠 How it works

```mermaid
flowchart LR
    V[Video / webcam / RTSP] --> D[YOLOv8<br/>person detection]
    V --> P[YOLOv8-Pose<br/>17 keypoints]
    P --> A[Activity classifier<br/>Working · Idle · Sitting]
    D --> Z[Zone manager<br/>machine polygons]
    A --> L[Activity logger<br/>zone sessions + utilization]
    Z --> L
    L --> F[(CSV / JSON logs)]
    D --> O[Annotated video]
    F --> S[Streamlit dashboard]
```

1. **Detect:** every frame goes through YOLOv8 (persons only) and YOLOv8-Pose.
2. **Classify:** each person keeps a short history of keypoint positions.
   - *Sitting* is decided from torso lean and knee bend.
   - *Working* is decided from arm and body movement above configurable pixel thresholds.
   - Anything else is *Idle*.
3. **Zones:** a person is "in" a machine zone when their box centre (or a corner, or an overlap, depending on config) falls inside the zone polygon. Entries and exits open and close sessions.
4. **Utilization:** for each machine, the time it is occupied is divided by the total monitored time.

## 🛠 Tech stack

Python · Ultralytics YOLOv8 / YOLOv8-Pose · OpenCV · NumPy · Pandas · Streamlit · Plotly

---

## 🚀 Quick start

```bash
git clone https://github.com/Rishabh-Namdev/Employee-monitoring-system.git
cd Employee-monitoring-system
```

**Add a video.** The sample video isn't stored in the repo because of its size. Put any video of people at work at `data/sample.mp4`, or point the system at another file, a webcam or an RTSP stream (see below).

### Option A: one-command launcher

On first run it creates a virtual environment, installs the requirements and downloads the YOLO models.

| | macOS / Linux | Windows |
|---|---|---|
| Analysis + dashboard | `bash run.sh` | `run.bat` |
| …on a specific video | `bash run.sh data/my_video.mp4` | `run.bat data\my_video.mp4` |
| Analysis only | `bash run.sh analyze` | `run.bat analyze` |
| Dashboard only | `bash run.sh dashboard` | `run.bat dashboard` |
| Draw machine zones | `bash run.sh zones data/sample.mp4` | `run.bat zones data\sample.mp4` |

### Option B: manual

```bash
pip install -r requirements.txt
python setup.py                                   # creates folders, downloads yolov8n + yolov8n-pose

python scripts/run_complete_system.py             # analysis, then dashboard at http://localhost:8501
python scripts/run_complete_system.py --video 0   # webcam
python scripts/run_activity_monitoring.py --video data/my_video.mp4   # analysis only
streamlit run src/ui/dashboard.py                 # dashboard only
```

Press **q** in the video window to stop the analysis early.

---

## 🗺️ Setting up machine zones

Zones are pixel polygons, so they must match **your** camera view and resolution. The zones in `config/machine_zones.json` were drawn for the original footage.

```bash
python src/utils/zone_mapper.py data/sample.mp4 config/machine_zones.json
```

Click to place polygon points around each machine, name the zone, and save. The analysis loads zones from `ZONES_FILE` in `config/config.py`.

## ⚙️ Configuration (`config/config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `VIDEO_SOURCE` | `"data/sample.mp4"` | file path, camera index (`0`) or `"rtsp://..."` (overridden by `--video`) |
| `MODEL_NAME` / `POSE_MODEL_NAME` | `models/yolov8n.pt` / `models/yolov8n-pose.pt` | larger models are more accurate but slower |
| `CONFIDENCE_THRESHOLD` | `0.5` | minimum person-detection confidence |
| `MOVEMENT_THRESHOLD_WORKING` / `_BODY` | `50` / `15` px | movement needed to count as *Working* |
| `ZONE_DETECTION_METHOD` | `"center"` | `center`, `any_corner` or `overlap` |
| `ENABLE_POSE_ESTIMATION`, `ENABLE_ZONE_DETECTION`, `SAVE_OUTPUT_VIDEO`, … | `True` | feature toggles |
| `FRAME_SKIP`, `MAX_FPS` | `0`, `None` | speed up processing on slower machines |

## 📊 Output files

| Location | Contents |
|---|---|
| `activity_logs/activity_logs_<time>.csv/.json` | one row per person × machine session: entry/exit time, duration, dominant activity and activity breakdown |
| `activity_logs/machine_utilization_<time>.csv` | per machine: monitored time, usage time, idle time, utilization %, number of sessions |
| `output/detection_logs/detections_<time>.csv/.json` | raw per-frame detections (box, confidence) |
| `output_detection_<time>.mp4` | annotated video |

All of these are git-ignored.

---

## 📁 Project structure

```
├── config/
│   ├── config.py                 # all settings
│   └── machine_zones.json        # machine zone polygons
├── src/
│   ├── core/
│   │   ├── person_detector.py    # main pipeline: detection, logging, video I/O
│   │   └── pose_estimator.py     # YOLOv8-Pose wrapper + skeleton drawing
│   ├── monitoring/
│   │   ├── activity_classifier.py# Working / Idle / Sitting per tracked person
│   │   └── activity_logger.py    # zone sessions + machine utilization
│   ├── ui/
│   │   ├── dashboard.py          # Streamlit dashboard
│   │   └── dashboard_heatmaps.py # zone heatmaps
│   └── utils/
│       ├── zone_manager.py       # point-in-polygon zone logic
│       └── zone_mapper.py        # interactive zone drawing tool
├── scripts/
│   ├── run_complete_system.py    # analysis + dashboard
│   └── run_activity_monitoring.py# analysis only
├── data/                         # put input videos here (git-ignored)
├── models/                       # YOLO weights, downloaded by setup.py (git-ignored)
├── setup.py                      # creates folders + downloads models
├── run.sh / run.bat              # one-command launchers
└── requirements.txt
```

## ⚠️ Limitations

- Activity classification is **heuristic** (keypoint geometry + movement thresholds), not a trained action-recognition model. Thresholds may need tuning for each camera.
- Person IDs are assigned by **detection order** within each frame (there is no re-identification or multi-object tracker yet). With several people in view, IDs can swap between frames. Adding a tracker such as ByteTrack is a natural next step.
- Session times and durations use the **processing clock**. When a recorded video is processed faster or slower than real time, durations scale with processing speed. Utilization percentages are unaffected.

## 🔐 Privacy & ethics

All processing runs locally and nothing is sent to external services. The logs store positions, activity labels and anonymous track IDs, not identities. Systems like this should only be deployed **transparently, with the knowledge and consent of the people being monitored**, and in line with local privacy and labour laws. The goal is to understand machine and workspace utilization, not to surveil individuals.

## 📄 License

[MIT](LICENSE)
