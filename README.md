# 🏀 Basketball Analysis System

An AI-powered basketball video analysis system that tracks players and ball, detects passes and interceptions, assigns teams, and displays a tactical view — all in real time on video output.

---

## 📽️ Demo

> Input: Raw basketball game footage  
> Output: Annotated video with player tracking, team assignment, tactical view, speed & distance

---

## 🚀 Features

- 🎯 **Player & Ball Tracking** — Detects and tracks all players and the ball across video frames using a custom YOLO model
- 🏃 **Team Assignment** — Automatically assigns each player to their team using jersey color clustering
- 🏀 **Ball Acquisition** — Determines which player has possession of the ball at each frame
- 📊 **Pass & Interception Detection** — Identifies passes between teammates and interceptions by opponents
- 🗺️ **Court Keypoint Detection** — Detects key court landmarks for spatial reference
- 📐 **Tactical View** — Projects player positions onto a 2D top-down court map in real time
- ⚡ **Speed & Distance Calculator** — Calculates each player's speed and total distance covered
- 🎨 **Full Annotation Pipeline** — Draws all analysis results directly onto the output video

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Object Detection | YOLOv8 (Ultralytics) |
| Tracking & Supervision | Supervision |
| Computer Vision | OpenCV |
| Deep Learning | PyTorch, Torchvision |
| Data Processing | NumPy, Pandas, SciPy |
| Transformers | HuggingFace Transformers |

---

## 📁 Project Structure

```
basketball-analysis/
│
├── main.py                          # Main pipeline entry point
│
├── tracks/                          # Tracking modules
│   ├── player_tracker.py
│   └── ball_tracker.py
│
├── draws/                           # Drawing/annotation modules
│   ├── player_tracks_draw.py
│   ├── draw_ball.py
│   ├── team_ball_drawer.py
│   ├── passes_interception_draw.py
│   ├── keypoints_drawer.py
│   ├── tactical_view_drawer.py
│   └── speed_distance_drawer.py
│
├── team_assigner/                   # Team color clustering
├── ball_acquisition/                # Ball possession detection
├── pass_and_interception_detector/  # Pass & interception logic
├── court_keypoints_detector/        # Court landmark detection
├── tactical_view_converter/         # 2D court projection
├── speed_and_distance_calculator/   # Player speed & distance
├── utils/                           # Video I/O utilities
│
├── models/                          # YOLO model weights (not tracked)
│   ├── detector_model_1.pt
│   └── model_keypoints.pt
│
├── stubs/                           # Cached detection results (not tracked)
├── input_videos/                    # Input video files (not tracked)
├── output_videos/                   # Output video files (not tracked)
├── images/
│   └── basketball_court.png         # Court template for tactical view
│
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/basketball-analysis.git
cd basketball-analysis
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Models

Download the required model weights and place them in the `models/` directory:

| Model | Purpose | File |
|---|---|---|
| Player & Ball Detector | Detects players and ball | `detector_model_1.pt` |
| Court Keypoint Detector | Detects court landmarks | `model_keypoints.pt` |

> ⚠️ Model files are not included in the repository due to size. Contact the author or train your own using YOLOv8.

---

## ▶️ Usage

1. Place your input video in the `input_videos/` folder and rename it to `video_1.mp4` (or update the path in `main.py`)

2. Run the pipeline:

```bash
python main.py
```

3. The output annotated video will be saved to:

```
output_videos/output_video.avi
```

---

## 📦 Requirements

See [`requirements.txt`](requirements.txt) for full list. Key dependencies:

```
opencv-python==4.10.0.84
torch==2.1.2
ultralytics==8.4.21
supervision==0.27.0.post1
numpy==1.26.4
```

---

## 🔧 Configuration

You can toggle stub caching (to avoid re-running heavy inference) in `main.py`:

```python
read_from_stub=True   # Load from cache
read_from_stub=False  # Re-run inference
```

---

## 📌 Notes

- Stubs are cached detection results stored in `stubs/` to speed up development
- The `images/basketball_court.png` is used as the base for the tactical view overlay
- GPU is recommended for real-time or faster inference

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the MIT License.
