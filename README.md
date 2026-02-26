# Kalmar Perception Mini

A near real-time computer vision prototype simulating perception logic for industrial horizontal transportation and automation systems.

This project demonstrates object detection, multi-object tracking, velocity estimation, and simple collision-risk reasoning using a modular perception pipeline.

---

## 🎯 Objective

To design and benchmark a lightweight perception system capable of:

- Detecting objects in real time  
- Tracking objects across frames  
- Estimating object velocity (px/sec)  
- Flagging potential collision risks  
- Evaluating performance trade-offs across configurations  

The system simulates core perception challenges in automation and material handling environments.

---

## 🧠 System Architecture

**Pipeline:**

Frame → YOLOv8 Detector → IoU Tracker → Velocity Estimation → Risk Heuristic → Visualization + Metrics

### Components

- **Detection:** YOLOv8 (Ultralytics)
- **Tracking:** IoU-based multi-object tracker
- **Motion Estimation:** Center displacement per frame (px/sec)
- **Risk Heuristic:**
  - Object in central 50% width
  - Object in bottom 40% height
  - Downward velocity threshold exceeded
- **Evaluation Framework:** Multi-configuration benchmarking

---

## ⚙️ Project Structure

kalmar-perception-mini/
│
├── data/                  # Input videos  
├── reports/  
│   ├── videos/            # Saved annotated runs  
│   └── summaries/         # Performance summaries  
├── src/  
│   ├── vision/  
│   ├── io/  
│   └── utils/  
├── demo.py  
├── evaluate.py  
└── requirements.txt  

---

## 🚀 How To Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Demo (Webcam)

```bash
python demo.py --source 0 --save --imgsz 480 --conf 0.35 --max-frames 300
```

Outputs:
- Annotated video → `reports/videos/`
- Summary file → `reports/summaries/`

---

## 📊 Example Performance (CPU)

Sample benchmark (webcam, 480 resolution):

- Frames processed: 299  
- Average FPS: 12.95  
- Total detections: 302  
- Average detections per frame: 1.01  

Performance varies depending on image size, confidence threshold, and hardware.

---

## 🔬 Experimental Insights

- Lower image size improves FPS but may reduce detection stability.
- Higher confidence threshold reduces false positives but may reduce track continuity.
- Velocity-based heuristics provide lightweight motion reasoning without heavy models.
- Structured benchmarking enables reproducible performance comparisons.

---

## 🛠 Future Improvements

- Replace IoU tracker with SORT or ByteTrack
- Integrate Kalman filter for motion smoothing
- Convert pixel velocity to metric units via camera calibration
- Integrate depth estimation for improved risk modeling
- Add GPU benchmarking comparison
- Deploy as a real-time edge service

---

## 🧩 Technologies Used

- Python  
- OpenCV  
- Ultralytics YOLOv8  
- NumPy  
- Object-Oriented Modular Design  

---

## 📌 Why This Project

This prototype demonstrates:

- Modular perception pipeline design  
- Real-time performance considerations  
- Experiment reproducibility  
- Trade-off analysis between speed and detection stability  
- Practical motion reasoning  

It simulates perception principles relevant to industrial automation and autonomous material handling systems.

---

## 👤 Author

Muhammad Awais Baddar  
Software Engineering / Perception Systems Enthusiast