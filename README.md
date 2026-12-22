# 🚦 SignaTrack AI – Intelligent Traffic Analysis System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-00BFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab)
![License](https://img.shields.io/badge/License-MIT-yellow)

> **Academic / Portfolio Computer Vision & ML Project**
> End-to-End pipeline for vehicle detection, multi-object tracking, traffic density estimation, congestion classification, and short-term density forecasting using real traffic videos on Google Colab.

---

## ⚠️ Disclaimer
This project is an **academic/research prototype** developed for educational and portfolio purposes. It is **not intended for safety-critical, law-enforcement, or production deployment** without external validation, calibration, and human-annotated ground truth. Congestion labels in this prototype are derived from heuristic spatial occupancy thresholds and do not replace official traffic surveys.

---

## 🎯 Key Features
- **Vehicle Detection:** YOLOv8s pretrained on COCO (`car, motorcycle, bus, truck`).
- **Multi-Object Tracking:** ByteTrack integrated via Ultralytics with persistent track IDs.
- **Traffic Density Estimation:** Instantaneous vehicle count + Spatial Occupancy Ratio.
- **Congestion Classification:** Random Forest classifier (`LOW / MEDIUM / HIGH`).
- **Density Prediction:** PyTorch LSTM forecasting next-frame occupancy from the last 10 frames.
- **Basic Accident Detection (Optional):** Rule-based sudden-stop detector.
- **Annotated Output & Dashboard:** OpenCV overlay with counts, occupancy, status, prediction, sparkline, heatmap, and trajectories.
- **Persistence:** All weights, checkpoints, scalers, and outputs saved on Google Drive for resumability after Colab disconnects.

---

## 🧠 Pipeline Architecture
```text
Video Input
   │
   ▼
YOLOv8s Detection (COCO vehicle classes: 2,3,5,7)
   │
   ▼
ByteTrack Multi-Object Tracking (Persistent IDs)
   │
   ▼
CV Feature Extraction (Count, BBox Area, Spatial Occupancy)
   │
   ├──► Random Forest → Congestion State (LOW / MEDIUM / HIGH)
   ├──► LSTM (lookback=10) → Next-Frame Occupancy Forecast
   └──► Rule-Based → Potential Sudden-Stop / Accident Candidate
   │
   ▼
OpenCV Visualization + Dashboard + Annotated Video Output
