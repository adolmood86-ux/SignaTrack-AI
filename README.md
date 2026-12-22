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
- **Persistence:** All weights, checkpoints, scalers, and outputs saved on Google Drive for resumability after Colab disconnects.

---

## 🧠 Pipeline Architecture
```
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
```
🎬 Demo Videos
Video	Description	Link
Raw Input	الفيديو الخام قبل المعالجة	📥 Watch / Download demo_input.mp4
Annotated Output	الناتج بعد YOLOv8 + ByteTrack + LSTM	📥 Watch / Download demo_output.mp4
💡 اضغط على أي فيديو لفتحه أو تحميله مباشرة من الريبو. النسخ الكاملة عالية الدقة والأوزان محفوظة على Google Drive كما هو موضح بالأسفل.

📊 Results Summary (Actual Experimental Outputs)
Component	Metric / Evidence	Value
Detection & Tracking Demo	Processing speed (300 frames, GPU)	~34.4 FPS
Tracking Persistence	Unique Track IDs	87 IDs
Tracks lasting > 30 frames	38 tracks
Median track lifespan	24 frames
Congestion Classification (RF)	Holdout Accuracy / Macro F1 (Stratified 80/20)	1.00 / 1.00*
Density Forecasting (LSTM)	MAE (Occupancy Ratio)	0.00892
RMSE (Occupancy Ratio)	0.01214
Generalization Test (Unseen 4K)	Video processed	538 frames @ 25 FPS (3840×2160)
Output saved	720p annotated masterpiece video
* Note: 100% RF accuracy reflects consistency with heuristic occupancy labels, not human ground-truth annotation.

📁 Dataset & Splits
Purpose	Source	Details
Training / Demo Video	UA-DETRAC Sample (ua_detrac_sample.mp4)	252 frames, ~30 FPS, dense intersection
Unseen Test Video	Supervision Assets (vehicles.mp4)	538 frames, 25 FPS, 4K road scene
LSTM Split	Chronological (no shuffle)	80% Train / 20% Test (193 / 49 sequences)
RF Split	Stratified Random	80% Train / 20% Test (201 / 51 samples)
⚙️ Models & Engineering Choices
Task	Model / Method	Why chosen
Detection	YOLOv8s	Fast on Colab GPU, strong COCO pretrained baseline, no fine-tuning required
Tracking	ByteTrack	Lightweight, no Re-ID network needed, strong in occlusions
Classification	Random Forest	Fast, interpretable, robust on small tabular feature sets
Forecasting	LSTM (PyTorch)	Captures temporal dependencies in occupancy time-series
Accident Detection	Rule-Based	Avoids heavy DL training; interpretable sudden-stop logic
🚀 How to Run (Google Colab)
Open the notebook: notebooks/SignaTrack_AI.ipynb in Google Colab.

Mount Google Drive (SignaTrackAI/ folders are created automatically).

Run cells sequentially:

Environment & persistent model caching (yolov8s.pt, scaler, RF, LSTM).

Tracking feature extraction on demo video.

RF training & evaluation.

LSTM chronological training & MAE/RMSE evaluation.

Final annotated video / dashboard rendering.

Optional: run the Streamlit interface cell for interactive video upload.

(Large weights/videos are excluded via .gitignore and stored on Google Drive during execution.)

📁 Full Artifacts on Google Drive
Item	Path
YOLOv8s weights	SignaTrackAI/models/yolov8s.pt
Random Forest model	SignaTrackAI/models/rf_congestion.pkl
LSTM checkpoint	SignaTrackAI/models/lstm_model.pth
LSTM scaler	SignaTrackAI/models/lstm_scaler.pkl
Full processed outputs	SignaTrackAI/outputs/
Tracking CSV	SignaTrackAI/outputs/tracking_records_demo.csv
🧪 Honest Limitations & Audit Findings
Heuristic congestion labels: RF labels were generated from rolling occupancy thresholds, so RF 100% accuracy shows rule consistency rather than true human-labeled traffic state.

Domain shift: Models trained on a 540p top-down intersection were tested on a 4K highway clip; detection/tracking generalized, but statistical calibration may shift.

No formal mAP/MOTA/IDF1: Ground-truth tracking annotations were not integrated; evaluation relies on visual inspection, track persistence metrics, and ML metrics.

Accident detection untested on true crashes: Rule fired 0 candidates on the demo (no real accident in footage), so True Positive rate remains unverified.

YOLOv8s occasional misclassification: Dense/occluded large vehicles can occasionally be confused (e.g., bus vs. car).

🔮 Future Work
Integrate full UA-DETRAC annotations for formal mAP50 / mAP50-95 / MOTA / IDF1.

Fine-tune YOLOv8s on traffic-specific classes and hard negatives.

Replace heuristic labels with human-annotated congestion levels.

Validate accident detection on real incident datasets (e.g., AI City Challenge / CADP).

Export models to ONNX/TensorRT for faster deployment.

Deploy Streamlit app on Hugging Face Spaces for 24/7 demo access.

📝 ملخص بالعربية
SignaTrack AI هو نظام متكامل لتحليل حركة المرور من الفيديوهات، يعتمد على YOLOv8s لكشف المركبات، وByteTrack لتتبعها بهويات ثابتة، ثم يستخرج مؤشرات الكثافة المكانية (Spatial Occupancy)، ويستخدم Random Forest لتصنيف حالة الطريق (منخفض/متوسط/مزدحم) وLSTM للتنبؤ بالكثافة في الإطار القادم، مع نظام قواعدي بسيط لرصد التوقف المفاجئ. النظام يُنتج فيديو نهائياً عليه لوحة بيانات لحظية، ويحفظ كل الأوزان والمخرجات على Google Drive لضمان استمرارية العمل على Colab. النتائج الحالية واعدة بحثياً، مع توضيح صريح للقيود (Labels استرشادية، وعدم وجود Ground Truth كامل للتتبع أو الحوادث).
