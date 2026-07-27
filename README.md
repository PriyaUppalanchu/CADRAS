# 🚗 CADRAS: Context-Aware Driver Risk Assessment System

> An AI-powered driver safety monitoring system that integrates Driver Behavior Recognition, Driver Drowsiness Detection, Road Scene Analysis, and Context Fusion to assess driving risk in real time.

---

## 📖 Overview

CADRAS (Context-Aware Driver Risk Assessment System) is a deep learning-based driver assistance system developed to improve road safety by analyzing multiple factors that influence driving performance. The system combines computer vision models with a context fusion engine to provide an overall risk assessment and intelligent safety alerts through an interactive Streamlit dashboard.

---

## ✨ Key Features

- 🚘 Driver Behavior Recognition using MobileNetV2
- 😴 Driver Drowsiness Detection using MobileNetV2
- 🛣️ Road Scene Analysis using YOLOv8
- 🧠 Context Fusion Engine for comprehensive risk estimation
- ⚠️ Dynamic Risk Assessment
- 📊 Interactive Streamlit Dashboard
- 🔍 Explainable AI-based safety alerts

---

## 🏗️ System Architecture

```text
                   Input Image / Video
                           │
                           ▼
                   Data Preprocessing
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
 Driver Behavior      Drowsiness       Road Analysis
   MobileNetV2        MobileNetV2          YOLOv8
        │                  │                  │
        └──────────────────┼──────────────────┘
                           ▼
                 Context Fusion Engine
                           │
                           ▼
              Dynamic Risk Assessment
                           │
                           ▼
              Intelligent Safety Alerts
                           │
                           ▼
                 Streamlit Dashboard
```

---

## 🤖 AI Models Used

| Module | Model |
|--------|-------|
| Driver Behavior Recognition | MobileNetV2 |
| Driver Drowsiness Detection | MobileNetV2 |
| Road Scene Analysis | YOLOv8 |
| Risk Assessment | Weighted Context Fusion |

---

## 📊 Model Performance

### Driver Behavior Recognition

| Model | Validation Accuracy |
|--------|--------------------:|
| MobileNetV2 | **85.65%** |
| EfficientNetB0 | 85.56% |
| ResNet50 | 78.34% |

**MobileNetV2** was selected because it provides high accuracy, low validation loss, and efficient real-time performance suitable for deployment.

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- NumPy
- Pandas
- Matplotlib

---

## 📂 Project Structure

```text
CADRAS/
│
├── assets/
├── models/
├── pages/
│   ├── Driver Activity
│   ├── Drowsiness Detection
│   ├── Road Analysis
│   └── Risk Assessment
│
├── utils/
├── app.py
├── requirements.txt
└── README.md
```

---

## 🔄 Workflow

1. Input image or video is processed.
2. Driver behavior is recognized using MobileNetV2.
3. Driver drowsiness is detected using MobileNetV2.
4. Road environment is analyzed using YOLOv8.
5. Predictions from all modules are combined through the Context Fusion Engine.
6. An overall driver risk score is calculated.
7. Intelligent safety alerts are generated.
8. Results are displayed on the Streamlit dashboard.

---

## 📸 Application Preview

> Add screenshots of your application here.

| Home | Driver Activity |
|------|-----------------|
| ![](assets/home.png) | ![](assets/driver_behavior.png) |

| Drowsiness | Road Analysis |
|------------|---------------|
| ![](assets/drowsiness.png) | ![](assets/road_analysis.png) |

| Risk Dashboard |
|----------------|
| ![](assets/risk_dashboard.png) |

---

## 🚀 Future Enhancements

- Multi-camera monitoring
- Voice-based driver alerts
- Weather-aware risk analysis
- GPS-based contextual information
- Edge deployment for embedded systems
- Cloud-based monitoring and analytics

---

## 👩‍💻 Author

**Priya Uppalanchu**

B.Tech – Artificial Intelligence & Data Science

---

⭐ *If you found this project interesting, consider giving it a star!*
