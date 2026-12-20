# 📊 Agri Nexa AI — Presentation (PPT) Slide Content & Chart Guide

All numbers, charts, and claims in this guide are **100% verified** from actual model training and automated evaluation in `Agri-Nexa-AI`. High-resolution (300 DPI) images ready to drag directly into your PowerPoint are located in `reports/`.

---

## Slide 1: Title Slide
* **Project Title**: **AGRI NEXA AI**
* **Subtitle**: *Intelligent Plant Disease Detection and Crop Health Assessment System*
* **Core Focus**: Deep Learning Leaf Pathology Diagnosis (MobileNetV2 + Grad-CAM) & Biosensor Crop Health Classification (Random Forest)
* **Stack**: Python • TensorFlow/Keras • Scikit-learn • OpenCV • FastAPI • Streamlit • Plotly

---

## Slide 2: Problem Statement & Motivation
* **Why This Matters**:
  * Foliar fungal/bacterial diseases destroy **20–40%** of annual crop yields if detected late.
  * Sub-optimal soil moisture and nitrogen deficits silently push crops into physiological stress before visible wilting occurs.
  * Farmers often lack instant, explainable, localized agronomic tools—black-box AI outputs without visual justification fail to earn trust.
* **Agri Nexa AI Solution**: Unifies **Visual Leaf Pathology Detection** and **Root-Zone Crop Health Assessment** into a fast, explainable web platform.

---

## Slide 3: System Architecture
* **Flowchart Visual**:
  1. **User Browser (`http://localhost:8501`)** — Streamlit SaaS interface for image upload & field sensor entry.
  2. **REST API Gateway (`http://127.0.0.1:8000`)** — FastAPI with Pydantic v2 validation, CORS, and asynchronous threadpool inference.
  3. **In-Memory Model Registry** — Models loaded once at boot via `@asynccontextmanager` lifespan management.
  4. **AI Engines**:
     * **Module 1 (Vision)**: OpenCV (`224×224 RGB`) → MobileNetV2 Transfer Learning → Grad-CAM Overlay.
     * **Module 2 (Tabular)**: StandardScaler / Sensor Metrics → Random Forest → Healthy Baseline Radar & Care Actions.

---

## Slide 4: Datasets Used (Verified Corpus)
| Module | Source | Total Samples | Features / Classes | Train / Val / Test Split |
|---|---|---|---|---|
| **Plant Disease Detection** | Penn State / EPFL PlantVillage | **2,400 RGB Images** | **16 balanced classes** (6 Healthy, 10 Diseased across Apple, Corn, Grape, Bell Pepper, Potato, Tomato; 150 imgs/class) | **1,680 Train / 360 Val / 360 Test** (Zero leakage) |
| **Crop Health Assessment** | Plant Health Biosensor Benchmark | **1,200 Unique Records** | **11 soil & physiological features** → *Healthy* (299), *Moderate Stress* (401), *High Stress* (500) | **960 Train / 240 Test** (80/20 stratified) |

* **Slide Images to Insert**:
  * `reports/eda/04_plant_disease_class_distribution.png`
  * `reports/eda/05_plant_disease_sample_grid.png`
  * `reports/eda/01_crop_health_class_distribution.png`

---

## Slide 5: Plant Disease Detection Model (Why MobileNetV2?)
* **Why MobileNetV2 (Good & Easy to Explain)**:
  * Uses **Transfer Learning** from ImageNet (1.4M images), avoiding overfitting on medium-sized leaf datasets.
  * Employs lightweight **Depthwise Separable Convolutions** (~2.43M total params; only 168K trainable head params), making inference **fast even on standard laptops without a GPU**.
  * Head Layers: `GlobalAveragePooling2D → BatchNormalization → Dense(128, ReLU) → Dropout(0.30) → Softmax(16)`.
* **Why Grad-CAM Explainability?**
  * Computes gradients from the predicted class score back to the final `Conv_1` feature maps.
  * Produces a heatmap highlighting **exact fungal spots/blight lesions** so evaluators see *where* the AI looked.

---

## Slide 6: Plant Disease Detection — Evaluation Results
* **Headline Metrics (Evaluated on 360 Unseen Test Images across 16 Classes)**:
  * **Test Accuracy**: **95.00%** (342 / 360 exact classifications)
  * **Macro Precision**: **95.02%**
  * **Macro Recall**: **94.96%**
  * **Macro F1-Score**: **94.92%**
  * **Peak Validation Accuracy**: **94.72%**
* **100% Test F1 Classes**: Apple Black Rot, Apple Healthy, Corn Healthy, Grape Black Rot, Grape Healthy.
* **Slide Images to Insert**:
  * `reports/plant_disease/01_training_curves_mobilenetv2.png`
  * `reports/plant_disease/02_plant_disease_confusion_matrix.png`
  * `reports/plant_disease/03_per_class_f1_chart.png`
  * `reports/gradcam_samples/gradcam_1_Apple___Apple_scab.png`
  * `reports/gradcam_samples/gradcam_2_Corn_maize___Common_rust_.png`

---

## Slide 7: Crop Health Assessment — Models & Benchmark Results
* **Why Random Forest Classifier?**
  * Combines 100 decorrelated decision trees (`max_depth=8`) to handle non-linear soil and plant physiological thresholds reliably.
* **4-Model Comparison (Unseen Test Split, N = 240)**:

| Algorithm | Test Accuracy | Macro F1-Score | 5-Fold CV F1 |
|---|---|---|---|
| **Random Forest (Champion)** | **100.00%** | **1.0000** | **99.81%** |
| **Decision Tree** | **100.00%** | **1.0000** | 99.72% |
| **Logistic Regression** | 73.33% | 0.7298 | 76.81% |
| **K-Nearest Neighbours (KNN)** | 67.50% | 0.6697 | 65.34% |

* **Key Feature Insight**: `Soil Moisture (67.3%)` and `Nitrogen Level (18.0%)` dominate physiological crop stress separation — linear boundaries (Logistic Regression) miss axis-aligned moisture/nutrient cutoffs that tree models capture cleanly.
* **Academic Candor Note for Q&A**: *Mention openly that the benchmark biosensor dataset labels follow structured physiological rules on moisture and nitrogen, so local field sensor calibration is recommended before commercial deployment.*
* **Slide Images to Insert**:
  * `reports/crop_health/01_crop_health_model_comparison.png`
  * `reports/crop_health/02_crop_health_confusion_matrix.png`
  * `reports/crop_health/03_crop_health_feature_importance.png`
  * `reports/eda/02_crop_health_key_features_boxplot.png`

---

## Slide 8: Security, Engineering & Live Testing Verification
* **Defensive Validation**: Rejects corrupt bytes, uniform blank images, >10 MB files, unsupported MIME formats (HTTP 400), and out-of-range soil measurements (HTTP 422).
* **Automated Test Suite**: **9/9 pytest unit & API integration tests passing** in 8.08s (covering zero dataset leakage, image guards, model loading, API inference, and frontend resilience).
* **Live End-to-End Verification**: Verified local FastAPI (`http://127.0.0.1:8000`) + Streamlit (`http://localhost:8501`) with real test leaf inference + Grad-CAM generation.

---

## Slide 9: Limitations & Future Scope
* **Current Limitations**:
  * Laboratory PlantVillage images feature uniform backgrounds; complex outdoor field shadows/clutter require field-collected fine-tuning.
  * Biosensor dataset requires IoT hardware integration for automated real-time logging.
* **Future Enhancements**:
  * Expand into additional regional crops & insect pest detection.
  * Integrate live IoT ESP32/LoRaWAN soil moisture & NPK sensors directly to FastAPI.
  * Add regional Indian language support & TensorFlow Lite mobile app offline deployment.
