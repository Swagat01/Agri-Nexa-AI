# Agri Nexa AI — Dataset Sources & Provenance

All datasets used in **Agri Nexa AI** are authentic, publicly available agricultural datasets preprocessed with strict stratified train/validation/test isolation to prevent data leakage.

---

## 1. Plant Disease Detection Dataset

* **Source**: Penn State University / EPFL **PlantVillage Repository** ([github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset))
* **Total Image Count**: **2,400 authentic RGB leaf photographs** (150 images × 16 balanced categories across 6 crop species)
* **Partitioning**: 70% Training (**1,680** images), 15% Validation (**352** images), 15% Unseen Test (**368** images)
* **Healthy Categories (6 × 150 = 900 images)**:
  - `Apple___healthy`
  - `Corn_(maize)___healthy`
  - `Grape___healthy`
  - `Pepper,_bell___healthy`
  - `Potato___healthy`
  - `Tomato___healthy`
* **Diseased Categories (10 × 150 = 1,500 images)**:
  - `Apple___Apple_scab` (*Venturia inaequalis*)
  - `Apple___Black_rot` (*Botryosphaeria obtusa*)
  - `Corn_(maize)___Common_rust_` (*Puccinia sorghi*)
  - `Corn_(maize)___Northern_Leaf_Blight` (*Exserohilum turcicum*)
  - `Grape___Black_rot` (*Guignardia bidwellii*)
  - `Pepper,_bell___Bacterial_spot` (*Xanthomonas campestris*)
  - `Potato___Early_blight` (*Alternaria solani*)
  - `Potato___Late_blight` (*Phytophthora infestans*)
  - `Tomato___Early_blight` (*Alternaria solani*)
  - `Tomato___Late_blight` (*Phytophthora infestans*)
* **Preprocessing**: Validated via PIL/OpenCV integrity checks, converted BGR → RGB, resized to 224 × 224, normalized to `[0, 1]` float tensors, and augmented strictly during training (`RandomFlip`, `RandomRotation`, `RandomContrast`).

---

## 2. Crop Health Assessment Dataset

* **Source**: Plant Health Biosensor & Environmental Benchmark (`ziya06/plant-health-data`, mirrored at `prekshadhar/CropGuard`)
* **Total Record Count**: **1,200 unique observations** (0 missing values, 0 duplicates)
* **Partitioning**: Stratified 80% Train (**960** rows) / 20% Unseen Test (**240** rows)
* **Target Variable**: `Plant_Health_Status`
  - `High Stress`: 500 samples (41.7%)
  - `Moderate Stress`: 401 samples (33.4%)
  - `Healthy`: 299 samples (24.9%)
* **Input Feature Schema (11 Features)**:
  1. `soil_moisture` (%)
  2. `ambient_temperature` (°C)
  3. `soil_temperature` (°C)
  4. `humidity` (%)
  5. `light_intensity` (Lux)
  6. `soil_ph` (pH)
  7. `nitrogen_level` (mg/kg)
  8. `phosphorus_level` (mg/kg)
  9. `potassium_level` (mg/kg)
  10. `chlorophyll_content` (mg/m²)
  11. `electrochemical_signal` (mV)
* **Benchmark Caveat**: This dataset reflects clean threshold-structured physiological sensor profiles primarily driven by root-zone soil moisture and nitrogen boundaries; field deployment across diverse regions requires local soil calibration.
