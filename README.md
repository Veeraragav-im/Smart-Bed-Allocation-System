# Smart Bed Allocation for Healthcare System using Machine Learning

## 1. Problem Definition
**Real-World Problem:** Hospitals frequently face challenges in managing bed availability, especially during emergencies or pandemics. Patients often experience long wait times, and critical cases might be delayed due to inefficient bed tracking and allocation. Manual allocation is prone to human error and cannot predict future demands.
**Objectives:**
- Automate and optimize hospital bed allocation based on patient severity.
- Predict future bed demands and patient length of stay to manage hospital capacity proactively.
- Minimize wait times for critical patients.
**Expected Outcomes:** An intelligent, real-time dashboards for hospital administrators capable of suggesting bed assignments, forecasting capacity, and managing emergencies efficiently.

## 2. Innovation
The system stands out with several advanced features:
- **Predictive Bed Demand Forecasting:** Time-series and regression models predict how many beds will be needed in the next 24-48 hours.
- **Emergency Patient Prioritization:** ML triage classification assigns severity scores to prioritize ICU/Emergency beds.
- **Multi-Hospital Allocation:** If Hospital A is full, the system recommends Hospital B based on distance and availability.
- **Patient Discharge Prediction:** Predicts Length of Stay (LoS) to foresee when beds will become available.
- **Reinforcement Learning (Concept):** Future implementation where an agent learns the optimal allocation policies by maximizing successful treatments and minimizing wait times.

## 3. Dataset
Since real healthcare records are private, we will simulate a realistic dataset.
**Structure:**
- `patient_id`: Unique identifier
- `age`, `gender`: Demographics
- `heart_rate`, `blood_pressure_sys`, `oxygen_level`: Vitals
- `symptom_severity`: 1 (Low) to 5 (Critical)
- `current_hospital_occupancy`: Percentage of beds filled
- `distance_to_hospital`: Distance in km (for multi-hospital routing)
- `target_admission_type`: 0 (None), 1 (General), 2 (ICU)
- `target_length_of_stay`: Days (Regression target)

## 4. Data Preprocessing
- **Missing Values:** Imputed using KNN-imputer or median imputation for vitals.
- **Feature Engineering:** 
  - `vital_risk_score` calculated from combining oxygen level and blood pressure.
  - `age_risk_factor` highlighting vulnerable age groups.
- **Encoding:** One-hot encoding for categorical variables (Gender, Symptoms).
- **Scaling:** Standard scaling (Z-score normalization) for numerical features like heart rate and distance.

## 5. ML Models
We utilize a multi-model approach for different tasks:
1. **Classification (Admission Type & Prioritization):**
   - **Random Forest:** Robust, handles non-linear relationships well.
   - **XGBoost:** High performance, handles imbalanced emergency cases well.
   - **Neural Network (MLP):** Deep learning approach for complex feature interactions.
2. **Regression (Length of Stay Prediction):**
   - **Gradient Boosting Regressor**
3. **Hyperparameter Tuning:** GridSearch and RandomizedSearch used for XGBoost and Random Forest.

## 6. Evaluation
- **Classification:** Evaluated using Accuracy, Precision, Recall, and F1-score. Emphasizing Recall for critical class (ICU) to avoid false negatives.
- **Regression:** Evaluated using RMSE (Root Mean Square Error) and MAE (Mean Absolute Error).
- **Confusion Matrix:** Used to visualize misclassifications between General and ICU beds.

## 7. System Architecture
- **Backend:** Python with **FastAPI** (for high-speed ML model serving).
- **Frontend:** **HTML/CSS/JS** with Bootstrap/Tailwind for a clean, responsive admin dashboard. Chart.js for visualizations.
- **Database:** **SQLite/MongoDB** to store patient logs and live bed status.
- **Machine Learning API:** Separate inference engine loading trained `.pkl` models.

## 8. UI/UX
- **Dashboard Design:** Clean, dark/light mode adaptable interface.
- **Real-time Bed Tracking:** Visual grid or progress bars showing ICU/General bed availability.
- **Emergency Alerts:** Red flashing indicators for critical patients waiting for beds.
- **Map-based Routing:** Simulation of assigning nearby hospitals when capacity is reached.

## 9. Advanced Features
- **IoT Integration (Simulated):** Continuous streaming of patient vitals automatically updating their triage priority.
- **Role-based Login:** Admin (can override allocation), Nurse (views allocations), Doctor (views patient details).
- **Chatbot:** LLM-based bot (simulated concept) predicting policy guidelines or returning quick bed stats upon text query ("How many ICU beds free?").

## 10. Deployment
- **Cloud AWS/Render:** 
  1. Dockerize the FastAPI app and Frontend.
  2. Push to GitHub.
  3. Connect Render to the GitHub repo to deploy the Web Service.
  4. Use AWS S3 for saving/loading heavy model files.
