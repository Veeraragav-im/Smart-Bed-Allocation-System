import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, mean_absolute_error
import joblib
import os

# 1. Generate Simulated Dataset
def generate_data(num_samples=5000):
    np.random.seed(42)
    data = {
        'age': np.random.randint(1, 100, num_samples),
        'gender': np.random.choice(['Male', 'Female'], num_samples),
        'heart_rate': np.random.randint(50, 160, num_samples),
        'blood_pressure_sys': np.random.randint(80, 200, num_samples),
        'oxygen_level': np.random.randint(70, 100, num_samples),
        'symptoms_severity': np.random.randint(1, 6, num_samples) # 1 (mild) to 5 (critical)
    }
    df = pd.DataFrame(data)

    # Feature Engineering & Target Logic
    # Calculate a risk score based on vitals and age
    df['risk_score'] = (
        (df['age'] > 65).astype(int) * 2 +
        (df['symptoms_severity'] >= 4).astype(int) * 3 +
        (df['oxygen_level'] < 90).astype(int) * 3 +
        (df['heart_rate'] > 120).astype(int) * 1 +
        (df['blood_pressure_sys'] > 160).astype(int) * 1
    )

    # Bed allocation logic based on risk score
    # 0 = No Admission (Home Meds), 1 = General Bed, 2 = ICU
    conditions = [
        (df['risk_score'] >= 7),
        (df['risk_score'] >= 3) & (df['risk_score'] < 7)
    ]
    choices = [2, 1]
    df['target_bed_type'] = np.select(conditions, choices, default=0)

    # Target Length of Stay (LoS)
    # LoS is correlated with severity and if they are admitted
    df['target_los'] = np.where(df['target_bed_type'] == 0, 0,
                                np.random.randint(1, 5, num_samples) + df['risk_score'])
    
    # Introduce some noise to make ML learn rather than just an IF-ELSE rule
    df['target_bed_type'] = np.where(np.random.rand(num_samples) < 0.05, 
                                     np.random.choice([0,1,2]), 
                                     df['target_bed_type'])
    return df

print("Generating Data...")
df = generate_data()
df.to_csv('synthetic_patient_data.csv', index=False)

# 2. Data Preprocessing
print("Preprocessing Data...")
# Encode Categorical
le_gender = LabelEncoder()
df['gender'] = le_gender.fit_transform(df['gender'])

X = df[['age', 'gender', 'heart_rate', 'blood_pressure_sys', 'oxygen_level', 'symptoms_severity']]
y_bed = df['target_bed_type']
y_los = df['target_los']

X_train, X_test, y_bed_train, y_bed_test = train_test_split(X, y_bed, test_size=0.2, random_state=42)
_, _, y_los_train, y_los_test = train_test_split(X, y_los, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Model Training - Classification (Bed Type)
print("Training Classification Models...")
# Random Forest
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train_scaled, y_bed_train)
rf_pred = rf_clf.predict(X_test_scaled)
print(f"Random Forest Accuracy: {accuracy_score(y_bed_test, rf_pred):.4f}")

# XGBoost
xgb_clf = XGBClassifier(eval_metric='mlogloss', random_state=42)
xgb_clf.fit(X_train_scaled, y_bed_train)
xgb_pred = xgb_clf.predict(X_test_scaled)
print(f"XGBoost Accuracy: {accuracy_score(y_bed_test, xgb_pred):.4f}")

# Neural Network (MLP)
mlp_clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
mlp_clf.fit(X_train_scaled, y_bed_train)
mlp_pred = mlp_clf.predict(X_test_scaled)
print(f"Neural Network Accuracy: {accuracy_score(y_bed_test, mlp_pred):.4f}")

print("\nClassification Report (XGBoost):")
print(classification_report(y_bed_test, xgb_pred))

# 4. Model Training - Regression (Length of Stay)
print("Training Regression Model for LoS (Only Admitted Patients)...")
# Filter data for those admitted
X_train_los = X_train_scaled[y_bed_train > 0]
y_los_train_filtered = y_los_train[y_bed_train > 0]

X_test_los = X_test_scaled[y_bed_test > 0]
y_los_test_filtered = y_los_test[y_bed_test > 0]

rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train_los, y_los_train_filtered)
los_pred = rf_reg.predict(X_test_los)

print(f"LoS Prediction RMSE: {np.sqrt(mean_squared_error(y_los_test_filtered, los_pred)):.4f} days")
print(f"LoS Prediction MAE: {mean_absolute_error(y_los_test_filtered, los_pred):.4f} days")

# 5. Save the best models and preprocessors
print("Saving Models and Preprocessors...")
os.makedirs('models', exist_ok=True)
joblib.dump(xgb_clf, 'models/bed_allocation_model.pkl')
joblib.dump(rf_reg, 'models/los_prediction_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(le_gender, 'models/le_gender.pkl')
print("Pipeline Completed Successfully.")
