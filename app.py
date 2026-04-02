from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load Models
try:
    classifier = joblib.load('models/bed_allocation_model.pkl')
    regressor = joblib.load('models/los_prediction_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    le_gender = joblib.load('models/le_gender.pkl')
except Exception as e:
    print("Models not found. Please run ml_pipeline.py first.")

# In-Memory Database Simulation
hospital_status = {
    'total_general': 50,
    'occupied_general': 45,
    'total_icu': 10,
    'occupied_icu': 8
}

patients_allocated = []
waitlist = []

patient_counter = 1000

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/admin')
def admin():
    return render_template('admin.html')

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify({
        'hospital_status': hospital_status,
        'allocated': patients_allocated[-10:], # Last 10 allocations
        'waitlist': waitlist
    })

@app.route('/api/admit', methods=['POST'])
def admit_patient():
    global patient_counter
    data = request.json
    
    # Extract features matching the model input
    age = int(data.get('age', 45))
    gender = data.get('gender', 'Male')
    hr = int(data.get('heart_rate', 80))
    sys_bp = int(data.get('blood_pressure_sys', 120))
    oxy = int(data.get('oxygen_level', 98))
    sev = int(data.get('symptoms_severity', 2))
    name = data.get('name', f"Patient_{patient_counter}")

    # Prepare input dataframe
    gender_encoded = le_gender.transform([gender])[0]
    input_data = pd.DataFrame([[age, gender_encoded, hr, sys_bp, oxy, sev]], 
                              columns=['age', 'gender', 'heart_rate', 'blood_pressure_sys', 'oxygen_level', 'symptoms_severity'])
    
    scaled_data = scaler.transform(input_data)
    
    # Predict Bed Type (0: No Admisison, 1: General, 2: ICU)
    bed_pred = int(classifier.predict(scaled_data)[0])
    
    # Predict Length of Stay if bed_pred > 0
    los_pred = 0
    if bed_pred > 0:
        los_pred = round(float(regressor.predict(scaled_data)[0]), 1)
        if los_pred < 1: los_pred = 1 # Minimum 1 day stay

    response_data = {
        'patient_id': patient_counter,
        'name': name,
        'predicted_bed_type': ["None", "General", "ICU"][bed_pred],
        'predicted_los': los_pred,
        'status': "Evaluated"
    }

    # Allocation Logic
    if bed_pred == 0:
        response_data['status'] = "Discharged (Home Care)"
    elif bed_pred == 1:
        if hospital_status['occupied_general'] < hospital_status['total_general']:
            hospital_status['occupied_general'] += 1
            response_data['status'] = "Allocated"
            patients_allocated.append(response_data)
        else:
            response_data['status'] = "Waitlisted (General Full)"
            waitlist.append(response_data)
    elif bed_pred == 2:
        if hospital_status['occupied_icu'] < hospital_status['total_icu']:
            hospital_status['occupied_icu'] += 1
            response_data['status'] = "Allocated"
            patients_allocated.append(response_data)
        else:
            response_data['status'] = "Waitlisted (ICU Full)"
            waitlist.append(response_data)
    
    patient_counter += 1
    return jsonify(response_data)

@app.route('/api/discharge/<bed_type>', methods=['POST'])
def discharge(bed_type):
    if bed_type == 'General' and hospital_status['occupied_general'] > 0:
        hospital_status['occupied_general'] -= 1
        # Check waitlist for general
        for p in waitlist:
            if p['predicted_bed_type'] == 'General':
                hospital_status['occupied_general'] += 1
                p['status'] = "Allocated"
                waitlist.remove(p)
                patients_allocated.append(p)
                break
        return jsonify({"message": "General Bed Freed"})
    
    elif bed_type == 'ICU' and hospital_status['occupied_icu'] > 0:
        hospital_status['occupied_icu'] -= 1
        # Check waitlist for ICU
        for p in waitlist:
            if p['predicted_bed_type'] == 'ICU':
                hospital_status['occupied_icu'] += 1
                p['status'] = "Allocated"
                waitlist.remove(p)
                patients_allocated.append(p)
                break
        return jsonify({"message": "ICU Bed Freed"})
    return jsonify({"message": "Invalid Operation"}), 400

@app.route('/api/admin/config', methods=['POST'])
def update_config():
    data = request.json
    if 'total_general' in data:
        hospital_status['total_general'] = max(hospital_status['occupied_general'], int(data['total_general']))
    if 'total_icu' in data:
        hospital_status['total_icu'] = max(hospital_status['occupied_icu'], int(data['total_icu']))
    return jsonify({"message": "Configuration updated successfully", "hospital_status": hospital_status})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
