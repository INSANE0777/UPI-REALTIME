from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
import os
import sqlite3
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Paths
MODEL_PATH = 'a:/UPI/upi_realtime_monitoring/upi_monitor_model.pkl'
SCALER_PATH = 'a:/UPI/upi_realtime_monitoring/upi_scaler.pkl'
DB_PATH = 'a:/UPI/upi_realtime_monitoring/alerts.db'

# Load artifacts
model = pickle.load(open(MODEL_PATH, 'rb'))
scaler = pickle.load(open(SCALER_PATH, 'rb'))

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            amount REAL,
            hour INTEGER,
            is_anomaly INTEGER,
            probability REAL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    # Feature engineering for the incoming single record
    features = pd.DataFrame([{
        'amount': data['amount'],
        'hour': data['hour'],
        'day_of_week': data['day_of_week'],
        'user_avg_spend': data['user_avg_spend']
    }])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = int(model.predict(features_scaled)[0])
    probability = float(model.predict_proba(features_scaled)[0][1])
    
    response = {
        'is_anomaly': prediction,
        'probability': probability,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Log anomaly to DB if detected
    if prediction == 1:
        init_db() # Double check table existence
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO alerts (timestamp, amount, hour, is_anomaly, probability)
            VALUES (?, ?, ?, ?, ?)
        ''', (response['timestamp'], data['amount'], data['hour'], prediction, probability))
        conn.commit()
        conn.close()
        
    return jsonify(response)

@app.route('/alerts', methods=['GET'])
def get_alerts():
    init_db() # Ensure table exists for GET requests
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM alerts ORDER BY timestamp DESC LIMIT 20')
    rows = cursor.fetchall()
    conn.close()
    
    alerts = []
    for r in rows:
        alerts.append({
            'id': r[0],
            'timestamp': r[1],
            'amount': r[2],
            'hour': r[3],
            'is_anomaly': r[4],
            'probability': r[5]
        })
    return jsonify(alerts)

if __name__ == '__main__':
    app.run(port=5001, debug=False)
