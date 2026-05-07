import requests
import time
import random
import numpy as np
from datetime import datetime

API_URL = "http://127.0.0.1:5001/predict"

def simulate_streaming():
    print("Starting UPI Transaction Stream Simulator...")
    print("Streaming live to dashboard service...")
    
    while True:
        # Base normal behavior (Synced with AI training scale for 99.9% precision)
        amount = np.random.exponential(scale=100) + 1
        hour = datetime.now().hour
        day_of_week = datetime.now().weekday()
        user_avg = 105 # Matched identically to the AI's training bounds
        
        # Inject occasional anomaly (10% chance for visibility in demo)
        if random.random() < 0.10:
            type_rand = random.random()
            if type_rand < 0.33:
                amount = 2500 # Guaranteed Extreme Value Fraud
            elif type_rand < 0.66:
                hour = 3 # Night time
                amount = 1800 # Guaranteed Suspicious Night Volume
            else:
                user_avg = 50 # Small user
                amount = 1500 # Unusually high for this specific user
                
        payload = {
            'amount': round(float(amount), 2),
            'hour': int(hour),
            'day_of_week': int(day_of_week),
            'user_avg_spend': round(float(user_avg), 2)
        }
        
        try:
            r = requests.post(API_URL, json=payload)
            result = r.json()
            
            status = "⚠️ ANOMALY" if result['is_anomaly'] == 1 else "✅ NORMAL"
            print(f"[{result['timestamp']}] Amount: ₹{payload['amount']:<8} Status: {status} (Prob: {result['probability']:.2f})")
            
        except Exception as e:
            print(f"Error connecting to API: {e}")
            break
            
        time.sleep(random.uniform(0.5, 2.0)) # Real-time delay

if __name__ == "__main__":
    simulate_streaming()
