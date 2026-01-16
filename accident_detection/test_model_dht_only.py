import time
import pandas as pd
import joblib
from collections import deque
import adafruit_dht
import board
from features import extract_features_from_window

# Load trained model components
clf = joblib.load("rf_accident_model.joblib")
scaler = joblib.load("scaler.joblib")
feature_cols = joblib.load("feature_columns.joblib")

# Initialize DHT11 on GPIO4 (Pin 7) — change if using another pin
dht = adafruit_dht.DHT11(board.D4)

# Rolling buffer to form 2-sec window (50 samples)
buffer = deque(maxlen=100)

while True:
    try:
        temp = dht.temperature
        hum = dht.humidity

        # Default values for missing sensors
        ax = ay = az = 0.0
        gx = gy = gz = 0.0
        speed = 0.0
        label = 0

        buffer.append({
            "ax": ax,
            "ay": ay,
            "az": az,
            "gx": gx,
            "gy": gy,
            "gz": gz,
            "temp": temp,
            "hum": hum,
            "speed": speed,
            "label": label
        })

        if len(buffer) == 100:  # window full
            df = pd.DataFrame(buffer)
            feats = extract_features_from_window(df)
            row = pd.DataFrame([feats])[feature_cols]
            scaled = scaler.transform(row)

            prob = clf.predict_proba(scaled)[0,1]
            pred = int(prob > 0.5)

            print(f"Temp={temp}°C Hum={hum}%  →  P(accident)={prob:.3f}  Pred={pred}")

        time.sleep(0.02)  # ~50 Hz sampling

    except Exception as e:
        print("Sensor read error:", e)
        time.sleep(1)
