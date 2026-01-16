import time
import pandas as pd
import numpy as np
from collections import deque
import joblib
import adafruit_dht
import board
import smbus2
from features import extract_features_from_window

# ---------------------------
# Load ML Model + Scaler
# ---------------------------
clf = joblib.load("rf_accident_model.joblib")
scaler = joblib.load("scaler.joblib")
feature_cols = joblib.load("feature_columns.joblib")

# ---------------------------
# DHT11 Sensor on GPIO4 (Pin 7)
# ---------------------------
dht = adafruit_dht.DHT11(board.D4)

# ---------------------------
# MPU6050 Setup (I2C)
# ---------------------------
bus = smbus2.SMBus(1)
MPU_ADDR = 0x68  # change to 0x69 if AD0 pin is HIGH

# wake up sensor
try:
    bus.write_byte_data(MPU_ADDR, 0x6B, 0)
except:
    print("❌ MPU6050 not detected — check wiring & run i2cdetect")
    exit()

def read_mpu6050():
    def read_word(reg):
        high = bus.read_byte_data(MPU_ADDR, reg)
        low = bus.read_byte_data(MPU_ADDR, reg+1)
        val = (high << 8) + low
        if val >= 0x8000:
            val = -((65535 - val) + 1)
        return val

    ax = read_word(0x3B) / 16384.0 * 9.81
    ay = read_word(0x3D) / 16384.0 * 9.81
    az = read_word(0x3F) / 16384.0 * 9.81
    gx = read_word(0x43) / 131.0
    gy = read_word(0x45) / 131.0
    gz = read_word(0x47) / 131.0
    return ax, ay, az, gx, gy, gz

# ---------------------------
# Rolling Buffer for 2-sec Window
# ---------------------------
buffer = deque(maxlen=100)  # 50Hz × 2 sec

print("\n✅ Real-time Accident Detection Running...\n")
print("Press CTRL+C to stop\n")

while True:
    try:
        # Read MPU
        ax, ay, az, gx, gy, gz = read_mpu6050()

        # Read DHT safely
        try:
            temp = dht.temperature
            hum = dht.humidity
        except:
            temp, hum = 0, 0  # fallback

        # No GPS available → set to 0
        speed = 0.0

        # Store in window buffer
        buffer.append({
            "ax": ax, "ay": ay, "az": az,
            "gx": gx, "gy": gy, "gz": gz,
            "temp": temp, "hum": hum,
            "speed": speed,
            "label": 0
        })

        # Predict when buffer full
        if len(buffer) == 100:
            df = pd.DataFrame(buffer)
            feats = extract_features_from_window(df)
            row = pd.DataFrame([feats])[feature_cols]
            scaled = scaler.transform(row)
            prob = clf.predict_proba(scaled)[0][1]

            if prob > 0.5:
                print(f"🚨 Accident Detected! Probability = {prob:.3f}")
            else:
                print(f"✅ Normal Motion — P = {prob:.3f}")

        time.sleep(0.02)  # ~50Hz sampling

    except KeyboardInterrupt:
        print("\n🛑 User stopped program.")
        break
    except Exception as e:
        print("Error:", e)
        time.sleep(0.1)
