import time, joblib, serial
import pandas as pd, numpy as np
from collections import deque
from features import extract_features_from_window
import adafruit_dht
import smbus2
import board, busio

# === Load model, scaler, feature columns ===
clf = joblib.load('rf_accident_model.joblib')
scaler = joblib.load('scaler.joblib')
feature_cols = joblib.load('feature_columns.joblib')

# === Initialize sensors ===
# DHT11 on GPIO17
dht_sensor = adafruit_dht.DHT11(board.D17)

# MPU6050 I2C addr 0x68
bus = smbus2.SMBus(1)
MPU_ADDR = 0x68
bus.write_byte_data(MPU_ADDR, 0x6B, 0)  # wake MPU6050

def read_mpu6050():
    def read_word(adr):
        high = bus.read_byte_data(MPU_ADDR, adr)
        low = bus.read_byte_data(MPU_ADDR, adr+1)
        val = (high << 8) + low
        if val >= 0x8000: val = -((65535 - val) + 1)
        return val
    ax = read_word(0x3B) / 16384.0 * 9.81
    ay = read_word(0x3D) / 16384.0 * 9.81
    az = read_word(0x3F) / 16384.0 * 9.81
    gx = read_word(0x43) / 131.0
    gy = read_word(0x45) / 131.0
    gz = read_word(0x47) / 131.0
    return ax, ay, az, gx, gy, gz

# GPS via serial (adjust port if using USB-UART)
gps_serial = serial.Serial('/dev/ttyAMA0', baudrate=9600, timeout=1)

def read_gps_speed():
    try:
        line = gps_serial.readline().decode('ascii', errors='replace')
        if "$GPRMC" in line:
            parts = line.split(',')
            if parts[7]:
                speed_knots = float(parts[7])
                return speed_knots * 0.51444  # convert to m/s
    except:
        pass
    return 0.0

# SIM800L GSM setup (use separate UART if needed)
gsm_serial = serial.Serial('/dev/ttyUSB0', baudrate=9600, timeout=1)

def send_sms(msg, number="+91XXXXXXXXXX"):
    gsm_serial.write(b'AT+CMGF=1\r')
    time.sleep(0.5)
    gsm_serial.write(f'AT+CMGS="{number}"\r'.encode())
    time.sleep(0.5)
    gsm_serial.write(msg.encode() + b"\r")
    time.sleep(0.5)
    gsm_serial.write(bytes([26]))  # CTRL+Z
    print("📱 SMS sent:", msg)

# === Real-time Loop ===
cols = ['ax','ay','az','gx','gy','gz','temp','hum','speed','label']
buffer = deque(maxlen=100)  # 2s window at 50Hz

print("🚗 Starting real-time accident detection...")
while True:
    try:
        ax, ay, az, gx, gy, gz = read_mpu6050()
        temp = dht_sensor.temperature or 0.0
        hum = dht_sensor.humidity or 0.0
        speed = read_gps_speed()
        label = 0  # unknown real-time
        buffer.append({'ax':ax,'ay':ay,'az':az,'gx':gx,'gy':gy,'gz':gz,
                       'temp':temp,'hum':hum,'speed':speed,'label':label})
        if len(buffer) == 100:
            dfw = pd.DataFrame(list(buffer))
            feat = extract_features_from_window(dfw)
            row = pd.DataFrame([feat])[feature_cols]
            Xsc = scaler.transform(row)
            prob = clf.predict_proba(Xsc)[0,1]
            if prob > 0.5:
                print(f"⚠️ Accident Detected! P={prob:.3f}")
                send_sms(f"Accident detected! Speed={speed:.2f} m/s, Temp={temp}°C, Hum={hum}%")
                time.sleep(10)
            else:
                print(f"Normal driving, P={prob:.3f}")
        time.sleep(0.02)  # 50Hz loop
    except KeyboardInterrupt:
        print("Stopped.")
        break
    except Exception as e:
        print("Error:", e)
        time.sleep(0.1)
