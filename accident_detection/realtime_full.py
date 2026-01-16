import time
import pandas as pd
from collections import deque
import joblib
import smbus2
import serial
import re
from features import extract_features_from_window

# -------------------------------------------------------------------
# Load ML Model
# -------------------------------------------------------------------
clf = joblib.load("rf_accident_model.joblib")
scaler = joblib.load("scaler.joblib")
feature_cols = joblib.load("feature_columns.joblib")

# -------------------------------------------------------------------
# MPU6050 Setup (I2C)
# -------------------------------------------------------------------
bus = smbus2.SMBus(1)
MPU_ADDR = 0x68
bus.write_byte_data(MPU_ADDR, 0x6B, 0)  # wake up sensor

def read_word(reg):
    high = bus.read_byte_data(MPU_ADDR, reg)
    low = bus.read_byte_data(MPU_ADDR, reg+1)
    val = (high << 8) + low
    if val >= 0x8000:
        val = -((65535 - val) + 1)
    return val

def read_mpu():
    ax = read_word(0x3B) / 16384.0 * 9.81
    ay = read_word(0x3D) / 16384.0 * 9.81
    az = read_word(0x3F) / 16384.0 * 9.81
    gx = read_word(0x43) / 131.0
    gy = read_word(0x45) / 131.0
    gz = read_word(0x47) / 131.0
    return ax, ay, az, gx, gy, gz

# -------------------------------------------------------------------
# GPS Setup (UART)
# -------------------------------------------------------------------
gps = serial.Serial('/dev/serial0', baudrate=9600, timeout=1)

def read_gps():
    line = gps.readline().decode("ascii", errors="replace")
    if "$GPRMC" in line:
        parts = line.split(",")
        try:
            lat_raw = parts[3]
            lat_dir = parts[4]
            lon_raw = parts[5]
            lon_dir = parts[6]
            speed_knots = float(parts[7])

            # convert latitude DDMM.MMMM → decimal
            lat_deg = float(lat_raw[:2])
            lat_min = float(lat_raw[2:])
            lat = lat_deg + (lat_min / 60.0)
            if lat_dir == "S": lat = -lat

            # convert longitude
            lon_deg = float(lon_raw[:3])
            lon_min = float(lon_raw[3:])
            lon = lon_deg + (lon_min / 60.0)
            if lon_dir == "W": lon = -lon

            speed = speed_knots * 0.51444  # convert to m/s
            return lat, lon, speed
        except:
            return None
    return None

# -------------------------------------------------------------------
# SIM800L Setup (USB Serial)
# -------------------------------------------------------------------
try:
    sim = serial.Serial("/dev/ttyUSB0", baudrate=9600, timeout=1)
    sim_connected = True
except:
    sim_connected = False
    print("❌ SIM800L not detected on /dev/ttyUSB0")

def send_sms(number, message):
    if not sim_connected:
        print("⚠ SIM800L not available, skipping SMS")
        return

    sim.write(b'AT\r')
    time.sleep(1)
    sim.write(b'AT+CMGF=1\r')  # text mode
    time.sleep(1)
    sim.write(('AT+CMGS="' + number + '"\r').encode())
    time.sleep(1)
    sim.write((message + "\r").encode())
    time.sleep(1)
    sim.write(bytes([26]))  # Ctrl+Z to send SMS
    time.sleep(2)
    print("📨 SMS Sent!")

# -------------------------------------------------------------------
# Sliding Window for ML
# -------------------------------------------------------------------
window = deque(maxlen=100)

print("\n⏳ Initializing sensors...")
time.sleep(3)
print("✅ System Ready")
print("🔄 Starting Real-Time Accident Detection...\n")

while True:
    try:
        # ------------------- MPU readings -------------------
        ax, ay, az, gx, gy, gz = read_mpu()

        # -------------------- GPS readings ------------------
        gps_data = read_gps()
        if gps_data:
            lat, lon, speed = gps_data
        else:
            lat, lon, speed = 0, 0, 0

        # -------------------- Append to window --------------
        window.append({
            "ax": ax, "ay": ay, "az": az,
            "gx": gx, "gy": gy, "gz": gz,
            "temp": 0, "hum": 0,
            "latitude": lat,
            "longitude": lon,
            "speed": speed,
            "label": 0
        })

        # -------------------- Predict ------------------------
        if len(window) == 100:
            df = pd.DataFrame(window)
            feats = extract_features_from_window(df)
            row = pd.DataFrame([feats])[feature_cols]
            scaled = scaler.transform(row)

            prob = clf.predict_proba(scaled)[0][1]

            if prob > 0.5:
                print(f"🚨 Accident Likely — P={prob:.3f}, Speed={speed:.2f} m/s")
                message = f"Accident detected! Location: {lat},{lon}"
                send_sms("+91XXXXXXXXXX", message)
            else:
                print(f"✅ Normal Motion — P={prob:.3f}")

        time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n🛑 User stopped the program.")
        break
    except Exception as e:
        print("Error:", e)
        time.sleep(0.1)
