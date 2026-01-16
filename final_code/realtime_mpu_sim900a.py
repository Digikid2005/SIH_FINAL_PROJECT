import time
import pandas as pd
from collections import deque
import joblib
import smbus2
import serial
from features import extract_features_from_window

AUDIO_PATH = "/home/dell_sm/accident_detection/accident_detectionv2/audio.amr"

# -------------------------
# Load ML Model
# -------------------------
clf = joblib.load("rf_accident_model.joblib")
scaler = joblib.load("scaler.joblib")
feature_cols = joblib.load("feature_columns.joblib")

# -------------------------
# MPU Initialization
# -------------------------
bus = smbus2.SMBus(1)
MPU_ADDR = 0x68
bus.write_byte_data(MPU_ADDR, 0x6B, 0)

def read_word(r):
    h = bus.read_byte_data(MPU_ADDR, r)
    l = bus.read_byte_data(MPU_ADDR, r+1)
    v = (h << 8) + l
    if v >= 0x8000: 
        v = -((65535 - v) + 1)
    return v

def read_mpu():
    ax = read_word(0x3B)/16384.0*9.81
    ay = read_word(0x3D)/16384.0*9.81
    az = read_word(0x3F)/16384.0*9.81
    gx = read_word(0x43)/131.0
    gy = read_word(0x45)/131.0
    gz = read_word(0x47)/131.0
    return ax, ay, az, gx, gy, gz

# -------------------------
# SIM900A (Audio + Call + SMS)
# -------------------------
try:
    sim = serial.Serial("/dev/ttyAMA0", 115200, timeout=1)
    sim_connected = True
    print("📡 SIM900A ready")
except:
    sim_connected = False
    print("❌ SIM900A missing")

def sim_send(cmd, wait=1):
    sim.write((cmd + "\r").encode())
    time.sleep(wait)
    print(sim.read(500).decode(errors="ignore"))

def upload_audio_to_sim900a():
    """ Upload audio.amr to SIM900A filesystem """
    with open(AUDIO_PATH, "rb") as f:
        data = f.read()

    sim_send('AT+FSCREATE="/audio.amr"')
    cmd = f'AT+FSWRITE="/audio.amr",0,{len(data)},10'
    sim.send(cmd + "\r")
    time.sleep(1)

    sim.write(data)  
    time.sleep(2)
    print("🎵 Audio uploaded to SIM900A")

def play_audio():
    """ Play audio file during call """
    sim_send('AT+CREC=4,"/audio.amr",0,50')

def make_call_with_voice(number):
    print("📞 Dialing...")
    sim_send("AT")
    sim_send(f"ATD{number};", wait=2)

    print("🎵 Playing accident audio message...")
    play_audio()

    time.sleep(12)   # Let audio finish
    sim_send("ATH")  # Hang up
    print("📵 Call Ended")

def send_sms(number, msg):
    sim_send("AT+CMGF=1")
    sim_send('AT+CSCS="GSM"')
    sim_send(f'AT+CMGS="{number}"')
    time.sleep(1)
    sim.write(msg.encode())
    sim.write(bytes([26]))
    time.sleep(3)
    print("📨 SMS sent")

# -------------------------
# Accident Logic
# -------------------------
ACCIDENT_THRESHOLD = 0.407
window = deque(maxlen=100)
last_accident = False

print("⏳ Uploading audio...")
upload_audio_to_sim900a()

print("✅ Ready: MPU + SIM900A + Voice Call")

while True:
    ax, ay, az, gx, gy, gz = read_mpu()

    window.append({
        "ax": ax, "ay": ay, "az": az,
        "gx": gx, "gy": gy, "gz": gz,
        "temp": 0, "hum": 0,
        "latitude": 0, "longitude": 0,
        "speed": 0, "label": 0
    })

    if len(window) == 100:
        df = pd.DataFrame(window)
        feats = extract_features_from_window(df)
        row = pd.DataFrame([feats])[feature_cols]
        prob = clf.predict_proba(scaler.transform(row))[0][1]

        if prob >= ACCIDENT_THRESHOLD:
            print(f"🚨 Accident Detected — P={prob:.3f}")

            if not last_accident:
                make_call_with_voice("+91XXXXXXXXXX")
                send_sms(
                    "+91XXXXXXXXXX",
                    "⚠️ Accident detected. Immediate help needed."
                )
                last_accident = True

        else:
            print(f"✅ Normal — P={prob:.3f}")
            last_accident = False

    time.sleep(0.05)
