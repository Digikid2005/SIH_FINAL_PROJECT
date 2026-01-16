import time
from collections import deque

import numpy as np
import joblib
import serial
import smbus2 as smbus      # ✅ Updated to smbus2

from tflite_runtime.interpreter import Interpreter

###############################################
# 1. CONSTANTS (must match your training code)
###############################################

WINDOW_SIZE = 50
STEP_SIZE   = 10

SENSOR_COLS = ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]

NORMAL_THRESHOLD = 0.8

DANGEROUS_LABELS = {"AGGRESSIVE"}

ALERT_PHONE = "+919692197124"
ALERT_SMS_TEXT = "ALERT: Possible accident/aggressive event detected!"
ALERT_COOLDOWN_SEC = 60

GSM_PORT = "/dev/serial0"
GSM_BAUD = 115200

###############################################
# 2. LOAD MODELS & SCALERS
###############################################

print("\n[INFO] Loading models and scalers...")

xgb_model     = joblib.load("xgb_model.joblib")
scaler_feat   = joblib.load("scaler_feat.joblib")
scaler_seq    = joblib.load("scaler_seq.joblib")
label_encoder = joblib.load("label_encoder.joblib")

print("[OK] XGBoost + scalers + label encoder loaded")

interpreter = Interpreter(model_path="lstm_model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("[OK] LSTM TFLite model loaded\n")

###############################################
# 3. MPU6050 SETUP (I2C via smbus2)
###############################################

MPU_ADDR    = 0x68
PWR_MGMT_1  = 0x6B
ACCEL_XOUT  = 0x3B
GYRO_XOUT   = 0x43

bus = smbus.SMBus(1)  # I2C bus 1 on Pi (from smbus2)

def init_mpu6050():
    bus.write_byte_data(MPU_ADDR, PWR_MGMT_1, 0)
    print("[OK] MPU6050 initialized")

def read_word(reg):
    high = bus.read_byte_data(MPU_ADDR, reg)
    low  = bus.read_byte_data(MPU_ADDR, reg + 1)
    val = (high << 8) + low
    if val >= 0x8000:
        val = -((65535 - val) + 1)
    return val

def read_mpu():
    ax = read_word(ACCEL_XOUT)
    ay = read_word(ACCEL_XOUT + 2)
    az = read_word(ACCEL_XOUT + 4)

    gx = read_word(GYRO_XOUT)
    gy = read_word(GYRO_XOUT + 2)
    gz = read_word(GYRO_XOUT + 4)

    ax_g = ax / 16384.0
    ay_g = ay / 16384.0
    az_g = az / 16384.0

    gx_dps = gx / 131.0
    gy_dps = gy / 131.0
    gz_dps = gz / 131.0

    return [ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps]

###############################################
# 4. GSM / SIM900A SETUP
###############################################

def init_gsm():
    ser = serial.Serial(GSM_PORT, GSM_BAUD, timeout=1)
    time.sleep(2)

    def send_cmd(cmd, delay=0.5):
        ser.write((cmd + "\r").encode())
        time.sleep(delay)
        ser.read(ser.in_waiting or 1)

    print("[INFO] Initializing GSM module...")
    send_cmd("AT")
    send_cmd("ATE0")
    send_cmd("AT+CMGF=1")
    print("[OK] GSM initialized")
    return ser

def send_sms(ser, phone, text):
    print(f"[ALERT] Sending SMS to {phone}")
    ser.write(b'AT+CMGF=1\r')
    time.sleep(0.5)
    cmd = f'AT+CMGS="{phone}"\r'
    ser.write(cmd.encode())
    time.sleep(0.5)
    ser.write(text.encode())
    ser.write(bytes([26]))
    time.sleep(3)
    print("[OK] SMS sent")

def make_call(ser, phone, ring_time=20):
    print(f"[ALERT] Calling {phone}")
    cmd = f"ATD{phone};\r"
    ser.write(cmd.encode())
    time.sleep(ring_time)
    ser.write(b"ATH\r")
    time.sleep(1)
    print("[OK] Call ended")

###############################################
# 5. FEATURE EXTRACTION
###############################################

def extract_features_from_window(window_scaled):

    feats = []

    for idx in range(window_scaled.shape[1]):
        axis = window_scaled[:, idx]
        feats.append(axis.mean())
        feats.append(axis.std())
        feats.append(axis.max())
        feats.append(axis.min())

    acc_mag  = np.linalg.norm(window_scaled[:, 0:3], axis=1)
    gyro_mag = np.linalg.norm(window_scaled[:, 3:6], axis=1)

    for arr in [acc_mag, gyro_mag]:
        feats.append(arr.mean())
        feats.append(arr.std())
        feats.append(arr.max())
        feats.append(arr.min())

    jerk = np.diff(acc_mag)
    if len(jerk) > 0:
        feats.append(jerk.mean())
        feats.append(jerk.std())
        feats.append(jerk.max())
        feats.append(jerk.min())
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0])

    return np.array(feats, dtype=np.float32).reshape(1, -1)

###############################################
# 6. HYBRID PREDICTION
###############################################

def hybrid_predict(window_raw):

    window_scaled = scaler_seq.transform(window_raw)

    # XGBoost
    xgb_feats = extract_features_from_window(window_scaled)
    xgb_feats_scaled = scaler_feat.transform(xgb_feats)
    xgb_probs = xgb_model.predict_proba(xgb_feats_scaled)[0]

    xgb_class = int(np.argmax(xgb_probs))
    xgb_conf  = float(xgb_probs[xgb_class])
    xgb_label = label_encoder.inverse_transform([xgb_class])[0]

    if xgb_conf >= NORMAL_THRESHOLD:
        return xgb_label, "XGBOOST", xgb_conf

    # LSTM fallback
    lstm_input = window_scaled.reshape(1, WINDOW_SIZE, len(SENSOR_COLS)).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], lstm_input)
    interpreter.invoke()
    lstm_probs = interpreter.get_tensor(output_details[0]['index'])[0]

    lstm_class = int(np.argmax(lstm_probs))
    lstm_conf  = float(lstm_probs[lstm_class])
    lstm_label = label_encoder.inverse_transform([lstm_class])[0]

    return lstm_label, "LSTM", lstm_conf

###############################################
# 7. MAIN LOOP
###############################################

def main():
    print("[INFO] Starting accident detection system...\n")

    init_mpu6050()
    gsm = init_gsm()

    buffer = deque(maxlen=WINDOW_SIZE)
    sample_counter = 0
    last_alert_time = 0

    dt = 0.02

    print("[INFO] Running. Press Ctrl+C to stop.\n")

    while True:
        try:
            sample = read_mpu()
            buffer.append(sample)
            sample_counter += 1

            if len(buffer) == WINDOW_SIZE and (sample_counter % STEP_SIZE == 0):

                window_raw = np.array(buffer, dtype=np.float32)
                label, source, conf = hybrid_predict(window_raw)

                print(f"Prediction={label:12s} via={source:8s} conf={conf:.2f}")

                now = time.time()

                if label.upper() in {lbl.upper() for lbl in DANGEROUS_LABELS}:
                    if now - last_alert_time >= ALERT_COOLDOWN_SEC:
                        print("[!!!] DANGEROUS EVENT DETECTED → sending alert")
                        send_sms(gsm, ALERT_PHONE, ALERT_SMS_TEXT)
                        make_call(gsm, ALERT_PHONE, ring_time=20)
                        last_alert_time = now
                    else:
                        print("[INFO] Dangerous event, but cooldown active.")

            time.sleep(dt)

        except KeyboardInterrupt:
            print("\n[INFO] Stopping system.")
            break
        except Exception as e:
            print("[ERROR]", e)
            time.sleep(1)

if __name__ == "__main__":
    main()


