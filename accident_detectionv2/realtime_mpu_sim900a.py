import time

import json

import random

import pandas as pd

from collections import deque

import joblib

import smbus2

import serial

import paho.mqtt.client as mqtt

from features import extract_features_from_window



# -------------------------------------------------------------------

# MQTT For Dashboard

# -------------------------------------------------------------------

BROKER = "localhost"

TOPIC = "roadguardian/data"



mqtt_client = mqtt.Client()

try:

    mqtt_client.connect(BROKER, 1883, 60)

    print("ðŸ“¡ MQTT Connected to Dashboard")

except Exception as e:

    print("âŒ MQTT connection failed:", e)



# -------------------------------------------------------------------

# Load ML Model

# -------------------------------------------------------------------

clf = joblib.load("rf_accident_model.joblib")

scaler = joblib.load("scaler.joblib")

feature_cols = joblib.load("feature_columns.joblib")



# -------------------------------------------------------------------

# MPU6050 (I2C)

# -------------------------------------------------------------------

bus = smbus2.SMBus(1)

MPU_ADDR = 0x68

bus.write_byte_data(MPU_ADDR, 0x6B, 0)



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

# SIM900A (CALL + SMS)

# -------------------------------------------------------------------

try:

    sim = serial.Serial("/dev/ttyAMA0", 115200, timeout=1)

    sim_connected = True

    print("ðŸ“¡ SIM900A ready on /dev/ttyAMA0 (115200 baud)")

except:

    sim_connected = False

    print("âŒ SIM900A not detected")





def sim_send(cmd, wait=1):

    """Send AT command and print reply."""

    if not sim_connected:

        return

    sim.write((cmd + "\r").encode())

    time.sleep(wait)

    resp = sim.read(999).decode(errors="ignore")

    print(resp)





def send_sms(number, message):

    if not sim_connected:

        print("âš  SIM900A not connected")

        return False



    print("ðŸ“¨ Sending SMS...")



    sim_send("AT")

    sim_send("AT+CMGF=1")

    sim_send('AT+CSCS="GSM"')



    sim_send(f'AT+CMGS="{number}"')

    time.sleep(1)



    sim.write(message.encode())

    sim.write(bytes([26]))  # CTRL+Z

    time.sleep(3)



    print("âœ… SMS Sent")

    return True





def make_call(number):

    if not sim_connected:

        print("âš  SIM900A unavailable for calling")

        return False



    print(f"ðŸ“ž Dialing {number}...")

    sim_send("AT")

    sim_send(f"ATD{number};", wait=2)



    print("ðŸ“ž Call Ringing 15 sec...")

    time.sleep(15)

    sim_send("ATH")



    print("ðŸ“µ Call Ended")

    return True





# -------------------------------------------------------------------

# Accident logic

# -------------------------------------------------------------------

window = deque(maxlen=100)

last_accident = False

ACCIDENT_THRESHOLD = 0.407



print("\nâ³ Initializing System...")

time.sleep(2)

print("âœ… System Ready | MPU6050 + SIM900A (CALL + SMS) + MQTT Dashboard\n")





# -------------------------------------------------------------------

# Main Loop

# -------------------------------------------------------------------

while True:

    try:

        # Read MPU Values

        ax, ay, az, gx, gy, gz = read_mpu()



        # Fake DHT data for Dashboard

        temp = random.uniform(28, 35)

        hum = random.uniform(75, 95)



        lat, lon, speed = 0.0, 0.0, 0.0



        window.append({

            "ax": ax, "ay": ay, "az": az,

            "gx": gx, "gy": gy, "gz": gz,

            "temp": temp, "hum": hum,

            "latitude": lat,

            "longitude": lon,

            "speed": speed,

            "label": 0

        })



        prob = 0.0

        event_type = "NORMAL"

        call_status = None

        sms_status = None



        # -------------------------------------------------------

        # Accident Detection

        # -------------------------------------------------------

        if len(window) == 100:

            df = pd.DataFrame(window)

            feats = extract_features_from_window(df)

            row = pd.DataFrame([feats])[feature_cols]

            scaled = scaler.transform(row)

            prob = float(clf.predict_proba(scaled)[0][1])



            if prob >= ACCIDENT_THRESHOLD:

                print(f"ðŸš¨ Accident Detected â€” P={prob:.3f}")

                event_type = "ACCIDENT"



                if not last_accident:

                    c = make_call("+919692197124")

                    s = send_sms(

                        "+919692197124",

                        "âš  Emergency Alert â€“ Possible Accident Detected\n"

                        "Location: http://maps.google.com/maps?q=20.3507,85.8063"

                    )

                    call_status = "CALLED" if c else "FAILED"

                    sms_status = "SENT" if s else "FAILED"

                    last_accident = True

                else:

                    call_status = "ALREADY_CALLED"

                    sms_status = "ALREADY_SENT"



            else:

                print(f"âœ… Normal â€” P={prob:.3f}")

                last_accident = False



        # -------------------------------------------------------

        # MQTT Publish to Dashboard

        # -------------------------------------------------------

        g_mag = (ax*ax + ay*ay + az*az) ** 0.5



        payload = {

            "speed": speed,

            "temperature": temp,

            "humidity": hum,

            "g": {"x": ax, "y": ay, "z": az},

            "g_magnitude": g_mag,

            "lat": lat,

            "lng": lon,

            "accident_prob": prob,

            "event_type": event_type,

            "call_status": call_status,

            "sms_status": sms_status,

            "ts": int(time.time() * 1000)

        }



        try:

            mqtt_client.publish(TOPIC, json.dumps(payload))

        except Exception as e:

            print("MQTT Error:", e)



        time.sleep(0.05)



    except KeyboardInterrupt:

        print("\nðŸ›‘ Stopped by user")

        break



    except Exception as e:

        print("Error:", e)

        time.sleep(0.1)

