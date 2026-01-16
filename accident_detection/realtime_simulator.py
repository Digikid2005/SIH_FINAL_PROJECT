# realtime_simulator.py
import numpy as np
import pandas as pd
import time
import joblib
from collections import deque
from features import extract_features_from_window
import generate_data as genmod

# load model & scaler & feature list
clf = joblib.load('rf_accident_model.joblib')
scaler = joblib.load('scaler.joblib')
feature_cols = joblib.load('feature_columns.joblib')

SAMPLE_RATE_HZ = 50
WINDOW_SIZE = 100
STEP_SAMPLES = 10  # advance detection every 10 samples ~ 0.2 s

def simulate_stream(total_samples=5000):
    """Yield simulated samples similar to generate_data.gen_normal_sample"""
    # We will reuse the generator functions from generate_data module
    n = total_samples
    for i in range(n):
        # small chance of accident burst
        if np.random.rand() < 0.0008:
            # emit an accident segment
            seg = genmod.gen_accident_segment(np.random.randint(20, 120))
            for s in seg:
                yield s  # contains ax,ay,az,gx,gy,gz,temp,hum,speed,label
        else:
            vals = genmod.gen_normal_sample(i)
            yield tuple(list(vals) + [0])

def make_feature_row_from_window_dataframe(df_window):
    feat = extract_features_from_window(df_window)
    # return as dataframe row with consistent ordering
    row = pd.DataFrame([feat])
    # ensure columns present
    row = row[feature_cols]
    return row

def main():
    # rolling buffer
    cols = ['ax','ay','az','gx','gy','gz','temp','hum','speed','label']
    buffer = deque(maxlen=WINDOW_SIZE)
    sample_gen = simulate_stream(20000)
    # Fill initial buffer
    print("Warming buffer...")
    for _ in range(WINDOW_SIZE):
        s = next(sample_gen)
        buffer.append(dict(zip(cols, s)))
    last_pred_time = time.time()
    processed = 0
    for s in sample_gen:
        buffer.append(dict(zip(cols, s)))
        processed += 1
        if processed % STEP_SAMPLES != 0:
            continue
        # build dataframe from buffer
        dfw = pd.DataFrame(list(buffer))
        feat_row = make_feature_row_from_window_dataframe(dfw)
        Xsc = scaler.transform(feat_row)
        proba = clf.predict_proba(Xsc)[0,1]
        pred = int(proba > 0.5)
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        if pred == 1:
            print(f"[{ts}] ALERT: Accident detected! P(accident)={proba:.3f}")
        else:
            print(f"[{ts}] Normal driving. P(accident)={proba:.3f}")
        # simulate realtime pause (short)
        time.sleep(0.05)  # 50ms -> approx 20Hz for demo; increase to 1/SAMPLE_RATE in real use

if __name__ == '__main__':
    main()
