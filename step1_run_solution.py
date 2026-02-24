"""
PA0701 — Run an AI Solution
============================
AI-Based Predictive Maintenance System
Step 1: Set up environment, train model, deploy Flask API server,
        and connect to industrial machine data feed.

Install dependencies:
    pip install scikit-learn pandas numpy flask joblib
    (TensorFlow/Keras optional — sklearn used for portability)
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import threading
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "n_machines"       : 5,
    "n_samples"        : 5000,
    "test_split"       : 0.20,
    "random_state"     : 42,
    "model_path"       : "pm_artifacts/predictive_model.pkl",
    "scaler_path"      : "pm_artifacts/scaler.pkl",
    "data_log_path"    : "pm_artifacts/machine_data_log.csv",
    "flask_port"       : 5000,
    "failure_threshold": 0.65,    # probability threshold for maintenance alert
}

os.makedirs("pm_artifacts", exist_ok=True)
np.random.seed(CONFIG["random_state"])

# ─────────────────────────────────────────────────────────────
# 1A. SYNTHETIC MACHINE DATA GENERATOR
# ─────────────────────────────────────────────────────────────
def generate_machine_data(n_samples=5000):
    """
    Simulate industrial machine sensor readings.
    Features:
      - temperature_c    : Operating temperature (°C)
      - vibration_mm_s   : Vibration level (mm/s)
      - pressure_bar     : Hydraulic pressure (bar)
      - rpm              : Rotational speed (RPM)
      - current_amp      : Motor current draw (A)
      - runtime_hours    : Cumulative operating hours
      - oil_quality_pct  : Lubrication oil quality (%)
      - noise_db         : Acoustic noise level (dB)

    Labels (failure_in_24h):
      0 = Normal operation
      1 = Failure likely within 24 hours
    """
    print("[Data Generator] Creating synthetic machine sensor dataset...")

    # Normal operating conditions
    data = {
        "machine_id"     : np.random.randint(1, CONFIG["n_machines"] + 1, n_samples),
        "temperature_c"  : np.random.normal(75, 10, n_samples),
        "vibration_mm_s" : np.random.exponential(2.5, n_samples),
        "pressure_bar"   : np.random.normal(120, 15, n_samples),
        "rpm"            : np.random.normal(1500, 100, n_samples),
        "current_amp"    : np.random.normal(22, 3, n_samples),
        "runtime_hours"  : np.random.uniform(0, 8760, n_samples),
        "oil_quality_pct": np.random.uniform(40, 100, n_samples),
        "noise_db"       : np.random.normal(65, 8, n_samples),
    }

    df = pd.DataFrame(data)

    # Inject failure signatures into ~20% of records
    failure_mask = np.zeros(n_samples, dtype=int)
    fail_idx = np.random.choice(n_samples, size=int(n_samples * 0.20), replace=False)

    df.loc[fail_idx, "temperature_c"]   += np.random.uniform(25, 60, len(fail_idx))
    df.loc[fail_idx, "vibration_mm_s"]  += np.random.uniform(8, 20, len(fail_idx))
    df.loc[fail_idx, "pressure_bar"]    -= np.random.uniform(20, 50, len(fail_idx))
    df.loc[fail_idx, "current_amp"]     += np.random.uniform(5, 15, len(fail_idx))
    df.loc[fail_idx, "oil_quality_pct"] -= np.random.uniform(20, 40, len(fail_idx))
    df.loc[fail_idx, "noise_db"]        += np.random.uniform(10, 25, len(fail_idx))
    failure_mask[fail_idx] = 1

    df["failure_in_24h"] = failure_mask
    df["timestamp"] = [
        (datetime.now() - timedelta(hours=n_samples - i)).isoformat()
        for i in range(n_samples)
    ]

    df.to_csv(CONFIG["data_log_path"], index=False)
    print(f"  ✓ {n_samples:,} records saved → {CONFIG['data_log_path']}")
    print(f"  ✓ Failure rate: {failure_mask.mean()*100:.1f}%")
    return df

# ─────────────────────────────────────────────────────────────
# 1B. TRAIN PREDICTIVE MAINTENANCE MODEL
# ─────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "temperature_c", "vibration_mm_s", "pressure_bar",
    "rpm", "current_amp", "runtime_hours", "oil_quality_pct", "noise_db"
]

def train_model(df):
    print("\n[Model Training] Training predictive maintenance models...")
    X = df[FEATURE_COLS]
    y = df["failure_in_24h"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG["test_split"],
        random_state=CONFIG["random_state"], stratify=y
    )

    models = {
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.08,
                                               max_depth=4, random_state=42))
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
        ]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=42))
        ]),
    }

    best_model, best_acc, best_name = None, 0, ""
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"  [{name}] Test Accuracy: {acc:.4f}")
        if acc > best_acc:
            best_acc, best_model, best_name = acc, model, name

    print(f"\n  ✓ Best model: {best_name} (accuracy={best_acc:.4f})")
    print(classification_report(y_test, best_model.predict(X_test),
                                target_names=["Normal", "Failure Risk"]))

    joblib.dump(best_model, CONFIG["model_path"])
    print(f"  ✓ Model saved → {CONFIG['model_path']}")
    return best_model

# ─────────────────────────────────────────────────────────────
# 1C. LIVE DATA FEED SIMULATOR
# ─────────────────────────────────────────────────────────────
class MachineDataFeed:
    """
    Simulates a real-time industrial IoT data feed.
    In production: replace with OPC-UA / MQTT / REST poller.
    """
    def __init__(self):
        self.machine_states = {i: "normal" for i in range(1, CONFIG["n_machines"] + 1)}

    def get_reading(self, machine_id: int) -> dict:
        """Return a simulated live sensor reading for a machine."""
        base = {
            "machine_id"     : machine_id,
            "temperature_c"  : round(np.random.normal(75, 10), 2),
            "vibration_mm_s" : round(abs(np.random.exponential(2.5)), 2),
            "pressure_bar"   : round(np.random.normal(120, 15), 2),
            "rpm"            : round(np.random.normal(1500, 100), 1),
            "current_amp"    : round(np.random.normal(22, 3), 2),
            "runtime_hours"  : round(np.random.uniform(100, 8760), 1),
            "oil_quality_pct": round(np.random.uniform(50, 100), 1),
            "noise_db"       : round(np.random.normal(65, 8), 1),
            "timestamp"      : datetime.now().isoformat(),
        }
        # Inject degradation for machine 3 (demo)
        if machine_id == 3:
            base["temperature_c"]   += 45
            base["vibration_mm_s"]  += 15
            base["oil_quality_pct"] -= 35
        return base

FEED = MachineDataFeed()

# ─────────────────────────────────────────────────────────────
# 1D. FLASK API SERVER
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
MODEL = None  # loaded at startup

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "timestamp": datetime.now().isoformat()})

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "machine_id": 3, "features": { "temperature_c": 120, ... } }
    Returns: { "machine_id": 3, "failure_probability": 0.87,
               "alert": true, "recommendation": "...", "timestamp": "..." }
    """
    data = request.get_json(force=True)
    machine_id = data.get("machine_id", 0)
    features   = data.get("features", {})

    # Build feature vector
    row = [features.get(col, 0.0) for col in FEATURE_COLS]
    X   = pd.DataFrame([row], columns=FEATURE_COLS)

    prob  = MODEL.predict_proba(X)[0][1]
    alert = prob >= CONFIG["failure_threshold"]

    if prob >= 0.80:
        rec = "CRITICAL: Schedule immediate maintenance. Take machine offline."
    elif prob >= 0.65:
        rec = "WARNING: Maintenance required within 24 hours. Monitor closely."
    elif prob >= 0.40:
        rec = "CAUTION: Elevated risk. Inspect lubrication and vibration dampers."
    else:
        rec = "NORMAL: No action required. Continue standard monitoring."

    return jsonify({
        "machine_id"          : machine_id,
        "failure_probability" : round(float(prob), 4),
        "alert"               : alert,
        "recommendation"      : rec,
        "timestamp"           : datetime.now().isoformat(),
    })

@app.route("/live_feed/<int:machine_id>", methods=["GET"])
def live_feed(machine_id):
    """GET /live_feed/3 — returns live sensor reading + prediction for a machine."""
    reading = FEED.get_reading(machine_id)
    row     = [reading.get(col, 0.0) for col in FEATURE_COLS]
    X       = pd.DataFrame([row], columns=FEATURE_COLS)
    prob    = MODEL.predict_proba(X)[0][1]
    reading["failure_probability"] = round(float(prob), 4)
    reading["alert"]               = prob >= CONFIG["failure_threshold"]
    return jsonify(reading)

@app.route("/fleet_status", methods=["GET"])
def fleet_status():
    """GET /fleet_status — summary for all machines."""
    status = []
    for mid in range(1, CONFIG["n_machines"] + 1):
        reading = FEED.get_reading(mid)
        row     = [reading.get(col, 0.0) for col in FEATURE_COLS]
        X       = pd.DataFrame([row], columns=FEATURE_COLS)
        prob    = float(MODEL.predict_proba(X)[0][1])
        status.append({
            "machine_id"          : mid,
            "failure_probability" : round(prob, 4),
            "alert"               : prob >= CONFIG["failure_threshold"],
            "temperature_c"       : reading["temperature_c"],
            "vibration_mm_s"      : reading["vibration_mm_s"],
        })
    return jsonify({"fleet": status, "timestamp": datetime.now().isoformat()})

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    global MODEL
    print("=" * 65)
    print("  PA0701 — Predictive Maintenance AI  |  Step 1: Run Solution")
    print("=" * 65)

    # Generate data
    df = generate_machine_data(CONFIG["n_samples"])

    # Train model (or load if exists)
    if os.path.exists(CONFIG["model_path"]):
        MODEL = joblib.load(CONFIG["model_path"])
        print(f"\n[Model] Loaded existing model from {CONFIG['model_path']}")
    else:
        MODEL = train_model(df)

    # Demo: call the fleet status endpoint programmatically
    print("\n[Live Demo] Simulating fleet status (without HTTP)...")
    for mid in range(1, CONFIG["n_machines"] + 1):
        reading = FEED.get_reading(mid)
        row     = [reading.get(col, 0.0) for col in FEATURE_COLS]
        X       = pd.DataFrame([row], columns=FEATURE_COLS)
        prob    = float(MODEL.predict_proba(X)[0][1])
        alert   = "⚠️  ALERT" if prob >= CONFIG["failure_threshold"] else "   OK   "
        print(f"  Machine {mid}:  Failure prob = {prob:.3f}  {alert}  "
              f"Temp={reading['temperature_c']:.1f}°C  Vib={reading['vibration_mm_s']:.1f} mm/s")

    print(f"\n[Flask Server] Starting on port {CONFIG['flask_port']}...")
    print("  Endpoints:")
    print(f"    GET  http://localhost:{CONFIG['flask_port']}/health")
    print(f"    POST http://localhost:{CONFIG['flask_port']}/predict")
    print(f"    GET  http://localhost:{CONFIG['flask_port']}/live_feed/<machine_id>")
    print(f"    GET  http://localhost:{CONFIG['flask_port']}/fleet_status")
    print("\n  Press Ctrl+C to stop.\n")
    app.run(host="0.0.0.0", port=CONFIG["flask_port"], debug=False)

if __name__ == "__main__":
    main()
