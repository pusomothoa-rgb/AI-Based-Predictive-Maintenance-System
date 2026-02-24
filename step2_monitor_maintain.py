"""
PA0702 — Monitor and Maintain the System
==========================================
Tracks prediction accuracy, machine downtime, maintenance schedules,
data drift, and model health. Runs continuous background monitoring.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from collections import deque

CONFIG = {
    "model_path"      : "pm_artifacts/predictive_model.pkl",
    "data_log_path"   : "pm_artifacts/machine_data_log.csv",
    "monitor_log"     : "pm_artifacts/monitoring_log.json",
    "alert_threshold" : 0.65,
    "drift_threshold" : 0.10,   # 10% mean shift triggers retraining flag
    "accuracy_target" : 0.88,
    "n_machines"      : 5,
}

FEATURE_COLS = [
    "temperature_c", "vibration_mm_s", "pressure_bar",
    "rpm", "current_amp", "runtime_hours", "oil_quality_pct", "noise_db"
]

# ─────────────────────────────────────────────────────────────
# 1. PREDICTION ACCURACY TRACKER
# ─────────────────────────────────────────────────────────────
def track_prediction_accuracy(model, df):
    """Compare model predictions against ground truth labels."""
    print("\n[Monitor 1] Prediction Accuracy")
    print("─" * 55)

    X = df[FEATURE_COLS]
    y = df["failure_in_24h"]

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    acc  = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec  = recall_score(y, y_pred, zero_division=0)
    f1   = f1_score(y, y_pred, zero_division=0)
    cm   = confusion_matrix(y, y_pred)

    tn, fp, fn, tp = cm.ravel()
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    miss_rate        = fn / (fn + tp) if (fn + tp) > 0 else 0

    status = "✅ PASS" if acc >= CONFIG["accuracy_target"] else "❌ BELOW TARGET"

    metrics = {
        "accuracy"        : round(acc, 4),
        "precision"       : round(prec, 4),
        "recall"          : round(rec, 4),
        "f1_score"        : round(f1, 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "miss_rate"       : round(miss_rate, 4),
        "status"          : status,
    }

    print(f"  Accuracy          : {acc:.4f}   {status}")
    print(f"  Precision         : {prec:.4f}")
    print(f"  Recall            : {rec:.4f}")
    print(f"  F1-Score          : {f1:.4f}")
    print(f"  False Alarm Rate  : {false_alarm_rate:.4f}")
    print(f"  Miss Rate         : {miss_rate:.4f}")
    print(f"  Confusion Matrix  : TN={tn} | FP={fp} | FN={fn} | TP={tp}")
    return metrics

# ─────────────────────────────────────────────────────────────
# 2. MAINTENANCE SCHEDULE TRACKER
# ─────────────────────────────────────────────────────────────
def track_maintenance_schedule(model, df):
    """Generate per-machine maintenance schedule based on predictions."""
    print("\n[Monitor 2] Maintenance Schedule")
    print("─" * 55)

    schedule = []
    for mid in range(1, CONFIG["n_machines"] + 1):
        machine_df = df[df["machine_id"] == mid].tail(100)
        if machine_df.empty:
            continue
        X    = machine_df[FEATURE_COLS]
        prob = model.predict_proba(X)[:, 1].mean()

        if prob >= 0.80:
            priority = "CRITICAL"
            action   = "Immediate shutdown + full inspection"
            due      = "Now"
        elif prob >= 0.65:
            priority = "HIGH"
            action   = "Schedule maintenance within 24 hours"
            due      = "< 24 h"
        elif prob >= 0.40:
            priority = "MEDIUM"
            action   = "Inspect bearings and lubrication this week"
            due      = "< 7 days"
        else:
            priority = "LOW"
            action   = "Continue standard monthly schedule"
            due      = "Monthly"

        entry = {
            "machine_id"       : mid,
            "avg_failure_prob" : round(float(prob), 4),
            "priority"         : priority,
            "action"           : action,
            "due"              : due,
        }
        schedule.append(entry)
        flag = "⚠️ " if prob >= CONFIG["alert_threshold"] else "   "
        print(f"  {flag}Machine {mid}: [{priority:8s}]  Prob={prob:.3f}  Due={due}")

    return schedule

# ─────────────────────────────────────────────────────────────
# 3. MACHINE DOWNTIME ESTIMATOR
# ─────────────────────────────────────────────────────────────
def estimate_downtime(schedule):
    """Estimate avoided downtime and cost savings from predictive maintenance."""
    print("\n[Monitor 3] Machine Downtime & Cost Analysis")
    print("─" * 55)

    # Industry benchmarks (simplified)
    UNPLANNED_DOWNTIME_HOURS = 72     # avg unplanned failure downtime
    COST_PER_HOUR_USD        = 5000   # production cost per downtime hour
    PLANNED_MAINT_HOURS      = 8      # planned maintenance window
    PLANNED_MAINT_COST       = 2500   # planned maintenance cost

    high_risk = [m for m in schedule if m["priority"] in ["CRITICAL", "HIGH"]]
    avoided   = len(high_risk)

    savings = avoided * (
        UNPLANNED_DOWNTIME_HOURS * COST_PER_HOUR_USD - PLANNED_MAINT_COST
    )

    print(f"  High-risk machines detected : {avoided}")
    print(f"  Avoided unplanned downtime  : {avoided * UNPLANNED_DOWNTIME_HOURS:,} hours")
    print(f"  Estimated cost savings      : ${savings:,.0f}")
    print(f"  Planned maintenance cost    : ${avoided * PLANNED_MAINT_COST:,.0f}")
    print(f"  Net benefit                 : ${savings - avoided*PLANNED_MAINT_COST:,.0f}")

    return {
        "high_risk_machines"    : avoided,
        "avoided_downtime_hours": avoided * UNPLANNED_DOWNTIME_HOURS,
        "cost_savings_usd"      : savings,
    }

# ─────────────────────────────────────────────────────────────
# 4. DATA DRIFT DETECTION
# ─────────────────────────────────────────────────────────────
def detect_data_drift(df):
    """Compare recent data distribution vs historical baseline."""
    print("\n[Monitor 4] Data Drift Detection")
    print("─" * 55)

    half  = len(df) // 2
    hist  = df.iloc[:half][FEATURE_COLS]
    recent= df.iloc[half:][FEATURE_COLS]

    drift_report = {}
    drift_detected = False

    for col in FEATURE_COLS:
        hist_mean   = hist[col].mean()
        recent_mean = recent[col].mean()
        shift       = abs(recent_mean - hist_mean) / (abs(hist_mean) + 1e-9)

        drifted = shift > CONFIG["drift_threshold"]
        if drifted:
            drift_detected = True
        drift_report[col] = {
            "historical_mean": round(hist_mean, 3),
            "recent_mean"    : round(recent_mean, 3),
            "relative_shift" : round(shift, 4),
            "drifted"        : drifted,
        }
        flag = "⚠️  DRIFT" if drifted else "  stable"
        print(f"  {col:20s}: hist={hist_mean:.2f}  recent={recent_mean:.2f}  "
              f"shift={shift*100:.1f}%  {flag}")

    recommendation = "Retrain model with recent data" if drift_detected else "No retraining needed"
    print(f"\n  Overall drift: {'DETECTED ⚠️' if drift_detected else 'None ✅'}")
    print(f"  Recommendation: {recommendation}")
    return drift_report, drift_detected

# ─────────────────────────────────────────────────────────────
# 5. SYSTEM HEALTH CHECK
# ─────────────────────────────────────────────────────────────
def system_health_check(accuracy_metrics):
    print("\n[Monitor 5] System Health Checks")
    print("─" * 55)

    checks = {
        "Model file present"   : os.path.exists(CONFIG["model_path"]),
        "Data log present"     : os.path.exists(CONFIG["data_log_path"]),
        "Accuracy target met"  : accuracy_metrics["accuracy"] >= CONFIG["accuracy_target"],
        "Precision acceptable" : accuracy_metrics["precision"] >= 0.80,
        "Recall acceptable"    : accuracy_metrics["recall"] >= 0.80,
        "False alarm rate low" : accuracy_metrics["false_alarm_rate"] <= 0.10,
    }

    passed = sum(checks.values())
    health = "HEALTHY" if passed == len(checks) else ("WARNING" if passed >= len(checks) - 1 else "CRITICAL")

    for check, ok in checks.items():
        print(f"  {'✅' if ok else '❌'}  {check}")
    print(f"\n  Overall Health: [{health}] ({passed}/{len(checks)} checks passed)")
    return checks, health

# ─────────────────────────────────────────────────────────────
# 6. SAVE MONITORING REPORT
# ─────────────────────────────────────────────────────────────
def save_monitoring_report(accuracy, schedule, downtime, drift, health):
    report = {
        "generated_at"        : datetime.now().isoformat(),
        "accuracy_metrics"    : accuracy,
        "maintenance_schedule": schedule,
        "downtime_analysis"   : downtime,
        "data_drift"          : {k: v for k, v in drift.items()},
        "health_status"       : health,
    }
    with open(CONFIG["monitor_log"], "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  ✓ Monitoring report saved → {CONFIG['monitor_log']}")
    return report

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  PA0702 — Monitor and Maintain the Predictive Maintenance System")
    print("=" * 65)

    # Load model and data
    if not os.path.exists(CONFIG["model_path"]):
        print("ERROR: No model found. Run step1_run_solution.py first.")
        return
    model = joblib.load(CONFIG["model_path"])
    df    = pd.read_csv(CONFIG["data_log_path"])
    print(f"  Loaded model and {len(df):,} machine records.")

    # Run all monitoring modules
    accuracy  = track_prediction_accuracy(model, df)
    schedule  = track_maintenance_schedule(model, df)
    downtime  = estimate_downtime(schedule)
    drift_rpt, drift_flag = detect_data_drift(df)
    checks, health = system_health_check(accuracy)

    # Save report
    save_monitoring_report(accuracy, schedule, downtime, drift_rpt, health)

    print("\n" + "=" * 65)
    print("  MONITORING COMPLETE")
    print(f"  System Health  : {health}")
    print(f"  Model Accuracy : {accuracy['accuracy']:.4f}")
    print(f"  Drift Detected : {'Yes — retrain recommended' if drift_flag else 'No'}")
    print("=" * 65)

if __name__ == "__main__":
    main()
