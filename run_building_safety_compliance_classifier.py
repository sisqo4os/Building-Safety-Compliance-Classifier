#!/usr/bin/env python3
# =========================================================
# Model 1003: Building Safety Compliance Classifier
# Domain : Real Estate & Construction
# File   : building_safety_compliance_classifier.onnx
# Output : safety_score
# =========================================================
# Classifies whether a building meets minimum safety compliance standards from inspection signals.
#
# Input features (shape [1, 5]):
#   [0] fire_system_compliance         — Fire safety system status 0–1
#   [1] structural_integrity           — Structural condition 0–1
#   [2] electrical_safety              — Electrical system compliance 0–1
#   [3] accessibility_compliance       — ADA/accessibility compliance 0–1
#   [4] inspection_overdue             — Overdue inspection 0 or 1
#
# Score < 0.5 → COMPLIANT ✅
# Score ≥ 0.5 → NON-COMPLIANT ⚠️
#
# Run : py run_building_safety_compliance_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "building_safety_compliance_classifier.onnx")

print(f"\nLoading building_safety_compliance_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "NON-COMPLIANT ⚠️" if score >= 0.5 else "COMPLIANT ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Building Safety Compliance Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Fully compliant modern building", "values": [1.0, 1.0, 1.0, 1.0, 0.0], "expected": "COMPLIANT"},
    {"label": "Old non-compliant", "values": [0.3, 0.4, 0.3, 0.2, 1.0], "expected": "NON-COMPLIANT"},
    {"label": "Partially compliant", "values": [0.7, 0.8, 0.6, 0.5, 0.0], "expected": "COMPLIANT"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: fire_system_compliance, structural_integrity, electrical_safety, accessibility_compliance, inspection_overdue\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
