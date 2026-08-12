# ============================================
# AquaForecast - Simulated Sensor Data (2-feature model)
# ============================================

import random
import time
import joblib

model = joblib.load("water_quality_model_2feat.pkl")

print("="*45)
print("  AquaForecast - Simulated Sensor Monitor")
print("="*45)

for i in range(5):
    ph        = round(random.uniform(4.0, 9.5), 2)
    turbidity = round(random.uniform(0.5, 6.0), 2)
    sample    = [[ph, turbidity]]
    result    = model.predict(sample)[0]
    status    = "SAFE" if result == 1 else "UNSAFE"

    print(f"\nReading {i+1}:")
    print(f"   pH = {ph}  |  Turbidity = {turbidity} NTU")
    print(f"   Status: {status}")
    time.sleep(2)

print("\nSimulation complete!")