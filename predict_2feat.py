# ============================================
# AquaForecast - Test Predictions (2-feature model)
# ============================================

import joblib

model = joblib.load("water_quality_model_2feat.pkl")

print("="*40)
print("  AquaForecast - Water Quality Check")
print("="*40)

# Test samples: [ph, turbidity]
sample1 = [[3.7, 2.9]]
sample2 = [[7.0, 3.0]]

result1 = model.predict(sample1)
result2 = model.predict(sample2)

print(f"\nSample 1 → {'SAFE' if result1[0]==1 else 'UNSAFE'}")
print(f"Sample 2 → {'SAFE' if result2[0]==1 else 'UNSAFE'}")
print("="*40)