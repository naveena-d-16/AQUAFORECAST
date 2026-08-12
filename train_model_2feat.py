# ============================================
# AquaForecast - Train ML Model (pH + Turbidity only)
# Matches the actual live sensors on the ESP32 node.
# ============================================

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
import joblib
import matplotlib.pyplot as plt

print("Loading dataset...")
df = pd.read_csv("water_potability.csv")

# Only keep the two features we actually measure live
X = df[["ph", "Turbidity"]]
y = df["Potability"]

# Fill missing pH values with the column mean (Turbidity has no NaNs)
imputer = SimpleImputer(strategy="mean")
X_filled = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_filled, y, test_size=0.2, random_state=42
)

print("Training Random Forest model (2 features)...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=["Unsafe", "Safe"]))

joblib.dump(model, "water_quality_model_2feat.pkl")
print("Model saved as water_quality_model_2feat.pkl")

importances = model.feature_importances_
plt.figure(figsize=(6, 4))
plt.barh(X.columns, importances, color="steelblue")
plt.xlabel("Importance Score")
plt.title("Feature Importance - AquaForecast (2-feature model)")
plt.tight_layout()
plt.savefig("feature_importance_2feat.png")
print("Chart saved!")