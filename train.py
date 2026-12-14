"""Train a model that predicts whether it will rain tomorrow. Usage: python train.py Kurukshetra"""
import sys

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from weather import features, find_city, history

city = find_city(" ".join(sys.argv[1:]) or "Delhi")
df = history(city).dropna().reset_index(drop=True)
X = features(df).iloc[:-1]
y = (df["precipitation_sum"].shift(-1).iloc[:-1] >= 1).astype(int)

cut = int(len(X) * 0.8)  # split by time so the model never sees the future
model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42)
model.fit(X.iloc[:cut], y.iloc[:cut])
pred = model.predict(X.iloc[cut:])
baseline = (X["precipitation_sum"].iloc[cut:] >= 1).astype(int)  # "tomorrow is like today"

for name, p in [("Random forest", pred), ("Baseline", baseline)]:
    print(f"{name}: accuracy {accuracy_score(y.iloc[cut:], p):.3f}, F1 {f1_score(y.iloc[cut:], p):.3f}")

joblib.dump({"model": model, "city": city["name"]}, "model.joblib")
print("Saved model.joblib")
