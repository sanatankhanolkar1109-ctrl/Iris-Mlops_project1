from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
X, y = load_iris(return_X_y=True)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LogisticRegression(max_iter=200)  # safer convergence
model.fit(X_scaled, y)

# Save model and scaler
joblib.dump(model, "iris_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved using joblib!")