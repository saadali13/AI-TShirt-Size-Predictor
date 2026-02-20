import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# ------------------------------
# Load Dataset
# ------------------------------
data = pd.read_csv("data/tshirt_dataset.csv")

print("Dataset Shape:", data.shape)
print("\nSize Distribution:\n", data['Size'].value_counts())

# ------------------------------
# Features & Target
# ------------------------------
X = data[['Sleeve', 'Shoulder', 'Chest']]
y = data['Size']

# ------------------------------
# Encode Labels
# ------------------------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ------------------------------
# Train-Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ------------------------------
# Model Training
# ------------------------------
model = RandomForestClassifier(
    n_estimators=400,
    max_depth=15,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------------
# Evaluation
# ------------------------------
accuracy = model.score(X_test, y_test)
print(f"\nModel Accuracy: {accuracy:.4f}")

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ------------------------------
# Save Model
# ------------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/tshirt_model.pkl")
joblib.dump(le, "models/label_encoder.pkl")

print("\n✅ Model saved in /models folder")