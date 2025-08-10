import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load your corrected dataset
df = pd.read_csv('batch-1.csv')

# Split into features and labels
X = df.drop(columns=['disease', 'tests'])
y = df['disease']

# Simple train-test split (no stratify, because some diseases may have only 1 row)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the RandomForestClassifier
model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Save model
with open('disease_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as 'disease_model.pkl'")
