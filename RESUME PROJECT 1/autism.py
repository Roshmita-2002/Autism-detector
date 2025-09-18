import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle

# Create a small synthetic dataset
data = {
    "age": [5, 8, 10, 12, 7, 6, 15, 14, 18, 20,
            5, 9, 11, 16, 21, 6, 13, 19, 8, 17,
            10, 12, 14, 15, 7, 18, 19, 20, 11, 22,
            8, 9, 13, 16, 6, 5, 12, 14, 18, 21,
            7, 15, 20, 22, 9, 11, 10, 17, 19, 13],
    "social_score": [2, 3, 1, 2, 3, 2, 1, 1, 2, 3,
                     2, 3, 1, 2, 3, 2, 1, 1, 2, 3,
                     2, 3, 1, 2, 3, 2, 1, 1, 2, 3,
                     2, 3, 1, 2, 3, 2, 1, 1, 2, 3,
                     2, 3, 1, 2, 3, 2, 1, 1, 2, 3],
    "communication_score": [1, 2, 1, 2, 2, 1, 1, 2, 1, 2,
                             1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
                             1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
                             1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
                             1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
    "autism": [1, 0, 1, 0, 0, 1, 1, 0, 0, 0,
               1, 0, 1, 0, 0, 1, 1, 0, 0, 0,
               1, 0, 1, 0, 0, 1, 1, 0, 0, 0,
               1, 0, 1, 0, 0, 1, 1, 0, 0, 0,
               1, 0, 1, 0, 0, 1, 1, 0, 0, 0]  # 1=Autistic, 0=Not Autistic
}

df = pd.DataFrame(data)

X = df.drop("autism", axis=1)
y = df["autism"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save the model
with open("autism_model.pkl", "wb") as f:
    pickle.dump(model, f)
