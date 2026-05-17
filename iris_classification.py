import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib



print("Loading Dataset...\n")

df = pd.read_csv("iris.csv")

print("First 5 Rows of Dataset:\n")
print(df.head())


df = df.drop("Id", axis=1)



X = df.drop("Species", axis=1)
y = df["Species"]



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



print("\nTraining Model...\n")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)



y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:")
print(f"{accuracy * 100:.2f}%")



print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))



cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")

plt.show()



joblib.dump(model, "iris_model.pkl")

print("\nModel saved as iris_model.pkl")



sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\nCustom Prediction:")
print("Flower Species:", prediction[0])

print("\nProject Completed Successfully!")