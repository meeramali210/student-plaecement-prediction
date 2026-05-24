# ============================================
# STUDENT PLACEMENT PREDICTION SYSTEM
# ============================================

# Install libraries:
# pip install pandas numpy matplotlib scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ============================================
# LOAD DATASET
# ============================================

data = pd.read_csv("placement_data.csv")

print("\n===== STUDENT DATASET =====\n")
print(data)

# ============================================
# FEATURES AND TARGET
# ============================================

X = data[["CGPA", "Aptitude", "Communication", "Internship"]]
y = data["Placement"]

# ============================================
# SPLIT DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# CREATE MODEL
# ============================================

model = LogisticRegression()

# ============================================
# TRAIN MODEL
# ============================================

model.fit(X_train, y_train)

# ============================================
# PREDICTION
# ============================================

prediction = model.predict(X_test)

print("\n===== PREDICTED RESULTS =====")
print(prediction)

# ============================================
# ACCURACY
# ============================================

accuracy = accuracy_score(y_test, prediction)

print("\n===== MODEL ACCURACY =====")
print(accuracy * 100)

# ============================================
# USER INPUT
# ============================================

print("\n===== ENTER STUDENT DETAILS =====")

cgpa = float(input("Enter CGPA: "))
aptitude = float(input("Enter Aptitude Score: "))
communication = float(input("Enter Communication Score: "))
internship = int(input("Internship Completed? (1=Yes, 0=No): "))

new_student = np.array([[cgpa, aptitude, communication, internship]])

result = model.predict(new_student)

print("\nPlacement Prediction =", result[0])

# ============================================
# GRAPH
# ============================================

plt.scatter(data["CGPA"], data["Aptitude"])

plt.xlabel("CGPA")
plt.ylabel("Aptitude Score")
plt.title("CGPA vs Aptitude Score")

plt.show()