# ------------------------------------------------------
# Travel Insurance Purchase Prediction (Single File Project)
# This script auto-creates the dataset + runs the full model
# ------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

# ------------------------------------------------------
# 1. CREATE DATASET AUTOMATICALLY (No CSV Needed)
# ------------------------------------------------------

data = """
Age,AnnualIncome,TravelFrequency,FamilyMembers,PreviousInsurance,Duration,Purchased
25,45000,2,3,0,5,0
31,60000,5,2,1,12,1
22,35000,1,4,0,3,0
45,80000,4,3,1,10,1
36,52000,2,2,0,7,1
29,48000,3,4,0,6,0
41,75000,5,3,1,14,1
27,40000,2,1,0,5,0
39,69000,4,3,1,11,1
50,90000,6,2,1,15,1
"""

with open("travel_insurance_temp.csv", "w") as f:
    f.write(data)

print("✔ Dataset created successfully inside the project!")

# ------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------

df = pd.read_csv("travel_insurance_temp.csv")
print("\nDataset Loaded:\n", df.head())

# ------------------------------------------------------
# 3. Basic Cleaning
# ------------------------------------------------------

df = df.drop_duplicates()
df = df.fillna(df.mean(numeric_only=True))

# ------------------------------------------------------
# 4. Split & Preprocessing
# ------------------------------------------------------

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ------------------------------------------------------
# 5. Train-Test Split
# ------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------
# 6. Model Training
# ------------------------------------------------------

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ------------------------------------------------------
# 7. Predictions & Evaluation
# ------------------------------------------------------

y_pred = model.predict(X_test)

print("\n✔ Accuracy:", accuracy_score(y_test, y_pred))
print("\n✔ Classification Report:\n", classification_report(y_test, y_pred))

# ------------------------------------------------------
# 8. Visualization
# ------------------------------------------------------

df["Purchased"].value_counts().plot(kind="bar")
plt.title("Insurance Purchase Distribution")
plt.xlabel("Purchased (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()
