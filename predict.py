
import pandas as pd
import joblib

# Load saved model
model = joblib.load("model.pkl")

# Get input from user
print("Diabetes Progression Prediction")
print("--------------------------------")

age = float(input("Enter age feature: "))
sex = float(input("Enter sex feature: "))
bmi = float(input("Enter bmi feature: "))
bp = float(input("Enter bp feature: "))
s1 = float(input("Enter s1 feature: "))
s2 = float(input("Enter s2 feature: "))
s3 = float(input("Enter s3 feature: "))
s4 = float(input("Enter s4 feature: "))
s5 = float(input("Enter s5 feature: "))
s6 = float(input("Enter s6 feature: "))

# Create input DataFrame
input_data = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "bmi": bmi,
    "bp": bp,
    "s1": s1,
    "s2": s2,
    "s3": s3,
    "s4": s4,
    "s5": s5,
    "s6": s6
}])

# Prediction
prediction = model.predict(input_data)

print("\nPredicted Diabetes Progression:", round(prediction[0], 2))
