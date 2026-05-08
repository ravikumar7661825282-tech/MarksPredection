import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
df = pd.read_csv("student_score.cv")
print(df.head())
X=df[[
        "hours_studied",
    "sleep_hours",
    "attendance",
    "previous_score"
]]
y = df["exam_score"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Predicted Scores:")
print(predictions)
r2 = r2_score(y_test, predictions)

print("R2 Score:", r2)
new_data = [[6, 7, 90, 85]]

# Predict score
new_prediction = model.predict(new_data)

print("Predicted Exam Score:")
print(new_prediction[0])