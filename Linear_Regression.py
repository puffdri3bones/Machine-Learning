import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 
hours_studied = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
exam_scores = np.array([50, 60, 70, 75, 85, 90, 95, 100, 110, 120])

model = LinearRegression()
model.fit(hours_studied, exam_scores)

new_hours = np.array([11, 12, 13]).reshape(-1, 1)
predicted_scores = model.predict(new_hours)

print("Coeeficient (slope): ", model.coef_[0])
print("Model Intercept: ", model.intercept_)

plt.scatter(hours_studied, exam_scores, label = "Data Points")

plt.plot(hours_studied, model.predict(hours_studied), color = "red", label = "Regresssion Line")

plt.scatter(new_hours, predicted_scores, color = "green", label = "Predictions")

plt.xlabel("Hours Studied")

plt.ylabel("Exam Score")

plt.legend()

plt.show()