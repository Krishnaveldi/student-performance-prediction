import pandas as pd
import numpy as np

# Reproducible random numbers
np.random.seed(42)

n = 200  # number of students

# Synthetic feature generation
hours_studied = np.random.randint(1, 11, n)
attendance = np.random.randint(50, 101, n)
previous_score = np.random.randint(30, 101, n)
sleep_hours = np.random.randint(4, 10, n)
extracurricular = np.random.choice(['Yes', 'No'], n)

# Pass/Fail rule
final_result = []
for i in range(n):
    score = (hours_studied[i] * 5 +
             attendance[i] * 0.3 +
             previous_score[i] * 0.4 +
             sleep_hours[i] * 2)
    if extracurricular[i] == 'Yes':
        score += 5
    final_result.append('Pass' if score >= 100 else 'Fail')

# Create and save
df = pd.DataFrame({
    'Hours_Studied': hours_studied,
    'Attendance(%)': attendance,
    'Previous_Score': previous_score,
    'Extracurricular': extracurricular,
    'Sleep_Hours': sleep_hours,
    'Final_Result': final_result
})

df.to_csv('student_performance.csv', index=False)
print("✅ Dataset (200 rows) created as student_performance.csv")
