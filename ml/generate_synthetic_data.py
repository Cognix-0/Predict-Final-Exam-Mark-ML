import os
import numpy as np
import pandas as pd

def generate_student_data(num_samples=1000, seed=42):
    """Generates synthetic student performance prediction dataset.
    
    The variables are modeled with realistic relationships to target variable
    Final_Exam_Score to make it suitable for Multiple Linear Regression.
    """
    np.random.seed(seed)
    
    # 1. Student_ID
    student_ids = [f"STU{str(i).zfill(4)}" for i in range(1, num_samples + 1)]
    
    # 2. Gender (Approx 50% Male, 50% Female)
    gender = np.random.choice(["Male", "Female"], size=num_samples, p=[0.49, 0.51])
    
    # 3. Study Hours per Week (Range 2 to 30, average around 15)
    study_hours = np.random.normal(loc=15, scale=5, size=num_samples)
    study_hours = np.clip(study_hours, 2, 30).round(1)
    
    # 4. Attendance Rate (Range 50% to 100%, average around 85%)
    attendance_rate = np.random.beta(a=5, b=1.5, size=num_samples) * 100
    attendance_rate = np.clip(attendance_rate, 50, 100).round(1)
    
    # 5. Past Exam Scores (Range 50 to 100, average around 75)
    past_exam_scores = np.random.normal(loc=75, scale=10, size=num_samples)
    past_exam_scores = np.clip(past_exam_scores, 50, 100).round(1)
    
    # 6. Parental Education Level
    parental_edu_choices = ["High School", "Bachelors", "Masters", "PhD"]
    parental_edu_probs = [0.35, 0.40, 0.18, 0.07]
    parental_education = np.random.choice(parental_edu_choices, size=num_samples, p=parental_edu_probs)
    
    # 7. Internet Access at Home (Yes / No)
    internet_access = np.random.choice(["Yes", "No"], size=num_samples, p=[0.85, 0.15])
    
    # 8. Extracurricular Activities (Yes / No)
    extracurriculars = np.random.choice(["Yes", "No"], size=num_samples, p=[0.45, 0.55])
    
    # 9. Final Exam Score (Dependent Variable)
    # Formulate a linear relationship with noise
    # Base is around 30. Study hours, attendance, and past scores increase it.
    # We add minor positive contributions for parental education and internet access
    edu_map = {"High School": 0, "Bachelors": 2, "Masters": 4, "PhD": 6}
    edu_contrib = np.array([edu_map[e] for e in parental_education])
    internet_contrib = np.where(internet_access == "Yes", 2, 0)
    extracurricular_contrib = np.where(extracurriculars == "Yes", 1, 0)
    
    # Linear equation:
    # Final_Exam_Score = 15 + 0.35 * Past_Exam_Scores + 0.25 * Attendance_Rate + 0.7 * Study_Hours + education + internet + extracurriculars + noise
    noise = np.random.normal(loc=0, scale=3, size=num_samples)
    
    final_score = (
        15 
        + 0.35 * past_exam_scores 
        + 0.25 * attendance_rate 
        + 0.7 * study_hours 
        + edu_contrib 
        + internet_contrib 
        + extracurricular_contrib 
        + noise
    )
    # Clip final scores to be within realistic bounds 50 to 100
    final_score = np.clip(final_score, 50, 100).round(1)
    
    # 10. Pass_Fail (Pass if Final_Exam_Score >= 60, else Fail)
    pass_fail = np.where(final_score >= 60.0, "Pass", "Fail")
    
    # Combine into DataFrame
    df = pd.DataFrame({
        "Student_ID": student_ids,
        "Gender": gender,
        "Study_Hours_per_Week": study_hours,
        "Attendance_Rate": attendance_rate,
        "Past_Exam_Scores": past_exam_scores,
        "Parental_Education_Level": parental_education,
        "Internet_Access_at_Home": internet_access,
        "Extracurricular_Activities": extracurriculars,
        "Final_Exam_Score": final_score,
        "Pass_Fail": pass_fail
    })
    
    return df

def main():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    file_path = os.path.join(data_dir, "student_performance_prediction.csv")
    if not os.path.exists(file_path):
        print(f"Dataset not found at {file_path}. Generating synthetic data...")
        df = generate_student_data(num_samples=1000)
        df.to_csv(file_path, index=False)
        print(f"Successfully generated 1000 synthetic records and saved to {file_path}")
    else:
        print(f"Dataset already exists at {file_path}. Skipping generation.")

if __name__ == "__main__":
    main()
