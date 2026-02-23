# Student Performance Predictor (ML)

## Overview
A machine learning project that predicts student final exam scores using Linear Regression,
built with Python, Pandas, Scikit-learn, and Matplotlib.

The model is trained on the **Student Scores dataset** (2,000 students, 17 features) from Kaggle.
Features include study hours, absence days, extracurricular activities, part-time job status,
gender, and career aspiration. The target variable is the student's **average score** computed
across seven subjects: Math, History, Physics, Chemistry, Biology, English, and Geography.

## Technologies Used
- Python 3.x
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Features
- Full EDA with correlation analysis and statistical summaries
- Automated data preprocessing & encoding (LabelEncoder for categorical columns)
- Linear Regression model with full performance metrics
- 4 visualizations saved automatically to `/screenshots`:
  - Correlation Heatmap
  - Actual vs Predicted Scatter Plot
  - Score Distribution by Subject
  - Feature Importance Bar Chart (model coefficients)

## Project Structure
```
Student-Performance-Predictor/
│
├── data/
│   └── student-scores.csv      ← Dataset
├── screenshots/                ← Auto-generated plots
│   ├── 1_correlation_heatmap.png
│   ├── 2_actual_vs_predicted.png
│   ├── 3_score_distribution.png
│   └── 4_feature_importance.png
├── main.py                     ← Full ML pipeline (run this)
├── notebook.ipynb              ← Jupyter Notebook version
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/Pal-Priyanka/Student-Performance-Predictor.git
   cd Student-Performance-Predictor
   ```

2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the pipeline:
   ```bash
   python main.py
   ```

4. (Optional) Open the notebook:
   ```bash
   jupyter notebook notebook.ipynb
   ```

## Results

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **R² Score** | 0.2809 | 28% of score variance explained by non-score features |
| **MAE** | 4.4806 | Avg prediction error of ~4.5 score points |
| **RMSE** | 5.5573 | Root mean squared error of ~5.6 score points |

> _Exact values are printed to console when `main.py` is executed. Screenshots are saved in `/screenshots`._

## Sample Visualizations

| Correlation Heatmap | Actual vs Predicted |
|---|---|
| ![heatmap](screenshots/1_correlation_heatmap.png) | ![scatter](screenshots/2_actual_vs_predicted.png) |

| Score Distribution | Feature Importance |
|---|---|
| ![dist](screenshots/3_score_distribution.png) | ![feat](screenshots/4_feature_importance.png) |

## Future Improvements
- Try Ridge / Lasso Regression with cross-validation
- Add a Streamlit web deployment
- Experiment with polynomial features for non-linear relationships
- Include deep learning models (e.g., a simple MLP with PyTorch)
- Hyperparameter tuning with GridSearchCV

## License
MIT License — free to use and modify.
