# 💳 Customer Transaction Prediction

## 📌 Project Overview
This project aims to predict whether a bank customer will make a future transaction using machine learning classification techniques. It uses an anonymized banking dataset containing 200 numerical features to identify patterns associated with future customer transactions.

The project includes data analysis, exploratory data analysis (EDA), data preprocessing, handling class imbalance, model training, evaluation, feature importance analysis, and cross-validation.

## 🎯 Objectives
- Analyze banking customer transaction data.
- Perform Exploratory Data Analysis (EDA).
- Understand target class imbalance.
- Examine distributions and relationships among numerical features.
- Preprocess and scale numerical data.
- Handle class imbalance using SMOTE.
- Train and compare multiple classification models.
- Evaluate models using appropriate classification metrics.
- Identify important features influencing predictions.

## 📊 Dataset
- **Dataset:** Santander Customer Transaction Prediction
- **Total Records:** 200,000
- **Features:** 200 anonymized numerical features
- **Target Variable:** `target`
- **Identifier:** `ID_code`

Target variable:
- `0` — No Transaction
- `1` — Will Transact

The dataset contains anonymized features (`var_0` to `var_199`), whose individual business meanings are unknown.

The dataset is not included in this repository because of its large file size (approximately 302 MB).

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- XGBoost
- Imbalanced-learn (SMOTE)
- Joblib
- Jupyter Notebook

## 🔄 Project Workflow
1. Data loading and inspection
2. Data quality checks (missing values and duplicates)
3. Exploratory Data Analysis with 12 analyses
4. Target distribution and class imbalance analysis
5. Feature distribution and statistical analysis
6. Correlation analysis
7. Outlier analysis using the IQR method
8. Train-test split
9. Feature scaling using StandardScaler
10. Handling class imbalance using SMOTE on training data
11. Training multiple classification models
12. Model evaluation and comparison
13. ROC and Precision-Recall curve analysis
14. Confusion matrix and classification report
15. Feature importance analysis using LightGBM
16. 5-fold Stratified Cross-Validation
17. Saving the trained model and scaler using Joblib

## 🤖 Models Evaluated
Five classification models were trained and compared:

- Logistic Regression
- LightGBM
- XGBoost
- Random Forest
- Gaussian Naive Bayes

## 📈 Model Performance

| Model | Accuracy | ROC-AUC | F1-Score | Average Precision |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7894 | **0.8584** | **0.4207** | **0.4976** |
| LightGBM | **0.8742** | 0.7794 | 0.3456 | 0.3075 |
| XGBoost | 0.8526 | 0.7380 | 0.3062 | 0.2535 |
| Random Forest | 0.7817 | 0.6778 | 0.2554 | 0.1798 |
| Naive Bayes | 0.8682 | 0.6064 | 0.1337 | 0.1455 |

Logistic Regression achieved the highest ROC-AUC, F1-Score, and Average Precision, while LightGBM achieved the highest accuracy.

## 🏆 Best Model — Logistic Regression
Logistic Regression was selected based on its ROC-AUC performance on the held-out test dataset.

- **Accuracy:** 78.94%
- **ROC-AUC:** 0.8584
- **F1-Score:** 0.4207
- **Average Precision:** 0.4976

### Classification Results for the Minority Class (Will Transact)
- Precision: 0.29
- Recall: 0.76
- F1-Score: 0.42

The model identifies a substantial proportion of future transactors, although its precision indicates that some predicted transactions are false positives.

## 🔍 Feature Importance
Feature importance analysis was performed using LightGBM.

The top 10 important features were:

1. `var_53`
2. `var_12`
3. `var_81`
4. `var_6`
5. `var_146`
6. `var_174`
7. `var_133`
8. `var_110`
9. `var_80`
10. `var_26`

The features are anonymized, so their individual business interpretations are not available. Feature importance was used to understand their relative contribution to the model.

## 💡 Key Insights
- Approximately 89.95% of customers belong to class 0, while 10.05% belong to class 1.
- The dataset has a significant class imbalance of approximately 8.95:1.
- Individual features have relatively weak correlation with the target, with the highest absolute Pearson correlation around 0.081.
- The distributions of individual features overlap substantially between the two target classes.
- Logistic Regression achieved the best ROC-AUC among the five evaluated models.
- Accuracy alone is not sufficient for evaluating performance on an imbalanced classification problem.
- SMOTE was used to address class imbalance during model training.

## ⚠️ Challenges Faced
- Handling severe class imbalance in the target variable.
- Working with 200 anonymized features without domain-specific interpretation.
- Analyzing overlapping feature distributions across target classes.
- Selecting suitable evaluation metrics for imbalanced classification.
- Comparing linear and tree-based classification models.
- Evaluating model performance and stability through cross-validation.

## 🔄 Cross-Validation
5-fold Stratified Cross-Validation was performed on the SMOTE-resampled training data for Logistic Regression.

- **Mean ROC-AUC:** 0.8789
- **Standard Deviation:** 0.0014

Since SMOTE was applied before cross-validation, this score may be optimistic due to potential data leakage between folds. Applying SMOTE within each cross-validation fold using an imbalanced-learn pipeline would provide a more rigorous evaluation.

## 🚀 Future Improvements
- Hyperparameter tuning using RandomizedSearchCV or Optuna.
- Apply SMOTE within cross-validation pipelines to prevent data leakage.
- Optimize classification thresholds based on precision-recall trade-offs.
- Explore feature selection techniques.
- Use SHAP for more detailed feature-level explanations.
- Experiment with model stacking and ensemble approaches.

## 🏁 Conclusion
This project demonstrates an end-to-end machine learning classification workflow for banking customer transaction prediction. Through exploratory analysis, data preprocessing, class imbalance handling, model training, and evaluation, Logistic Regression was identified as the strongest model based on ROC-AUC.

The project provided practical experience in working with imbalanced datasets, classification metrics, model evaluation, and feature importance analysis.

## 👩‍💻 Author
**Thodkar Vaishnavi **
