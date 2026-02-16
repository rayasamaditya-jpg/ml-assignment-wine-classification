# Wine Quality Classification - ML Models Comparison
 
## 1. Problem Statement
 
The objective of this project is to build and compare multiple Machine Learning classification models to predict wine quality based on physicochemical properties. The goal is to evaluate different algorithms and identify the best-performing model using standard evaluation metrics.
 
---
 
## 2. Dataset Description
 
The dataset used is the Wine Quality Dataset.
 
Features include:
- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free sulfur dioxide
- Total sulfur dioxide
- Density
- pH
- Sulphates
- Alcohol
 
Target variable:
- Wine Quality (Binary classification)
 
The dataset was split into training and testing sets.
 
---
 
## 3. Models Used
 
The following models were trained and evaluated:
 
1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Naive Bayes
5. Random Forest (Ensemble)
6. XGBoost (Ensemble)
 
---
 
## 4. Evaluation Metrics
 
Each model was evaluated using:
 
- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- MCC (Matthews Correlation Coefficient)
 
---
 
## 5. Model Performance Comparison
 
| ML Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|----------|----------|------|-----------|--------|-----|------|
| Logistic Regression | 0.5575 | 0.571 | 0.648 | 0.378 | 0.478 | 0.152 |
| Decision Tree | 0.7425 | 0.737 | 0.736 | 0.808 | 0.771 | 0.481 |
| KNN | 0.5175 | 0.539 | 0.644 | 0.219 | 0.328 | 0.103 |
| Naive Bayes | 0.735 | 0.732 | 0.746 | 0.766 | 0.756 | 0.466 |
| Random Forest | 0.8025 | 0.799 | 0.800 | 0.841 | 0.820 | 0.602 |
| XGBoost | 0.795 | 0.792 | 0.795 | 0.832 | 0.813 | 0.587 |
 
---
 
## 6. Observations
 
- Random Forest achieved the highest accuracy and MCC score.
- XGBoost performed very closely to Random Forest.
- Decision Tree and Naive Bayes performed moderately well.
- Logistic Regression and KNN showed comparatively lower performance.
- Ensemble models provided better generalization.
 
---
 
## 7. Deployment
 
The application is deployed using Streamlit Community Cloud.
 
The app allows:
- Selecting different trained models
- Uploading test CSV files
- Viewing evaluation metrics
- Viewing confusion matrix
- Viewing classification report
- Downloading predictions
 
---
 
## 8. Conclusion
 
Ensemble methods such as Random Forest and XGBoost outperform individual models for the Wine Quality classification task.
