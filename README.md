# CMP6202
Predicting Student Dropout with Machine Learning

CMP6202 Artificial Intelligence and Machine Learning Project (2026–2027) Raashid Noor, 23154558

About the project

This project predicts whether a university student will drop out, stay enrolled or graduate, using information available by the end of their first year. I wrote it with a student success team in mind, so a model like this could give advisers an early warning list of students who might need support.

I compared four tuned algorithms (Logistic Regression, Random Forest, Gradient Boosting and an RBF-kernel SVM) against a baseline that always predicts "Graduate". My main metric was macro F1, because the classes are imbalanced, and I compared the models with 5-fold stratified cross-validation on the training set.

The dataset

I used the Predict Students' Dropout and Academic Success dataset from the UCI Machine Learning Repository (Realinho et al., 2021, https://doi.org/10.24432/C5MC89). It covers 4,424 students from the Polytechnic Institute of Portalegre in Portugal, with 36 features and a target showing whether each student dropped out, stayed enrolled or graduated. The data is included here as data.csv.

The dataset reports no missing values, but it isn't as clean as it looks. Semester grades of 0 just mean the student passed no units, so I set them to missing. There are also 180 students with no academic record, almost all from one course, so I kept them and added a flag rather than dropping them. I also added an approval rate for each semester (units approved divided by units enrolled), and these turned out to be the most useful features.

What I found

The Random Forest scored best in cross-validation (0.722 macro F1). On 885 unseen test students it reached 0.703 macro F1, 0.750 accuracy and 0.889 ROC-AUC, well ahead of the baseline's 0.222. All four models finished close together, which suggests the features matter more than the algorithm.

First-year academic progress drives the predictions, and class weighting made no real difference. A fairness check showed the model misses more than half of the scholarship holders who drop out, which would need fixing before it was used for real.

What's in this repository
dropout_prediction.ipynb: the full notebook, covering EDA, cleaning, modelling, evaluation and the fairness check
data.csv: the UCI dataset
README.md: this file

How to run it:
Open dropout_prediction.ipynb in Google Colab or Jupyter with data.csv in the same folder (in Colab, upload it to the Files panel). Then run all the cells. I used random_state=42 throughout, so you should get the same results. The code uses pandas, NumPy, Matplotlib, seaborn and scikit-learn, all of which come pre-installed in Colab.
