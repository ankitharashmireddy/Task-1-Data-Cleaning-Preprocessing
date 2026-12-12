
# Task 1: Data Cleaning and Preprocessing

## Project Overview

This project focuses on cleaning and preprocessing raw data using Python. The Titanic dataset is used to demonstrate various data preprocessing techniques required before applying machine learning algorithms.

## Objective

To understand how to clean raw data and prepare it for machine learning by:
- Identifying and handling missing values.
- Removing unnecessary columns and duplicate records.
- Detecting and handling outliers.
- Converting categorical variables into numerical values.
- Applying normalization and standardization.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## Dataset

**Dataset:** Titanic Dataset

**Source:** Kaggle

**Link:** https://www.kaggle.com/competitions/titanic/data

The dataset contains passenger information such as age, gender, passenger class, ticket fare and survival status.

## Implementation Steps

1. Imported the dataset and explored its structure.
2. Identified missing values using Pandas.
3. Handled missing values using median and mode imputation.
4. Removed columns with extensive missing values.
5. Checked and removed duplicate records.
6. Removed unnecessary columns.
7. Detected potential outliers using boxplots.
8. Removed Fare outliers using the Interquartile Range (IQR) method.
9. Encoded categorical variables using One-Hot Encoding.
10. Applied Min-Max Normalization.
11. Applied Standardization using StandardScaler.
12. Exported the final processed dataset.

## Project Structure

```text
Task-1-Data-Cleaning-Preprocessing/
│
├── dataset/
│   └── train.csv
│
├── outputs/
│   ├── boxplot_before.png
│   └── boxplot_after.png
│   └── correlation_heatmap.png
│
├── data_preprocessing.ipynb
├── processed_titanic.csv
├── README.md
├── requirements.txt
└── .gitignore
```

## Results

The Titanic dataset was cleaned and transformed successfully.

- Missing values were handled.
- Categorical features were encoded.
- Potential outliers were identified and handled.
- Numerical features were normalized and standardized.
- The processed dataset was exported as a CSV file.

## Conclusion

This project demonstrates the importance of data cleaning and preprocessing in machine learning. The techniques implemented help improve data quality and prepare the dataset for future machine learning applications.

## Author

Ankitha Rashmi Reddy
