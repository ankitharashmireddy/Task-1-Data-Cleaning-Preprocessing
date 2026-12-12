# Task 1: Data Cleaning and Preprocessing

## 1. Project Overview

Data Cleaning and Preprocessing is an important first step in any Machine Learning project. Real-world datasets often contain missing values, duplicate records, inconsistent data types, categorical variables, and outliers. These problems can affect the quality of data and reduce the performance of Machine Learning models.

The objective of this project is to understand and implement different data cleaning and preprocessing techniques using Python.

For this task, the **Titanic dataset** is used to demonstrate how raw data can be inspected, cleaned, transformed, and prepared for further Machine Learning applications.

This project uses Python libraries such as Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

## 2. Objectives

The main objectives of this project are:

- Load and explore a real-world dataset.
- Understand the structure, size, and data types of the dataset.
- Identify missing values and handle them appropriately.
- Detect and remove duplicate records.
- Handle categorical features using encoding techniques.
- Apply normalization and standardization to numerical features.
- Identify and visualize outliers.
- Apply outlier handling techniques.
- Generate a cleaned and processed dataset suitable for further analysis and Machine Learning.

## 3. Dataset Description

**Dataset:** Titanic Dataset

**Source:** Kaggle Titanic Competition

Dataset link: https://www.kaggle.com/competitions/titanic/data

The Titanic dataset contains passenger information from the Titanic ship. It includes passenger details and information about whether each passenger survived.

### Important dataset features

| Feature | Description |
|---|---|
| PassengerId | Unique passenger identification number |
| Survived | Survival status (0 = No, 1 = Yes) |
| Pclass | Passenger class (1, 2, or 3) |
| Name | Passenger name |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings or spouses aboard |
| Parch | Number of parents or children aboard |
| Ticket | Ticket number |
| Fare | Passenger ticket fare |
| Cabin | Cabin identification |
| Embarked | Port of embarkation |

The `Survived` column is the target variable for a possible future prediction task.

## 4. Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Loading, exploring, and manipulating datasets |
| NumPy | Numerical operations and calculations |
| Matplotlib | Creating graphs and visualizations |
| Seaborn | Statistical data visualization |
| Scikit-learn | Normalization and standardization |
| Google Colab / Jupyter Notebook | Writing and executing Python code |

## 5. Implementation Steps

### Step 1: Installing and Importing Libraries

The required Python libraries are installed and imported before starting the preprocessing process.

The following libraries are used:

- **Pandas:** For loading, exploring, and manipulating the dataset.
- **NumPy:** For numerical operations.
- **Matplotlib:** For creating visualizations.
- **Seaborn:** For statistical graphs and boxplots.
- **Scikit-learn:** For normalization and standardization.

An output folder named `outputs` is also created to store the generated graphs.

### Step 2: Uploading and Loading the Dataset

The Titanic dataset (`train.csv`) is uploaded using Google Colab's file upload feature.

The dataset is loaded into a Pandas DataFrame using `pd.read_csv()`.

This makes the dataset available for further inspection and preprocessing.

### Step 3: Exploring and Inspecting the Dataset

The dataset is explored to understand its structure and contents.

The following operations are performed:

- `head()` – Displays the first five rows.
- `shape` – Displays the number of rows and columns.
- `info()` – Shows column names, data types, and non-null counts.
- `describe()` – Displays statistical information about numerical columns.
- `isnull().sum()` – Identifies the number of missing values in each column.

This step helps understand the dataset before applying cleaning techniques.

### Step 4: Visualizing Missing Values

A heatmap is generated using Seaborn to visualize missing values in the original dataset.

The `isnull()` function identifies missing entries, and the heatmap displays their distribution across different columns.

The generated visualization is saved as:

`outputs/missing_values.png`

This helps identify columns that require missing value treatment.

### Step 5: Calculating Missing Value Counts and Percentages

A summary table is created to display:

- Missing value count for each column.
- Percentage of missing values in each column.

This helps determine how much information is missing and supports decisions about handling incomplete data.

### Step 6: Handling Missing Values

A copy of the original dataset is created using `df.copy()` so that the original data remains unchanged.

Missing values are handled using the following techniques:

- **Age:** Replaced with the median age.
- **Embarked:** Replaced with the most frequently occurring value (mode).
- **Cabin:** Removed because it contains extensive missing information.
- **Fare:** Missing values, if any, are replaced with the median fare.

The `fillna()` function is used to replace missing values, while `drop()` is used to remove the Cabin column.

After cleaning, missing values are checked again.

### Step 7: Removing Duplicate Records and Unnecessary Columns

The `duplicated()` function is used to identify duplicate records.

The `drop_duplicates()` function removes exact duplicate rows.

The following columns are also removed:

- `PassengerId`
- `Name`
- `Ticket`

These columns are excluded from this basic preprocessing workflow because they are identifiers or raw text fields not used as model features here.

The updated dataset shape and sample records are displayed.

### Step 8: Detecting Outliers Using Boxplots

Boxplots are created to identify potential outliers in numerical features.

The following columns are visualized:

- Age
- Fare
- SibSp
- Parch

The boxplot displays the distribution of values and highlights observations that fall outside the typical range.

The initial visualization is saved as:

`outputs/boxplot_before.png`

### Step 9: Removing Outliers Using the IQR Method

The Interquartile Range (IQR) method is used to identify and remove potential outliers from the `Fare` column.

The calculation is performed using:

- Q1: First quartile (25th percentile).
- Q3: Third quartile (75th percentile).
- IQR: Difference between Q3 and Q1.

Formulas:

`IQR = Q3 - Q1`

`Lower Bound = Q1 - 1.5 × IQR`

`Upper Bound = Q3 + 1.5 × IQR`

Values outside these boundaries are removed from the dataset.

The number of rows before and after removal is displayed, along with the number of removed records.

A second boxplot is generated after outlier removal and saved as:

`outputs/boxplot_after.png`

### Step 10: Separating Features and Target Variable

The dataset is divided into input features and the target variable.

- **X:** Contains the input features used for a possible Machine Learning model.
- **y:** Contains the `Survived` column, which represents the target variable.

This separation helps prepare the dataset for further preprocessing.

### Step 11: Encoding Categorical Variables

Categorical variables are converted into numerical representations using One-Hot Encoding.

The `pd.get_dummies()` function is applied to:

- Sex
- Embarked
- Pclass

Each category is converted into separate binary columns containing 0s and 1s.

This makes categorical information suitable for numerical Machine Learning algorithms.

The encoded dataset and its column names are displayed.

### Step 12: Normalizing Numerical Features

Normalization is performed using Scikit-learn's `MinMaxScaler`.

The following numerical features are normalized:

- Age
- Fare
- SibSp
- Parch

Min-Max Scaling transforms values into a range between 0 and 1.

Formula:

`X_scaled = (X - X_min) / (X_max - X_min)`

A copy of the encoded dataset is created, and the normalized numerical values are stored in it.

### Step 13: Standardizing Numerical Features

Standardization is performed using Scikit-learn's `StandardScaler`.

The same numerical features are standardized:

- Age
- Fare
- SibSp
- Parch

Standardization transforms numerical values so that their mean is approximately 0 and standard deviation is approximately 1.

Formula:

`Z = (X - Mean) / Standard Deviation`

The standardized dataset is stored separately from the normalized dataset.

### Step 14: Comparing Normalization and Standardization

The original numerical features, normalized values, and standardized values are displayed side by side.

This comparison helps understand how the two scaling techniques transform numerical data differently.

- Normalization scales values between 0 and 1.
- Standardization centers values around 0 using the standard deviation.

### Step 15: Saving the Final Processed Dataset

The standardized feature dataset is selected as the final processed dataset.

The original target variable (`Survived`) is added back to the dataset.

The final dataset is saved as:

`processed_titanic.csv`

The notebook displays:

- A completion message.
- The final dataset shape.
- The first five records.
- The missing value count after preprocessing.

Finally, Google Colab's `files.download()` function is used to download the processed CSV file.

## 6. Project Structure

```text
Task-1-Data-Cleaning-Preprocessing/
│
├── dataset/
│   └── train.csv
│
├── outputs/
│   ├── boxplot_before.png
│   ├── boxplot_after.png
│   └── correlation_heatmap.png
│
├── data_preprocessing.ipynb
│
├── processed_titanic.csv
│
├── README.md
│
├── requirements.txt
│
└── .gitignore
```

## 7. Output and Results

The project generates the following outputs:

- Initial dataset inspection and statistical summaries.
- Identification of missing values.
- Visualization of missing data.
- Cleaned dataset after handling missing values.
- Detection and handling of duplicate records.
- Boxplots showing numerical feature distributions before and after outlier handling.
- Encoded categorical features.
- Normalized and standardized numerical features.
- Processed Titanic dataset saved as a CSV file.

These outputs demonstrate how raw data can be transformed into a cleaner and more structured format.

## 8. How to Run the Project

### Option 1: Google Colab

1. Open Google Colab.
2. Upload `data_preprocessing.ipynb`.
3. Upload the Titanic `train.csv` dataset when requested by the notebook.
4. Run the notebook cells in order.
5. Check the generated graphs and outputs.
6. Download the processed dataset if required.

### Option 2: Run Locally

1. Install Python.
2. Clone or download this repository.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Open the notebook:

```bash
jupyter notebook
```

5. Open `data_preprocessing.ipynb`.
6. Execute the cells in sequence.

## 9. Key Learning Outcomes

Through this task, the following concepts are learned:

- Understanding and exploring real-world datasets.
- Identifying missing values and selecting suitable imputation techniques.
- Understanding the importance of data types.
- Removing duplicate records.
- Understanding categorical and numerical variables.
- Applying one-hot encoding.
- Understanding and applying normalization and standardization.
- Detecting outliers using the IQR method.
- Visualizing data distributions using boxplots and heatmaps.
- Preparing datasets for further Machine Learning applications.

## 10. Conclusion

Data cleaning and preprocessing play an important role in building reliable Machine Learning systems.

In this project, the Titanic dataset is used to demonstrate essential preprocessing techniques, including missing value treatment, duplicate removal, categorical encoding, outlier handling, normalization, and standardization.

The project provides practical experience in transforming raw data into a structured and processed dataset.

These techniques form the foundation for further steps in Machine Learning, such as Exploratory Data Analysis, feature engineering, model training, and model evaluation.

## 11. Author

**Project:** Task 1 – Data Cleaning and Preprocessing  
**Domain:** Artificial Intelligence and Machine Learning  
**Language:** Python  
**Dataset:** Titanic Dataset (Kaggle)
