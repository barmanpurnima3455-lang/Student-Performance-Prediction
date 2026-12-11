# Student Performance Prediction System

A professional Python machine-learning project that predicts whether a student is likely to **Pass** or **Fail** using the UCI Student Performance dataset and a Random Forest classifier.

## Features

- Downloads the Student Performance dataset from the UCI Machine Learning Repository (ID: 320).
- Explores dataset dimensions, data types, and missing values.
- Converts the final grade (`G3`) into a binary target:
  - `1` = Pass (`G3 >= 10`)
  - `0` = Fail (`G3 < 10`)
- Scales numerical features and one-hot encodes categorical features.
- Trains a Random Forest classifier.
- Reports accuracy and a classification report.
- Saves visualizations and the trained model.
- Prompts for student details and predicts a likely outcome.

## Project structure

student_performance_prediction/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── (trained model is saved here)
│
└── outputs/
    └── (charts are saved here)

## Requirements

- Python 3.10 or newer
- Visual Studio Code
- Python extension for VS Code
- Internet connection for the first dataset download

## Setup in VS Code

### 1. Open the project

Extract the project ZIP file, open VS Code, and select **File → Open Folder**. Choose the `student_performance_prediction` folder.

### 2. Create a virtual environment

Open the VS Code terminal (**Terminal → New Terminal**) and run:

**Windows (PowerShell):**
py -m venv .venv
.venv\Scripts\Activate.ps1

If PowerShell blocks activation, use Command Prompt:
.venv\Scripts\activate.bat

### 3. Install dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt


### 4. Run the application

python main.py


The program downloads the dataset, explores and preprocesses it, trains and evaluates the model, and then asks for details for a new prediction.

## Generated files

After a successful run:

- `outputs/performance_distribution.png`
- `outputs/study_time_vs_performance.png`
- `outputs/confusion_matrix.png`
- `models/student_performance_model.joblib`

These files are generated automatically and are excluded from version control by `.gitignore`.

## Important modelling note

The original notebook creates a new student's input by copying the first row of the training data and replacing six fields: age, study time, past failures, absences, G1, and G2. This project deliberately preserves that behaviour so the VS Code version stays faithful to the notebook. Therefore, all other fields retain values from that example training record. For a production-grade predictor, collect all required input fields from the user or redesign the model around a smaller, explicitly selected feature set.

The reported model accuracy is an evaluation result on a held-out test split; it is not a guarantee for an individual student. Also, the model uses `G1` and `G2`, so predictions depend partly on grades already earned during the school year.

## Dataset

UCI Machine Learning Repository — Student Performance (ID 320):  
https://archive.ics.uci.edu/dataset/320/student+performance
