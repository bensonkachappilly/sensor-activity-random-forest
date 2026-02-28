# Activity Classification Using Random Forest and Inertial Sensor Data

## Problem Statement

Activity Recognition is a supervised machine learning task where sensor data is used to classify physical activities such as walking, sitting, standing, or climbing stairs.

This project implements a Random Forest classifier to classify activities using inertial sensor data collected from wearable devices.

The goal is to:

- Preprocess time-series sensor data
- Synchronise the imu data to the activity annotations data
- Train a robust ensemble model
- Evaluate classification performance
- Analyze feature importance and model behavior

## Dataset
The project uses:

- a3_imu_data.csv
- a3_activity_annotations.csv

### Features
The dataset contains numerical features derived from:

- Accelerometer readings
- Gyroscope readings
- Time-domain 

Each row represents:

- A feature vector extracted from sensor signals
- A labeled physical activity

### Target

- Activity class (e.g., walking, sitting, standing, etc.)
This is a multi-class classification problem.

## Approach

### 1. Data Preprocessing

- Load dataset using Pandas
- Handle missing values 
- Synchronise the imu data to the activity annotations data
- Encode categorical labels
- Train-test split
- Feature scaling 

### 2. Model Selection
The model used Random Forest

- Handles high-dimensional sensor data well
- Robust to noise and overfitting
- Captures nonlinear decision boundaries
- Provides feature importance insights

### 3. Training
The model was trained using:

- Multiple decision trees
- Bootstrapped sampling
- Random feature selection at each split

Hyperparameters such as:

- `n_estimators`
- `max_depth`
- `min_samples_split`

were tuned to optimize performance.

### 4. Evaluation
Model performance was evaluated using:

- Accuracy score
- Confusion matrix
- Classification report (Precision, Recall, F1-score)

## Results

- The Random Forest classifier achieved strong classification accuracy across activities.
- The ensemble approach improved robustness compared to a single decision tree.
- The top 2 features were g_av intensity and g_smv. These two features were used to map the decision boundaries for the testing data

### Confusion matrix
![-](Results/confusion%20matrix.png)

### Decision Boundary plot
![-](Results/decision_boundaries.png)

## Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib / Seaborn  
- Jupyter Notebook  
- Conda  

## How to Run

### 1. Create the Conda Environment
```bash
conda env create -f environment.yml
conda activate mlinertial
```
### 2. Ensure that a3_imu_data.csv and a3_activity_annotations.csv is present is in the current working directory

### 3. Run the notebook
Open:Random Forest workflow for set of activities with inertial sensor data.ipynb

## Future Improvements

- Perform systematic hyperparameter tuning using GridSearchCV
- Compare against other classifiers (SVM, KNN, Neural Networks)
- Implement cross-validation
