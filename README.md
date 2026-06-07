# Iris Classification AI

A beginner-friendly supervised machine learning internship project that classifies Iris flowers using the Iris dataset and the K-Nearest Neighbors (KNN) algorithm.

## Project Goal

The goal of this project is to build a complete classification system that can predict the species of an Iris flower based on four flower measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

The model predicts one of three Iris species:

- Iris setosa
- Iris versicolor
- Iris virginica

## Machine Learning Concepts Used

### Supervised Learning

Supervised learning is a machine learning approach where the model learns from data that already includes the correct answers. In this project, the input data contains flower measurements and the correct Iris species.

### Dataset

A dataset is a collection of data used for training and testing a machine learning model. This project uses the built-in Iris dataset from scikit-learn.

### Features

Features are the input values used by the model to make predictions. The Iris dataset has four features:

- Sepal length in cm
- Sepal width in cm
- Petal length in cm
- Petal width in cm

### Labels

Labels are the correct output values. In this project, the labels represent the Iris species.

### Target Classes

Target classes are the possible categories the model can predict:

- `0`: setosa
- `1`: versicolor
- `2`: virginica

### Train-Test Split

The dataset is split into two parts:

- 80% training data to teach the model
- 20% testing data to evaluate the model

### Feature Scaling

Feature scaling converts all feature values to a common scale. This is important for KNN because KNN measures distance between data points. In this project, the scaler is fitted on the training data only to avoid data leakage.

### K-Nearest Neighbors

KNN is a classification algorithm that predicts a class by checking the nearest examples in the training data. In this project, `k=5`, so the model looks at the 5 nearest neighbors.

### Accuracy

Accuracy measures how many predictions were correct out of all predictions.

### Confusion Matrix

A confusion matrix shows how many samples were correctly and incorrectly predicted for each class.

### F1 Score

F1 score combines precision and recall into one balanced performance score.

## Project Structure

```text
iris-classification-ai/
|
|-- classification.py
|-- README.md
|-- requirements.txt
|-- screenshots/
|   |-- .gitkeep
|-- .gitignore
```

## Requirements

- Python 3.9 or above
- scikit-learn
- numpy

Install dependencies with:

```bash
pip install -r requirements.txt
```

## How to Run

Run the project from the terminal:

```bash
python classification.py
```

The program will:

1. Load the Iris dataset.
2. Display dataset information.
3. Explain features, labels, and target classes.
4. Split the data into training and testing sets.
5. Scale the feature values.
6. Train a KNN classifier.
7. Generate test predictions.
8. Evaluate the model using accuracy, confusion matrix, classification report, and F1 score.
9. Ask the user to enter a new flower sample.
10. Display the predicted Iris species.

## Sample Input

When the program asks for a new flower sample, enter values like:

```text
sepal length (cm): 5.1
sepal width (cm): 3.5
petal length (cm): 1.4
petal width (cm): 0.2
```

Expected prediction:

```text
Predicted Iris species: setosa
```

## Evaluation Metrics

This project evaluates the model using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- F1 Score

These metrics help understand how well the model performs on unseen test data.

## Suggested Screenshots for Submission

Save screenshots inside the `screenshots/` folder:

- `01_project_structure.png`: Project folder structure.
- `02_dataset_information.png`: Dataset name, samples, features, and class names.
- `03_data_exploration.png`: Features, labels, target classes, and sample rows.
- `04_scaling_and_training.png`: Train-test split, feature scaling, and KNN training output.
- `05_model_evaluation.png`: Accuracy, confusion matrix, classification report, and F1 score.
- `06_new_prediction.png`: User input and predicted Iris species.
- `07_github_repository.png`: Final GitHub repository page.

## Suggested Git Commit Messages

Use clear commit messages after each major step:

```bash
git add .
git commit -m "Initial iris classification project setup"

git add classification.py
git commit -m "Load and explore iris dataset"

git add classification.py
git commit -m "Add feature scaling and train-test split"

git add classification.py
git commit -m "Train KNN classifier and evaluate model"

git add classification.py
git commit -m "Add user input prediction workflow"

git add README.md requirements.txt screenshots/.gitkeep
git commit -m "Add project documentation and requirements"
```

## Internship Learning Outcomes

After completing this project, I learned how to:

- Load a built-in machine learning dataset.
- Understand features, labels, and target classes.
- Apply feature scaling using `StandardScaler`.
- Split a dataset into training and testing data.
- Train a KNN classification model.
- Evaluate a classification model using standard metrics.
- Predict the class of a new user-provided flower sample.
- Document and organize a machine learning project professionally.

## LinkedIn Project Post

I completed an AI internship project called "Iris Classification AI".

In this project, I built a supervised machine learning classification model using Python, scikit-learn, the Iris dataset, and the K-Nearest Neighbors algorithm.

Key tasks completed:

- Loaded and explored the Iris dataset
- Understood features, labels, and target classes
- Applied feature scaling using StandardScaler
- Split the dataset into 80% training data and 20% testing data
- Trained a KNN classifier
- Evaluated the model using accuracy, confusion matrix, classification report, and F1 score
- Added user input support to predict a new Iris flower species

This project helped me strengthen my understanding of supervised learning, classification, model evaluation, and professional project documentation.

Tech stack: Python, scikit-learn, NumPy, Machine Learning

#MachineLearning #Python #ScikitLearn #AI #DataScience #InternshipProject

## Author

Kamal Solanki
