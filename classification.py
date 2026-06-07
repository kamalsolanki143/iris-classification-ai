from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def print_section(title):
    """Print a clean section heading in the terminal."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def get_user_flower_sample(feature_names):
    """Ask the user to enter measurements for a new Iris flower sample."""
    print_section("Predict a New Iris Flower")
    print("Enter flower measurements in centimeters.")
    print("Press Enter without typing anything to use a sample Iris flower.\n")

    default_sample = [5.1, 3.5, 1.4, 0.2]
    user_sample = []

    for index, feature_name in enumerate(feature_names):
        while True:
            user_input = input(f"{feature_name} [{default_sample[index]}]: ").strip()

            if user_input == "":
                user_sample.append(default_sample[index])
                break

            try:
                measurement = float(user_input)

                if measurement <= 0:
                    print("Please enter a positive number.")
                    continue

                user_sample.append(measurement)
                break
            except ValueError:
                print("Invalid input. Please enter a numeric value like 5.1.")

    return [user_sample]


def main():
    """Run the complete Iris classification workflow."""
    # Print the project title and beginner-friendly learning goal.
    print_section("Iris Classification AI")
    print("Goal: Predict the species of an Iris flower using KNN.\n")

    # Explain the main machine learning idea before loading the data.
    print("Supervised Learning:")
    print("The model learns from examples where the correct answers are already known.")

    print("\nDataset:")
    print("A dataset is a structured collection of data used for analysis or training.")

    # Load the built-in Iris dataset from scikit-learn.
    iris = load_iris()

    # Store input measurements, output labels, feature names, and class names.
    features = iris.data
    labels = iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names

    # Display the required dataset summary information.
    print_section("Dataset Information")
    print(f"Dataset name: Iris Dataset")
    print(f"Total samples: {features.shape[0]}")
    print(f"Total features: {features.shape[1]}")
    print(f"Feature names: {', '.join(feature_names)}")
    print(f"Class names: {', '.join(class_names)}")

    print_section("Data Exploration")
    print("Features:")
    print("Features are input measurements used by the model to make predictions.")
    for feature_name in feature_names:
        print(f"- {feature_name}")

    print("\nLabels:")
    print("Labels are the correct answers the model learns to predict.")
    print("In this project, each label is an Iris species.")

    print("\nTarget Classes:")
    print("Target classes are the possible categories for prediction.")
    for class_index, class_name in enumerate(class_names):
        print(f"- {class_index}: {class_name}")

    print("\nFirst 5 feature rows:")
    print(features[:5])

    print("\nFirst 5 labels:")
    print(labels[:5])

    print_section("Train-Test Split")
    print("Train-Test Split:")
    print("Training data teaches the model. Testing data checks model performance.")
    print("This project uses 80% training data and 20% testing data.")

    # Split the original data before scaling to prevent data leakage.
    # stratify keeps all Iris species balanced in both training and testing data.
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    print(f"Training samples: {x_train.shape[0]}")
    print(f"Testing samples: {x_test.shape[0]}")

    print_section("Feature Scaling")
    print("Feature Scaling:")
    print("StandardScaler converts features to a common scale.")
    print("This helps KNN because KNN depends on distance between data points.")
    print("The scaler is fitted on training data only to avoid data leakage.")

    # Fit the scaler on training data, then transform train and test data.
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    print("\nFirst 5 scaled training feature rows:")
    print(x_train_scaled[:5])

    print_section("KNN Model Training")
    print("KNN Algorithm:")
    print("KNN predicts a class by looking at the nearest training examples.")
    print("Here, k=5 means the model checks the 5 nearest neighbors.")

    # Create and train a KNN classifier using 5 nearest neighbors.
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(x_train_scaled, y_train)

    print("Model training completed successfully.")

    print_section("Model Predictions")

    # Use the trained model to predict labels for unseen test data.
    y_pred = knn_model.predict(x_test_scaled)
    print("Predictions generated for the test dataset.")
    print(f"Predicted labels: {y_pred}")
    print(f"Actual labels:    {y_test}")

    print_section("Model Evaluation")

    # Calculate model performance using standard classification metrics.
    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("Accuracy Score:")
    print("Accuracy shows the percentage of correct predictions.")
    print(f"{accuracy:.2%}")

    print("\nConfusion Matrix:")
    print("A confusion matrix compares actual classes with predicted classes.")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print("The classification report shows precision, recall, and F1 score per class.")
    print(classification_report(y_test, y_pred, target_names=class_names))

    print("F1 Score:")
    print("F1 score balances precision and recall into one performance measure.")
    print(f"{macro_f1:.2%}")

    # Collect a new sample, scale it with the same scaler, and predict its class.
    new_flower = get_user_flower_sample(feature_names)
    scaled_new_flower = scaler.transform(new_flower)
    predicted_class_index = knn_model.predict(scaled_new_flower)[0]
    predicted_species = class_names[predicted_class_index]

    print_section("Prediction Result")
    print(f"New flower sample: {new_flower[0]}")
    print(f"Predicted Iris species: {predicted_species}")


if __name__ == "__main__":
    main()
