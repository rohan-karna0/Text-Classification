# Sports vs Politics Classification

This project implements a text classification system to distinguish between sports-related and politics-related text. It systematically evaluates different feature extraction techniques and machine learning models to identify the most effective combination for this task.

## Features

The project explores the following feature extraction methods:
- **Count Vectorization**: Standard bag-of-words approach.
- **TF-IDF**: Term Frequency-Inverse Document Frequency.
- **Bigram TF-IDF**: TF-IDF with bigrams (2-word combinations) to capture local context.
- **Normalized Frequency Embedding**: Custom approach using normalized word frequencies.

## Models Evaluated

The following machine learning algorithms are trained and compared:
- **SGD Classifier**: Stochastic Gradient Descent with hinge loss (linear SVM).
- **Random Forest**: Ensemble learning method using decision trees.
- **KNN**: K-Nearest Neighbors classifier.

## Project Structure

- `M25MAC005_prob4.py`: Main Python script containing data loading, preprocessing, model training, and evaluation logic.
- `sports.txt`: Text dataset containing sports-related sentences.
- `politics.txt`: Text dataset containing politics-related sentences.
- `results_table.csv`: Generated output file comparing model performance metrics.
- `accuracy_line.png`: Generated plot visualizing accuracy trends across different features.

## Prerequisites

- Python 3.x
- Required Python libraries:
    - `numpy`
    - `pandas`
    - `matplotlib`
    - `scikit-learn`

## Installation

1.  Clone or download this repository.
2.  Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the main script from the command line, providing the paths to the two dataset files as arguments:

```bash
python M25MAC005_prob4.py sports.txt politics.txt
```

## Methodology

1.  **Data Loading**: Reads sentences from `sports.txt` and `politics.txt`.
2.  **Splitting**: Splits the data into training (80%) and testing (20%) sets.
3.  **Training & Evaluation**:
    - Iterates through each feature extraction method and model combination.
    - Trains the model on the training set.
    - Evaluates performance on the test set using Accuracy, Precision, Recall, and F1-score.
4.  **Results Generation**:
    - Saves evaluation metrics to `results_table.csv`.
    - Generates and saves a performance plot as `accuracy_line.png`.
    - Prints a comparative table to the console.
5.  **Prediction**:
    - Selects the best-performing model based on accuracy.
    - Retrains the best model on the full dataset.
    - Allows the user to input custom sentences for real-time classification.

## Outputs

After running the script, you will find:
- **`results_table.csv`**: A CSV file containing the detailed performance metrics for all model-feature combinations.
- **`accuracy_line.png`**: A line chart visualizing how different feature sets impact model accuracy.
- **Console Output**: A text-based table summarizing the results and an interactive prompt for testing the best model.
