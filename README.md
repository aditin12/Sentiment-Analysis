# Sentiment Analysis on E-Commerce Reviews

## Overview

This project implements a comprehensive sentiment analysis system for e-commerce customer reviews using multiple machine learning algorithms. The analysis focuses on Amazon Electronics product reviews, classifying them as positive or negative sentiments. The project compares the performance of six different machine learning models to identify the most effective approach for sentiment classification.

## Features

- **Dataset Processing**: Loads and preprocesses Amazon Electronics reviews dataset
- **Text Preprocessing**: Cleans and vectorizes review text using TF-IDF
- **Model Comparison**: Trains and evaluates six ML models:
  - Logistic Regression
  - Naïve Bayes (Multinomial)
  - Decision Tree
  - Support Vector Machine (SVM)
  - Random Forest
  - Multi-Layer Perceptron (MLP)
- **Performance Visualization**: Generates comparison charts of model accuracies
- **Custom Testing**: Tests the best-performing model on user-provided reviews
- **Balanced Dataset**: Ensures equal representation of positive and negative reviews

## Dataset

The project uses the **Amazon Reviews US Electronics v1.00** dataset, which contains customer reviews for electronics products. Key characteristics:

- **Source**: Amazon product reviews
- **Format**: Tab-separated values (.tsv)
- **Size**: Approximately 3 million reviews (subset used for analysis)
- **Fields Used**: eview_body (text) and star_rating (1-5 stars)
- **Preprocessing**: 
  - Filters reviews with 3-star ratings (neutral)
  - Converts to binary classification (4-5 stars = positive, 1-2 stars = negative)
  - Balances classes to 20,000 samples each
  - Limits review length to 200 words

## Installation

### Prerequisites

- Python 3.7 or higher
- Jupyter Notebook or JupyterLab
- Required Python packages (see requirements below)

### Dependencies

Install the required packages using pip:

`ash
pip install pandas numpy matplotlib scikit-learn
`

### Dataset Setup

1. Download the Amazon Reviews US Electronics v1.00 dataset from [Amazon Review Data](https://s3.amazonaws.com/amazon-reviews-pds/tsv/amazon_reviews_us_Electronics_v1_00.tsv.gz)
2. Extract the .tsv file to the project directory
3. Ensure the file is named mazon_reviews_us_Electronics_v1_00.tsv

## Usage

1. **Launch Jupyter Notebook**:
   `ash
   jupyter notebook
   `

2. **Open the notebook**:
   - Navigate to ditisentanalysis1.ipynb
   - Execute cells sequentially

3. **Run the Analysis**:
   - The notebook will automatically load the dataset
   - Preprocess the text data
   - Train all models (this may take several minutes)
   - Display performance comparison
   - Test on custom reviews

4. **View Results**:
   - Model accuracies will be printed in the console
   - A comparison chart will be saved as model_comparison.png
   - Custom review predictions will be displayed

## Project Structure

`
sentiment-analysis-ecommerce/
¦
+-- aditisentanalysis1.ipynb          # Main analysis notebook
+-- amazon_reviews_us_Electronics_v1_00.tsv  # Dataset (not included)
+-- model_comparison.png              # Generated comparison chart
+-- README.md                         # This file
+-- requirements.txt                  # Python dependencies (optional)
`

## Methodology

### Text Preprocessing
- Convert to lowercase
- Remove special characters and punctuation
- Normalize whitespace
- TF-IDF vectorization with 10,000 features

### Model Training
- Train-test split: 80% training, 20% testing
- Stratified sampling to maintain class balance
- Hyperparameters tuned for optimal performance

### Evaluation
- Primary metric: Accuracy score
- Models compared on test set performance
- Best model selected for custom review analysis

## Results

The project typically achieves accuracies in the range of 85-95% depending on the model. Random Forest and SVM generally perform well on this type of text classification task. The exact results will vary based on the random seed and dataset sampling.

## Customization

### Modifying Dataset Size
Adjust the min_size variable in the notebook to change the number of samples per class.

### Adding Models
Extend the models dictionary to include additional classifiers from scikit-learn.

### Custom Reviews
Modify the custom_reviews list to test different review texts.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Areas for improvement:

- Additional preprocessing techniques
- More advanced models (BERT, LSTM)
- Hyperparameter optimization
- Cross-validation implementation

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

Aditi - Sentiment Analysis Project

## Acknowledgments

- Amazon for providing the review dataset
- Scikit-learn for machine learning algorithms
- Jupyter for the interactive notebook environment
