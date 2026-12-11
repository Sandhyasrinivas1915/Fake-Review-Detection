
# Fake Online Review Detection Using Machine Learning and NLP

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![Accuracy](https://img.shields.io/badge/Model%20Accuracy-87.81%25-brightgreen)

## Project Overview

Online reviews have a significant influence on customer purchasing decisions and business reputation. The increasing presence of fake reviews makes it difficult for consumers to identify trustworthy information.

This project focuses on detecting potentially fake online reviews using Machine Learning and Natural Language Processing (NLP). It analyses textual patterns, extracts relevant features using TF-IDF and compares multiple classification algorithms to distinguish between genuine and deceptive reviews.

An interactive Streamlit application is developed to allow users to enter reviews and obtain predictions.

## Problem Statement

Manually identifying fake online reviews is time-consuming and challenging due to the large volume of user-generated content.

The proposed system uses machine learning techniques to automatically classify reviews based on their textual characteristics, supporting more efficient review analysis and moderation.

## Project Objectives

- Analyse genuine and deceptive online reviews.
- Perform data cleaning and exploratory data analysis.
- Extract textual features using NLP and TF-IDF.
- Implement and compare multiple classification algorithms.
- Evaluate models using standard performance metrics.
- Develop an interactive review classification application.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming and implementation |
| Pandas | Data preprocessing and analysis |
| Scikit-learn | Machine learning algorithms |
| NLP | Natural language processing |
| TF-IDF | Text feature extraction |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Git and GitHub | Version control |

## Dataset

The project uses the **Deceptive Opinion Spam Corpus v1.4**, a labelled dataset containing genuine and deceptive hotel reviews from 20 hotels in Chicago.

| Description | Count |
|---|---:|
| Total reviews | 1,600 |
| Genuine reviews | 800 |
| Deceptive reviews | 800 |
| Reviews after preprocessing | 1,596 |
| Training and validation samples | 1,276 |
| Testing samples | 320 |

### Dataset Attributes

| Attribute | Description |
|---|---|
| deceptive | Truthful or deceptive review label |
| hotel | Hotel name |
| polarity | Positive or negative sentiment |
| source | Source of the review |
| text | Review content |

The review text is used as the input feature, while the deceptive attribute is used as the target variable.

**Dataset Source:** [Deceptive Opinion Spam Corpus](http://myleott.com/op-spam.html)

**Dataset Mirror:** [GitHub Dataset](https://github.com/anusuyababy/Deceptive-opinion-spam-corpus-using-machine-learning-models)

## System Architecture

```mermaid
flowchart TD
    A[Review Dataset] --> B[Data Preprocessing]
    B --> C[Exploratory Data Analysis]
    C --> D[Training, Validation and Test Split]
    D --> E[TF-IDF Feature Extraction]
    E --> F[Multinomial Naive Bayes]
    E --> G[Logistic Regression]
    E --> H[Linear SVM]
    F --> I[Performance Evaluation]
    G --> I
    H --> I
    I --> J[Model Selection using Validation F1]
    J --> K[Trained Model]
    K --> L[Streamlit Application]
    L --> M[User Review Input]
    M --> N[Review Classification]
    N --> O[Likely Genuine]
    N --> P[Potentially Fake]
```

## Project Methodology

### 1. Data Collection

The labelled review dataset is collected from the Deceptive Opinion Spam Corpus.

### 2. Data Preprocessing

The dataset is cleaned and prepared using the following techniques:

- Removal of missing values.
- Removal of duplicate reviews.
- Removal of HTML tags.
- Removal of unnecessary whitespace.
- Conversion of text to lowercase.
- Removal of English stop words.
- Encoding of target labels.

The target labels are encoded as:

- 0 - Genuine Review
- 1 - Deceptive Review

### 3. Exploratory Data Analysis

Exploratory data analysis is performed to understand:

- Distribution of genuine and deceptive reviews.
- Review length patterns.
- Class balance within the dataset.

### 4. Feature Extraction

Term Frequency-Inverse Document Frequency (TF-IDF) is used to convert textual reviews into numerical feature vectors.

The TF-IDF vectorizer uses:

- Maximum features: 5,000
- N-gram range: Unigrams and bigrams
- English stop word removal
- Sublinear term frequency scaling

Scikit-learn pipelines are used to combine feature extraction and classification, preventing information leakage during model training.

### 5. Data Splitting

The dataset is divided into training and testing sets using an 80:20 ratio.

A separate validation set is created from the training data for model selection. Stratified sampling is used to maintain class distribution across the subsets.

### 6. Model Training

Three supervised machine learning algorithms are implemented and compared:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine

### 7. Model Evaluation

The models are evaluated using accuracy, precision, recall and F1-score.

The confusion matrix is used to analyse the classification performance of the selected model.

### 8. Model Selection

The model with the highest validation F1-score is selected and retrained using the complete training set.

### 9. Application Development

The trained model is integrated into a Streamlit application for interactive review classification.

## Machine Learning Algorithms

### Multinomial Naive Bayes

A probabilistic classification algorithm based on Bayes' theorem. It is widely used in text classification because of its computational efficiency and ability to work with textual feature representations.

### Logistic Regression

A supervised machine learning algorithm used for binary classification. It learns the relationship between textual features and review categories.

### Linear Support Vector Machine (SVM)

A classification algorithm that identifies an optimal linear decision boundary between genuine and deceptive reviews in a high-dimensional feature space.

## Results and Performance Analysis

### Model Comparison

| Model | Validation F1 | Test Accuracy | Precision | Recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 90.98% | 87.81% | 85.38% | 91.25% | 88.22% |
| Logistic Regression | 86.82% | 90.31% | 88.62% | 92.50% | 90.52% |
| Linear SVM | 87.26% | 90.94% | 89.22% | 93.12% | 91.13% |

### Final Selected Model

**Multinomial Naive Bayes**

| Evaluation Metric | Score |
|---|---:|
| Validation F1-Score | 90.98% |
| Test Accuracy | 87.81% |
| Precision | 85.38% |
| Recall | 91.25% |
| Test F1-Score | 88.22% |

Multinomial Naive Bayes was selected based on its highest validation F1-score.

Although Linear SVM achieved the highest test accuracy, the final model was selected using validation performance rather than test performance.

## Data Visualizations

### 1. Class Distribution

Represents the distribution of genuine and deceptive reviews in the dataset.

![Class Distribution](outputs/class_distribution.png)

### 2. Review Length Distribution

Illustrates the distribution of word counts across genuine and deceptive reviews.

![Review Length Distribution](outputs/review_length_distribution.png)

### 3. Model Performance Comparison

Compares the accuracy, precision, recall and F1-score of the implemented machine learning algorithms.

![Model Comparison](outputs/model_comparison.png)

### 4. Confusion Matrix

Represents the classification performance of the selected Multinomial Naive Bayes model on the test dataset.

![Confusion Matrix](outputs/confusion_matrix.png)

## Streamlit Web Application

The application provides an interactive interface for analysing online reviews using the trained machine learning model.

### Key Features

- Simple and user-friendly interface.
- Custom review text input.
- Predefined sample reviews for demonstration.
- Automated text feature extraction.
- Instant review classification.
- Display of model evaluation metrics.
- Comparison of implemented classification algorithms.
- Input validation for empty reviews.

### Prediction Categories

**Likely Genuine**

The review contains textual patterns associated with truthful reviews in the training dataset.

**Potentially Fake**

The review contains textual patterns associated with deceptive reviews in the training dataset.

## Project Structure

```
Fake-Review-Detection/
│
├── outputs/
│   ├── class_distribution.png
│   ├── review_length_distribution.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── model_comparison.csv
│   └── results.json
│
├── app.py
├── train.py
├── model.joblib
├── requirements.txt
├── .gitignore
└── README.md
```

### File Description

| File | Description |
|---|---|
| train.py | Data preprocessing, model training and evaluation |
| app.py | Streamlit application |
| model.joblib | Saved machine learning pipeline |
| requirements.txt | Required Python libraries |
| outputs/ | Evaluation results and visualizations |
| README.md | Project documentation |

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sandhyasrinivas1915/Fake-Review-Detection.git
cd Fake-Review-Detection
```

### Step 2: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Launch the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

```
http://localhost:8501
```

The repository contains a trained model, so the application can be executed without retraining.

### Step 4: Retrain the Model (Optional)

Download the dataset from the original source or the provided dataset mirror.

Create a `data` directory and save the dataset as:

```
data/deceptive-opinion.csv
```

Ensure that the CSV file contains the `deceptive` and `text` columns.

Execute the training script:

```bash
python train.py
```

The script generates the trained model, evaluation metrics and visualizations.

The dataset is not redistributed within this repository. It can be obtained from the referenced dataset sources.

## Potential Applications

- E-commerce review analysis.
- Hotel and hospitality review analysis.
- Customer feedback monitoring.
- Online reputation management.
- Automated review moderation.
- Consumer decision-support systems.

## Limitations

- The model is trained on a relatively small hotel review dataset.
- Deceptive reviews in the dataset were created under controlled conditions.
- Performance may vary across different product and service categories.
- Reviewer behaviour, account history and additional metadata are not considered.
- Predictions represent statistical classifications and do not establish whether a review is genuinely authentic or deceptive.

## Future Scope

- Incorporate larger and more diverse review datasets.
- Explore deep learning models such as LSTM and BERT.
- Extend the system to multilingual review classification.
- Integrate reviewer behaviour and metadata.
- Improve model generalization across different domains.
- Deploy the application on a cloud platform.

## Research References

### Primary Dataset Research Paper

M. Ott, Y. Choi, C. Cardie, and J. T. Hancock, "Finding Deceptive Opinion Spam by Any Stretch of the Imagination," Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, pp. 309-319, 2011.

**Research Paper:** [ACL Anthology](https://aclanthology.org/P11-1032/)

**Dataset:** [Deceptive Opinion Spam Corpus](http://myleott.com/op-spam.html)

The research provides the foundation for the deceptive opinion spam dataset used in this project.

### Technical References

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [TF-IDF Vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

## Conclusion

The Fake Online Review Detection system demonstrates the practical application of Machine Learning and Natural Language Processing in text classification.

The comparative analysis of Multinomial Naive Bayes, Logistic Regression and Linear SVM provides insights into the effectiveness of TF-IDF-based review classification.

The selected model achieved a test accuracy of 87.81% and a test F1-score of 88.22%. The developed Streamlit application provides an accessible interface for analysing user-entered reviews.

This project establishes a foundation for developing more advanced review detection and online content moderation systems.

## Author

**Sandhya S**

B.Tech - Computer Science and Engineering  
Specialization in Data Analytics  
Alliance University, Bengaluru

[GitHub](https://github.com/Sandhyasrinivas1915) | [LinkedIn](https://www.linkedin.com/in/sandhya-srinivas-b3ab333a6/)
