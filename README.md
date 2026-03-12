# E-Commerce NLP Sentiment Analysis Pipeline

## Project Overview

This project builds an end-to-end Natural Language Processing pipeline to analyze customer sentiment in an e-commerce platform using real transactional data.

Customer reviews are processed, translated, cleaned, and analyzed using machine learning to understand how operational factors such as product category and delivery performance influence customer satisfaction.

The project integrates NLP outputs with business datasets to produce actionable insights for product teams and operations teams.

---

## Dataset

This project uses the **Olist Brazilian E-commerce Dataset**, which contains real transactional data from an online marketplace including orders, products, sellers, customers, and reviews.

Dataset source:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

---

## Technologies Used

Python
Pandas
Scikit-learn
NLTK
Matplotlib

---

## Project Architecture

Raw data → Translation → Text preprocessing → Sentiment model → Sentiment prediction → Business data integration → Analytics → Visualization

---

## NLP Pipeline

The NLP pipeline performs the following steps:

1. Translate multilingual customer reviews to English
2. Clean and preprocess text
3. Tokenization and stopword removal
4. Lemmatization
5. Feature extraction using TF-IDF
6. Sentiment classification using Logistic Regression

---

## Machine Learning Model

Model: Logistic Regression
Feature extraction: TF-IDF Vectorization

The model classifies reviews into three sentiment categories:

• Positive
• Neutral
• Negative

---

## Business Data Integration

Sentiment predictions are joined with operational data including:

• Order information
• Product categories
• Delivery dates
• Seller information
• Customer location

This allows sentiment to be analyzed alongside operational metrics.

---

## Key Insights

### Product Categories with Highest Negative Reviews

The analysis identified several categories with higher concentrations of negative sentiment including:

• Computers Accessories
• Bed Bath Table
• Sports Leisure
• Health Beauty
• Housewares

These categories may require deeper investigation for product quality or listing accuracy.

---

### Delivery Performance vs Customer Sentiment

Analysis of delivery timelines shows that reviews with negative sentiment tend to occur when deliveries happen closer to the expected deadline compared with positive reviews.

This suggests delivery performance plays an important role in customer satisfaction.

---

## Example Visualizations

### Negative Reviews by Product Category

![Negative Reviews Chart](outputs/negative_reviews_chart.png)

### Delivery Delay vs Sentiment

![Delivery Sentiment Chart](outputs/delivery_sentiment_chart.png)

---

## Project Structure

```
ecommerce_nlp_project
│
├── data
│   ├── raw
│   └── processed
│
├── notebooks
│   └── exploratory analysis
│
├── scripts
│   ├── preprocess_reviews.py
│   ├── prepare_model_data.py
│   ├── train_sentiment_model.py
│   ├── predict_sentiment.py
│   ├── build_business_table.py
│   ├── analyze_negative_categories.py
│   └── analyze_delivery_vs_sentiment.py
│
├── outputs
│   ├── charts
│   └── analysis outputs
│
└── README.md
```

---

## Future Improvements

Potential enhancements for the project include:

• Topic modeling to automatically detect complaint themes
• Transformer models such as BERT for improved sentiment classification
• Dashboard creation using Power BI or Tableau
• Automated data pipelines using Airflow

---

## Author

Pooja Babu
Data Analytics / NLP Project
