# Real-Time Vehicle Feedback & Sentiment Analysis Pipeline

NLP pipeline that ingests vehicle customer reviews, classifies sentiment (Positive/Neutral/Negative), extracts aspect-level complaint topics, and generates per-brand quality dashboards. Achieves **~90% accuracy** with Logistic Regression + TF-IDF and includes a real-time inference function for streaming deployment.

## Business Problem

Automotive brands receive thousands of customer reviews daily across dealership portals, surveys, and social media. Manually reviewing this feedback is not scalable. This pipeline:

- Automatically classifies each review as Positive, Neutral, or Negative
- Tags the vehicle **aspect** being discussed (engine, reliability, infotainment, etc.)
- Aggregates scores into **brand and model quality rankings**
- Exposes a **real-time scoring API** for integration with streaming pipelines

## Pipeline Architecture

```
Customer Review (API / Kafka stream)
        ↓
Text Cleaning + Lemmatization (NLTK)
        ↓
TF-IDF Vectorization (unigrams + bigrams, 5,000 features)
        ↓
Logistic Regression Classifier
        ↓
Sentiment + Aspect Tag + Confidence Score
        ↓
Brand Quality Dashboard (aggregated per make/model)
```

At production scale this would be extended to **PySpark MLlib** for distributed processing of millions of reviews, streamed via **Kafka → BigQuery → Looker Studio**.

## Dataset

5,000 synthetic vehicle customer reviews generated from real automotive reliability patterns across 10 brands:

| Field | Description |
|-------|-------------|
| `review_id` | Unique review identifier |
| `make` | Vehicle manufacturer (Toyota, Ford, BMW, etc.) |
| `model` | Vehicle model name |
| `year` | Model year (2015–2023) |
| `rating` | 1–5 star rating |
| `sentiment` | Positive / Neutral / Negative label |
| `review_text` | Full review text |

| Sentiment | Count | % |
|-----------|-------|---|
| Positive | 2,491 | 50% |
| Negative | 1,475 | 30% |
| Neutral | 1,034 | 20% |

## Notebook: `vehicle_sentiment_analysis.ipynb`

| Section | Description |
|---------|-------------|
| EDA | Sentiment distribution, rating distribution, review count by brand |
| Brand Sentiment | % positive/neutral/negative breakdown per make |
| Text Preprocessing | Lowercase, punctuation removal, stopword filtering, lemmatization |
| Top Word Analysis | Most frequent terms per sentiment class |
| TF-IDF Extraction | Unigram + bigram features, top terms visualization |
| Model Training | Naive Bayes, Logistic Regression, Linear SVM, Random Forest |
| Evaluation | Accuracy, CV accuracy, classification report, confusion matrix |
| Aspect Detection | Rule-based tagging: engine, reliability, infotainment, safety, etc. |
| Aspect Heatmap | Sentiment % breakdown per aspect category |
| Brand Dashboard | Quality score ranking, positive/negative rate per brand |
| Model Ranking | Best-rated models within top-performing brands |
| Real-Time Scoring | `score_review()` function for live inference |

## Model Results

| Model | Test Accuracy | CV Accuracy |
|-------|--------------|-------------|
| Naive Bayes | ~85% | ~84% |
| **Logistic Regression** | **~90%** | **~89%** |
| Linear SVM | ~89% | ~88% |
| Random Forest | ~87% | ~86% |

## Key Findings

- **Reliability** is the top complaint topic — customers prioritize long-term dependability above all else
- **Infotainment** drives both the highest praise (Tesla, BMW) and highest frustration (legacy systems)
- **Toyota and Honda** rank highest on brand quality score
- **Dodge** shows the highest negative review rate — dominated by mechanical reliability concerns
- **Price/value** aspect has the highest positive sentiment — customers generally feel their purchase was fair
- Logistic Regression + TF-IDF bigrams achieves ~90% accuracy — production-ready

## Tech Stack

`Python` · `scikit-learn` · `NLTK` · `pandas` · `numpy` · `matplotlib` · `seaborn`

**NLP:** TF-IDF · Lemmatization · Stopword removal · Aspect detection  
**Models:** Naive Bayes · Logistic Regression · Linear SVM · Random Forest  
**Production Path:** PySpark MLlib · Kafka · BigQuery · Looker Studio

## Files

```
vehicle-sentiment-analysis-pipeline/
├── vehicle_sentiment_analysis.ipynb   # Full NLP pipeline notebook
├── generate_vehicle_reviews.py        # Dataset generation script
├── data/
│   └── vehicle_reviews.csv            # 5,000 vehicle reviews
└── README.md
```

## Author

Gkeri Pepelasi  
[github.com/dracarrys](https://github.com/dracarrys)
