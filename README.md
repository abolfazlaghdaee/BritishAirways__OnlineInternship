# ✈️ British Airways – Data Science Virtual Internship

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

A data science project completed as part of the **British Airways Data Science Job Simulation** (hosted on Forage). It covers two real-world business problems: extracting **customer insights from public airline reviews**, and **predicting customer booking behavior** with a machine learning model.

---

## 📑 Table of Contents

- [✈️ British Airways – Data Science Virtual Internship](#️-british-airways--data-science-virtual-internship)
  - [📑 Table of Contents](#-table-of-contents)
  - [🎯 Project Overview](#-project-overview)
  - [🌐 Task 1: Web Scraping \& Customer Review Analysis](#-task-1-web-scraping--customer-review-analysis)
  - [🤖 Task 2: Predicting Customer Buying Behavior](#-task-2-predicting-customer-buying-behavior)
  - [📁 Repository Structure](#-repository-structure)
  - [🛠 Tech Stack](#-tech-stack)
  - [🚀 Getting Started](#-getting-started)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
    - [Launch the dashboard](#launch-the-dashboard)
  - [🔮 Future Improvements](#-future-improvements)
  - [📄 Disclaimer](#-disclaimer)

---

## 🎯 Project Overview

| | Task 1 | Task 2 |
|---|---|---|
| **Goal** | Understand what customers think of British Airways | Predict whether a customer will complete a booking |
| **Data** | Customer reviews scraped from a public review site | Customer booking dataset (CSV) |
| **Approach** | Web scraping, text cleaning, sentiment analysis | Feature engineering, Random Forest classification |
| **Output** | Insights on service quality and customer sentiment | Model performance metrics and feature importance |

---

## 🌐 Task 1: Web Scraping & Customer Review Analysis

**Objective:** Collect and analyze public customer reviews of British Airways to identify strengths, pain points, and overall sentiment.

**Workflow**
1. **Scrape** review data (rating, date, title, review text, etc.) using `requests` and `BeautifulSoup`.
2. **Clean** the text: remove noise, normalize casing, handle missing values.
3. **Analyze sentiment** (e.g., with VADER / TextBlob) and classify reviews as positive, neutral, or negative.
4. **Visualize** results: sentiment distribution, word clouds, and frequent topics.

---

## 🤖 Task 2: Predicting Customer Buying Behavior

**Objective:** Build a predictive model to determine which factors influence whether a customer completes a booking.

**Workflow**
1. **Explore the data (EDA):** distributions, correlations, and class imbalance.
2. **Preprocess:** encode categorical variables, handle missing values, scale features where needed.
3. **Train a model:** Random Forest classifier with train/test split.
4. **Evaluate:** accuracy, precision, recall, F1-score, confusion matrix, and cross-validation.
5. **Interpret:** feature importance analysis to identify the main drivers of bookings.

---

## 📁 Repository Structure

```
BritishAirways_OnlineInternship/
│
├── Task1/                      # Web scraping & sentiment analysis
│   ├── task1.ipynb
│   └── data/                   # Scraped/cleaned review data
│
├── Task2/                      # Booking behavior prediction
   ├── task2.ipynb
   └── data/                  
```


---

## 🛠 Tech Stack

- **Language:** Python
- **Data handling:** pandas, NumPy
- **Scraping:** requests, BeautifulSoup
- **NLP:** NLTK / VADER / TextBlob
- **Machine learning:** scikit-learn
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **Environment:** Jupyter Notebook

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or higher
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/abolfazlaghdaee/BritishAirways_OnlineInternship.git
cd BritishAirways_OnlineInternship

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install the web app dependencies
pip install -r requirements.txt
```

### Launch the dashboard

```bash
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to explore the dashboard. The API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

The dashboard reads the included review and booking CSVs directly. It shows VADER-based review sentiment, booking completion breakdowns, searchable review excerpts, and an interactive booking-likelihood estimate from a Random Forest trained on the included booking sample. The estimate is for educational exploration only, not a live forecast.

To explore the original notebooks, install their additional analysis dependencies as needed and open the notebook for the task you want to run.


---

## 🔮 Future Improvements

- Try gradient boosting models (XGBoost, LightGBM, CatBoost) and compare results
- Handle class imbalance with SMOTE or class weighting
- Add hyperparameter tuning (GridSearchCV / Optuna)
- Apply topic modeling (LDA/BERTopic) to reviews for deeper insights
- Evaluate and calibrate the interactive booking model on a held-out test set


---

## 📄 Disclaimer

This project was created for educational purposes as part of a virtual job simulation. It is not affiliated with or endorsed by British Airways. Data used is either publicly available or provided by the simulation program.



