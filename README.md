# 📞 Customer Query Intent Classifier

A machine learning project that classifies short customer queries into intents, so an AI calling agent for a restaurant can understand what the caller wants. It uses **CountVectorizer** and **Multinomial Naive Bayes**.

> Example: `"Hello, Table for 4 at 8 PM right now"` → **reservation**

## 🎯 Problem Statement
An AI calling agent must decide what a customer wants from one short sentence. This project predicts the intent of a query as one of six classes:

`order` · `reservation` · `query` · `complaint` · `cancel` · `greeting`

## 📂 Dataset
- File: `ai_calling_agent_dataset_1000.csv`
- Size: 1,200 rows, 5 columns
- Columns: `text`, `intent`, `time`, `food_item`, `location`
- Input feature: `text`. Target: `intent`.

## ⚙️ Approach
1. **Load data** with Pandas.
2. **Split** into 75% train (900) and 25% test (300) with `random_state=37`.
3. **Vectorize** the text with `CountVectorizer`, which gives 63 word features.
4. **Train** a `MultinomialNB` classifier.
5. **Combine** both steps in a scikit-learn `Pipeline` so raw text goes in and an intent comes out.
6. **Evaluate** with accuracy, a confusion matrix and a classification report.

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

model = Pipeline([
    ("v", CountVectorizer()),
    ("mnb", MultinomialNB())
])
model.fit(x_train, y_train)
model.predict(["Reserve a table tonight"])   # -> ['reservation']
```

## 📊 Results
| Metric | Score |
|---|---|
| Train accuracy | 99.1% |
| Test accuracy | **99%** |

| Intent | Precision | Recall | F1 |
|---|---|---|---|
| cancel | 0.95 | 1.00 | 0.97 |
| complaint | 1.00 | 1.00 | 1.00 |
| greeting | 1.00 | 1.00 | 1.00 |
| order | 1.00 | 1.00 | 1.00 |
| query | 1.00 | 1.00 | 1.00 |
| reservation | 1.00 | 0.94 | 0.97 |

Only **3 of 300** test queries were misclassified: reservation predicted as cancel.

## 🛠️ Tech Stack
Python · Pandas · scikit-learn · Jupyter Notebook

## ▶️ How to Run
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install pandas scikit-learn jupyter
jupyter notebook customer_query_classification.ipynb
```
Update the CSV path in the notebook to match your local file location.

## ⚠️ Limitations and Next Steps
- The dataset is small and templated, so the high accuracy may not carry over to messy real-world speech.
- Try TF-IDF, n-grams, Logistic Regression or Linear SVM.
- Test on noisy or misspelled inputs, such as "can you comw tomorrow".
- Deploy as a simple API or a Streamlit demo.

## 👤 Author
**[YOUR NAME]**: [LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)
