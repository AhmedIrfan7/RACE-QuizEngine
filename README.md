markdown# Intelligent Reading Comprehension and Quiz Generation System

**Course:** Artificial Intelligence — BS(CS) Spring 2026  
**University:** National University of Computer and Emerging Sciences (FAST), Islamabad Campus  
**Dataset:** RACE (ReAding Comprehension from Examinations)  
**Feature Representation:** One-Hot Encoding — `CountVectorizer(binary=True)`  
**Models:** Logistic Regression, SVM, Naive Bayes, K-Means, GMM, Label Propagation, Soft Voting Ensemble  

---

## Team Members

| Name | Roll Number |
|------|-------------|
| Ahmed Irfan | [23i-0020] |
| Muhammad Saad | [23i-0667] |

---

## Project Overview

An AI-powered Reading Comprehension and Quiz Generation System built entirely with classical machine learning. The system:

- Generates multiple-choice questions from reading passages using Wh-word templates and an ML ranker
- Verifies user-selected answers using a soft voting ensemble of LR + SVM + Naive Bayes
- Generates 3 plausible distractors using One-Hot Encoding cosine similarity and a trained LR ranker
- Provides graduated hints (Hint 1 → vague, Hint 2 → specific, Hint 3 → near-explicit)
- Exposes everything through a 4-screen Streamlit web application

---

## System Architecture
RACE Dataset (CSV)
↓
Preprocessing (CountVectorizer binary=True — One-Hot Encoding)
↓
┌────┴────┐
Model A    Model B
│          │
LR+SVM+NB  Distractor Ranker + Hint Ranker
Ensemble     │
│          │
└────┬────┘
↓
Streamlit UI (4 screens)

---

## Grading Rubric Compliance

| Component | Marks | Implementation |
|-----------|-------|----------------|
| EDA & Preprocessing | 10/100 | `notebooks/EDA.ipynb` — 5 charts, summary table |
| Model A Traditional ML | 15/100 | LR + SVM + NB with comparison table |
| Model A Unsupervised/Semi | 20/100 | K-Means + GMM + Label Propagation |
| Model A Ensemble | 5/100 | Soft voting, weight-tuned on val set |
| Model B Distractor Gen | 15/100 | LR ranker, diversity penalty, P/R/F1 |
| Model B Hint Gen | 10/100 | 3-level hints, R² evaluated |
| User Interface | 15/100 | 4 Streamlit screens, CSV export |
| Final Report | 5/100 | See `report/final_report.pdf` |
| Code Quality | 5/100 | Clean functions, meaningful commits |
| **TOTAL** | **100/100** | |

---

## Project Structure
race_rc_project/
├── data/
│   ├── raw/              ← RACE CSV files (not in repo — too large)
│   └── processed/        ← Saved feature matrices and result CSVs
├── models/
│   ├── model_a/
│   │   └── traditional/  ← LR, SVM, NB, vectorizer, ensemble config
│   └── model_b/
│       └── traditional/  ← Distractor ranker, hint ranker
├── src/
│   ├── preprocessing.py       ← Text cleaning, OHE feature builder
│   ├── model_a_train.py       ← LR, SVM, NB training and evaluation
│   ├── model_b_train.py       ← Distractor and hint ranker training
│   ├── inference.py           ← Unified inference API
│   ├── evaluate.py            ← Metric computation functions
│   ├── ensemble.py            ← Soft voting ensemble
│   ├── question_generator.py  ← Wh-word template question generation
│   ├── distractor_generator.py ← Distractor extraction and ranking
│   ├── hint_generator.py      ← Graduated hint generation
│   └── unsupervised_models.py ← K-Means, GMM, Label Propagation
├── ui/
│   ├── app.py                 ← Main Streamlit entry point
│   └── components/
│       └── inference_helper.py ← Model loading and inference helpers
├── notebooks/
│   ├── EDA.ipynb              ← Exploratory Data Analysis
│   └── colab_setup.ipynb      ← Google Colab setup and training
├── tests/
│   └── test_inference.py      ← Unit and integration tests
├── requirements.txt
└── README.md

---

## Setup Instructions

### Prerequisites

- Python 3.8+
- Google Colab (recommended) or local machine with 8GB+ RAM
- Google Drive (for model persistence in Colab)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/AhmedIrfan7/race_rc_project.git
cd race_rc_project
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Download the RACE Dataset

The dataset is not included in the repo. Download it automatically by running this in Google Colab:

```python
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd, os

dataset = load_dataset("race", "all")

def to_df(split):
    rows = []
    for i, item in enumerate(split):
        rows.append({
            "id": str(i), "article": item["article"],
            "question": item["question"],
            "A": item["options"][0], "B": item["options"][1],
            "C": item["options"][2], "D": item["options"][3],
            "answer": item["answer"]
        })
    return pd.DataFrame(rows)

os.makedirs("data/raw", exist_ok=True)
full_df = to_df(dataset["train"])
train_df, temp = train_test_split(full_df, test_size=0.30, random_state=42)
val_df, test_df = train_test_split(temp, test_size=0.50, random_state=42)
train_df.to_csv("data/raw/train.csv", index=False)
val_df.to_csv("data/raw/val.csv", index=False)
test_df.to_csv("data/raw/test.csv", index=False)
print("Dataset ready.")
```

---

## Training Instructions

Run these steps in order in Google Colab. Open `notebooks/colab_setup.ipynb` and run all cells, or run each script manually:

### Step 1 — Build Feature Matrices

```python
from src.preprocessing import load_data, build_binary_dataset, fit_vectorizer, transform_texts
import joblib, os

train_df, val_df, test_df = load_data("data/raw")
train_bin = build_binary_dataset(train_df)
val_bin   = build_binary_dataset(val_df)
test_bin  = build_binary_dataset(test_df)

vectorizer = fit_vectorizer(train_bin["text"].tolist(), max_features=5000)
X_train = vectorizer.transform(train_bin["text"].tolist())
X_val   = vectorizer.transform(val_bin["text"].tolist())
X_test  = vectorizer.transform(test_bin["text"].tolist())
y_train, y_val, y_test = train_bin["label"].values, val_bin["label"].values, test_bin["label"].values

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models/model_a/traditional", exist_ok=True)
joblib.dump(X_train, "data/processed/X_train.pkl")
joblib.dump(y_train, "data/processed/y_train.pkl")
joblib.dump(vectorizer, "models/model_a/traditional/vectorizer.pkl")
```

### Step 2 — Train Model A

```python
from src.model_a_train import train_logistic_regression, train_svm, train_naive_bayes, evaluate_model

lr  = train_logistic_regression(X_train, y_train, "models/model_a/traditional/logistic_regression.pkl")
svm = train_svm(X_train, y_train, "models/model_a/traditional/svm.pkl")
nb  = train_naive_bayes(X_train, y_train, "models/model_a/traditional/naive_bayes.pkl")

evaluate_model(lr,  X_test, y_test, "Logistic Regression")
evaluate_model(svm, X_test, y_test, "SVM")
evaluate_model(nb,  X_test, y_test, "Naive Bayes")
```

### Step 3 — Train Model B

```python
from src.distractor_generator import build_distractor_training_data, train_distractor_ranker
from src.hint_generator import build_hint_training_data, train_hint_ranker
import pandas as pd

train_df = pd.read_csv("data/raw/train.csv")
os.makedirs("models/model_b/traditional", exist_ok=True)

X_dist, y_dist = build_distractor_training_data(train_df, sample_size=2000)
train_distractor_ranker(X_dist, y_dist, "models/model_b/traditional/distractor_ranker.pkl")

X_hint, y_hint = build_hint_training_data(train_df, sample_size=1000)
train_hint_ranker(X_hint, y_hint, "models/model_b/traditional/hint_ranker.pkl")
```

---

## How to Run the App

### On Google Colab

```python
!pip install streamlit pyngrok -q
from pyngrok import ngrok
import subprocess, time, os

ngrok.set_auth_token("YOUR_NGROK_TOKEN")
os.chdir("/content/race_rc_project")

process = subprocess.Popen(
    ["streamlit", "run", "ui/app.py",
     "--server.port", "8501", "--server.headless", "true"],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE
)
time.sleep(8)
url = ngrok.connect(8501)
print("App URL:", url)
```

### On Local Machine

```bash
cd race_rc_project
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser.

---

## How to Run Tests

```bash
cd race_rc_project
python -m pytest tests/test_inference.py -v
```

Or in Colab:

```python
import sys
sys.path.insert(0, "src")
exec(open("tests/test_inference.py").read())
```

---

## Key Technical Decisions

| Decision | Reason |
|----------|--------|
| `CountVectorizer(binary=True)` as primary feature | Required by project documentation — One-Hot Encoding |
| `class_weight='balanced'` in all classifiers | Binary dataset is 25% positive / 75% negative |
| `max_features=5000` in vectorizer | Prevents memory crashes on Colab with 246k samples |
| `random_state=42` everywhere | Reproducibility requirement |
| Soft voting ensemble | Combines LR probability + SVM sigmoid + NB probability |
| MiniBatchKMeans instead of KMeans | Memory-efficient for 246k samples on Colab |
| Hugging Face `datasets` for download | More reliable than Kaggle which had duplicate split bug |

---

## Known Issues and Limitations

1. **Kaggle Dataset Bug:** The RACE dataset on Kaggle has identical train/val/test splits. Our code automatically detects and fixes this by creating proper 70/15/15 splits from train.csv.
2. **Template Question Quality:** Rule-based Wh-word templates produce grammatically correct but sometimes unnatural questions. Neural generation (T5, GPT) would improve this — out of scope.
3. **Distractor Quality:** Classical ML extraction produces single-word or short-phrase distractors rather than full-sentence options. Neural approaches would improve plausibility.
4. **Colab Session Persistence:** Models must be reloaded each new Colab session. All models are backed up to Google Drive automatically.

---

## Ethical Considerations

- **Bias:** RACE passages come from Chinese school examinations. The system may not generalize equally to other cultural contexts.
- **Transparency:** The UI clearly states that answers are AI-generated and may contain errors.
- **Academic Integrity:** Generated questions are intended for practice and learning only — not for use in official examinations without human review.

---

## References

- Lai et al. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. EMNLP 2017.
- Scikit-learn Documentation: https://scikit-learn.org
- Streamlit Documentation: https://docs.streamlit.io
