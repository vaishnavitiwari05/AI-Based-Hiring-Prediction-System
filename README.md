# 🤖 AI-Based Hiring Prediction System

A machine learning project that automates candidate screening by predicting whether a job applicant should be **Hired** or **Rejected** — based on their skills, experience, education, certifications, and salary expectations.

---

## 📌 Project Overview

Recruiters spend significant time manually reviewing resumes. This system uses classical ML algorithms combined with NLP-based text feature extraction to predict hiring decisions with high accuracy, enabling faster and more consistent candidate evaluation.

The model is trained on a dataset of **1,000 synthetic resumes** and benchmarks four classifiers to find the best-performing one for real-time predictions.

---

## 📂 Dataset

**File:** `AI-Based_Hiring_Prediction_System.csv`

| Column | Type | Description |
|---|---|---|
| `Resume_ID` | int | Unique identifier for each resume |
| `Name` | str | Candidate name |
| `Skills` | str | Technical and soft skills |
| `Experience (Years)` | int | Years of professional experience |
| `Education` | str | Highest degree (B.Sc, B.Tech, MBA, M.Tech, PhD) |
| `Certifications` | str | Professional certifications |
| `Job Role` | str | Desired job role |
| `Recruiter Decision` | str | **Target variable** — `Hire` or `Reject` |
| `Salary Expectation ($)` | int | Expected annual salary in USD |
| `Projects Count` | int | Number of completed projects |
| `AI Score (0-100)` | int | Pre-computed AI screening score (dropped during training) |

**Class Distribution:** ~812 Hire / 188 Reject (imbalanced)

---

## 🧠 ML Pipeline

```
Raw CSV  →  Data Cleaning  →  Text Feature Engineering (TF-IDF)
         →  Label Encoding (Education)  →  Feature Scaling
         →  Model Training & Evaluation  →  Best Model Selection
         →  Prediction Function
```

### Key Steps

1. **Data Cleaning** — Drop irrelevant columns (`Resume_ID`, `Name`, `AI Score`), encode target variable, handle missing values.
2. **Text Feature Engineering** — Combine `Skills`, `Certifications`, and `Job Role` into a single text field; clean with regex; vectorize using **TF-IDF** (top 100 features).
3. **Categorical Encoding** — Apply **Label Encoding** to `Education` (ordinal: B.Sc < B.Tech < MBA < M.Tech < PhD).
4. **Feature Combination** — Horizontally stack TF-IDF sparse matrix with numerical features using `scipy.sparse.hstack`.
5. **Train-Test Split** — 80/20 split with stratification to preserve class balance.
6. **Feature Scaling** — Apply **StandardScaler** to numerical columns (required for Logistic Regression, SVM, KNN).
7. **Model Training & Evaluation** — Train and compare 4 classifiers using accuracy and classification report.

---

## 🤖 Models Compared

| Model | Description |
|---|---|
| **Logistic Regression** | Linear probabilistic classifier; fast and interpretable |
| **Random Forest** | Ensemble of 100 decision trees; robust to noise and imbalance |
| **SVM (RBF Kernel)** | Margin-maximising classifier for non-linear boundaries |
| **KNN (k=5)** | Distance-based classifier; no training phase |

The **best-performing model** is selected automatically and used for predictions.

---

## ⚙️ How to Run

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

### Run the Notebook

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/ai-hiring-prediction-system.git
   cd ai-hiring-prediction-system
   ```

2. Place the dataset CSV in the project directory (or update the path inside the notebook).

3. Open the notebook:
   ```bash
   jupyter notebook ai-based-hiring-prediction-system.ipynb
   ```

4. Run all cells sequentially (Kernel → Restart & Run All).

---

## 🔍 Prediction Function

After training, you can predict outcomes for new candidates:

```python
result = predict_hiring(
    skills="Python Machine Learning TensorFlow",
    experience=7,
    education="M.Tech",
    certifications="AWS Certified",
    projects_count=8,
    salary_expectation=90000
)
print(result)
# {'prediction': 'Hire', 'probability': 0.9423}
```

**Parameters:**

| Parameter | Type | Example |
|---|---|---|
| `skills` | str | `"Python SQL Machine Learning"` |
| `experience` | int | `5` |
| `education` | str | `"B.Tech"` / `"M.Tech"` / `"PhD"` |
| `certifications` | str | `"AWS Certified TensorFlow"` |
| `projects_count` | int | `6` |
| `salary_expectation` | int | `75000` |

---

## 📊 Results

Model performance is evaluated using:
- **Accuracy Score**
- **Classification Report** (Precision, Recall, F1-Score for both Hire/Reject classes)
- **Bar Chart** comparing all models visually

> The best model (typically **Random Forest**) handles the combination of TF-IDF text features and numerical features most effectively, while being robust to the class imbalance in the dataset.

---

## 📁 Project Structure

```
ai-hiring-prediction-system/
│
├── ai-based-hiring-prediction-system.ipynb   # Main notebook
├── AI-Based_Hiring_Prediction_System.csv     # Dataset
└── README.md                                 # Project documentation
```

---

## 🛠️ Tech Stack

- **Python 3**
- **Pandas & NumPy** — Data manipulation
- **Scikit-learn** — ML models, preprocessing, evaluation
- **SciPy** — Sparse matrix operations
- **Matplotlib & Seaborn** — Visualization
- **TF-IDF Vectorizer** — NLP feature extraction

---

## 📌 Key Concepts Demonstrated

- Binary classification on mixed (text + numerical) features
- NLP preprocessing and TF-IDF vectorization
- Label encoding for ordinal categorical data
- Sparse matrix feature combination
- Feature scaling for distance/gradient-based models
- Stratified train-test split
- Multi-model benchmarking and best-model selection

---

## 🙋 Author

**Vaishnavi Tiwari**


---

