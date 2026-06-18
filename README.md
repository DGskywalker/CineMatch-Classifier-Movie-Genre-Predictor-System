# 🎬 CineMatch Classifier: Movie Genre Predictor System

An advanced multi-class machine learning system designed to predict movie genres by analyzing production budgets, runtimes, ratings, cast star power, and release schedules. Trained on 2,000 synthetic film records, it evaluates and compares predictions across Random Forest, XGBoost, Neural Networks (MLP), and LDA with real-time confidence scores and diagnostic metrics.

---

## 🚀 Key Features

*   📊 **Synthetic Data Generator**: Generates 2,000 movie profiles with realistic genre-specific distributions and 10% added random noise.
*   🧠 **Multi-Model Intelligence**: Computes and compares predictions from **4 different classification algorithms** simultaneously.
*   🛠️ **Feature Engineering Layer**: Extracts 5 engineered features to capture complex interactions such as season, release timing, and blockbuster potential.
*   📈 **Rich Terminal Interface**: Built using `colorama` and `tabulate` to present interactive cross-validation scores, per-class breakdowns, and a live prediction loop.
*   💾 **Diagnostic Suite**: Automatically generates 6 high-resolution visualization plots mapping performance, feature importances, and distribution metrics.

---

## 🛠️ Tech Stack & Requirements

The system relies on modern scientific Python libraries:

*   **Data Manipulation**: `pandas`, `numpy`, `scipy`
*   **Machine Learning**: `scikit-learn`, `xgboost`, `tensorflow`
*   **Visualizations**: `matplotlib`, `seaborn`
*   **UI & Formatting**: `tabulate`, `colorama`

To install the dependencies, execute:
```bash
pip install -r requirements.txt
```

---

## 📁 Project Structure

```
movie_genre_predictor/
├── main.py                    # Main script orchestrating the entire system
├── requirements.txt           # Dependencies listing
├── README.md                  # Project documentation
└── outputs/                   # Folder containing generated plots
    ├── genre_distribution.png
    ├── feature_correlation.png
    ├── model_comparison.png
    ├── confusion_matrix_all.png
    ├── feature_importance.png
    └── roc_curves.png
```

---

## 📐 Data Blueprint & Patterns

The synthetic dataset is modeled around real-world movie industry heuristics:

| Genre | Samples | Budget Range | Mean Runtime | Summer Release | Sequel Prob. |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Action** | 500 | \$80M – \$300M | 130 min | Heavily (May–Aug) | 60% |
| **Comedy** | 400 | \$20M – \$150M | 100 min | Spring/Fall | 30% |
| **Drama** | 450 | \$5M – \$100M | 150 min | Awards Season (Oct–Dec) | 10% |
| **Horror** | 350 | \$2M – \$50M | 95 min | Pre-Halloween (Sep–Oct) | 40% |
| **Sci-Fi** | 300 | \$60M – \$250M | 140 min | Summer & Holidays | 50% |

### Feature Engineering
1.  `budget_category`: Grouped into `Low` (<$50M), `Medium` ($50–150M), or `High` (>$150M).
2.  `runtime_category`: Grouped into `Short` (<100min), `Medium` (100–150min), or `Long` (>150min).
3.  `season`: Decoded from release month (`Spring`, `Summer`, `Fall`, `Winter`).
4.  `award_season`: Flagged as `1` if released during key award months (Oct–Dec), else `0`.
5.  `blockbuster_potential`: Calculated as `(budget_millions * star_power) / 100`.

---

## 📈 Model Performance & Evaluation

The system runs a **Stratified 5-Fold Cross-Validation** to calculate metrics:

```text
================================================================================
MODEL PERFORMANCE EVALUATION (5-Fold Cross Validation)
================================================================================
| Algorithm       | Accuracy   | Precision   | Recall   | F1-Score   |   Macro-AUC |
|:----------------|:-----------|:------------|:---------|:-----------|------------:|
| Random Forest   | 86.3%      | 85.7%       | 84.6%    | 84.8%      |        0.97 |
| XGBoost         | 85.6%      | 84.8%       | 84.5%    | 84.5%      |        0.97 |
| Neural Networks | 86.2%      | 85.8%       | 85.0%    | 85.1%      |        0.98 |
| LDA             | 84.9%      | 83.9%       | 84.1%    | 83.9%      |        0.98 |

🏆 Best performing algorithm: Random Forest (Accuracy: 86.3%)
```

---

## 🎬 Live Interactive Prediction Interface

Run the main script:
```bash
python3 main.py
```

### CLI Terminal Output Sample
```text
================================================================================
MOVIE GENRE PREDICTION - ALGORITHM COMPARISON
================================================================================
Movie: Budget=$150.0M | Runtime=135min | Rating=7.2 | Critic=68 | 
       Star=8.5 | Month=7 | Sequel=Yes

Algorithm           | Predicted Genre | Confidence | Status
-----------------------------------------------------------------
Random Forest       | ACTION          | 79.7%      | ✅
XGBoost             | ACTION          | 90.3%      | ✅
Neural Networks     | ACTION          | 68.4%      | ✅
LDA                 | ACTION          | 81.1%      | ✅

Genre Confidence Breakdown (Average of all models):
ACTION   | ██████████████████ 79.9%
SCI-FI   | █████ 20.0%
DRAMA    | █ 0.0%
COMEDY   | █ 0.0%
HORROR   | █ 0.0%

FINAL RECOMMENDATION: ACTION
✅ Consensus: 4/4 algorithms agree
📊 Average Confidence: 79.9%

This movie is most likely an ACTION blockbuster!
Key indicators: High budget, Strong star power, Summer release, Sequel
================================================================================
```

---

## 🎨 Diagnostic Output Descriptions (Saved to `outputs/`)

1.  `genre_distribution.png`: Sector pie chart showing the percentage of records representing each genre.
2.  `feature_correlation.png`: Coefficient matrix heatmap representing the linear correlations of raw features.
3.  `model_comparison.png`: Vertical bar plot comparing cross-validation accuracies for all four algorithms.
4.  `confusion_matrix_all.png`: Subplot grid illustrating actual versus predicted class labels on the test set.
5.  `feature_importance.png`: Horizontal bar plots sorting relative feature importances for Random Forest and XGBoost.
6.  `roc_curves.png`: One-vs-Rest ROC curves detailing class-specific AUC values for the best performing model.
