# Conformal Student Performance Prediction & Hybrid Course Recommendation

A hybrid course recommendation and student grade prediction pipeline built on the **MOOCCubeX2** educational dataset. The system combines dense semantic embeddings from **`intfloat/multilingual-e5-base`** (encoder-based Transformer) for cold-start retrieval with **XGBoost** classification and **Cross-Conformal Prediction (APS)** to provide statistically valid uncertainty guarantees.

## Key Technical Highlights
* **Large-Scale Data Engineering:** Streamed and aggregated ~10M raw student-problem interaction logs via SQLite into a clean dataset of **3,916 active enrollments** (1,791 students, 425 courses).
* **Leakage-Free Feature Engineering:** Constructed 44 behavioral and historical prior features using **Leave-One-Out (LOO)** encoding to strictly prevent target leakage, and identified a **Top-8** feature subset that preserves predictive performance.
* **Model Benchmarking & Statistical Validation:** Evaluated 6 classifiers (XGBoost, Random Forest, Gradient Boosting, Decision Tree, Logistic Regression, KNN) across 36 configurations and multiple random seeds using paired t-tests (p < 0.05).
  * **Binary Classification (Pass / Fail):** `93.62%` Accuracy, `0.9852` ROC-AUC (XGBoost, Top-8).
  * **3-Class Classification (Fail / Pass / Distinction):** `91.07%` Accuracy, `0.9820` ROC-AUC (XGBoost, All-44).
* **Uncertainty Quantification:** Implemented 5-fold **Cross-Conformal APS** (alpha = 0.10), achieving **97.58% empirical coverage** (exceeding the 90% formal guarantee) with an average prediction set size of `1.34` classes, further calibrated via **Temperature Scaling** (`1.04` avg set size at `93.88%` coverage).
* **3-Mode Hybrid Recommender:** Supports Cold-Start semantic search (English & Chinese queries via `multilingual-e5-base` cosine similarity), Personalized User Profile recommendations, and Hybrid weighted ranking.

## Repository Structure
* `data_preprocessing.ipynb` — JSON streaming into SQLite, grade calculation, active cohort filtering, and behavioral feature aggregation.
* `modeling_and_conformalprediction.ipynb` — Feature importance selection, 36-experiment model benchmark, 5-fold Cross-Conformal APS, Temperature Scaling, and multi-seed statistical testing.
* `recommendation_demo.ipynb` — End-to-end inference pipeline combining `intfloat/multilingual-e5-base` embeddings with XGBoost and conformal prediction sets.
* `requirements.txt` — Python dependencies.
