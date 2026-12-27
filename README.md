# Project_IPSD_Census_Income_Dataset
# FT-Transformer for Income Classification on Imbalanced and Incomplete Tabular Data

Reproducible experimental pipeline evaluating **FT-Transformer** (Feature Tokenizer + Transformer; Gorishniy et al., NeurIPS 2021) against **Gaussian Naive Bayes**, **Logistic Regression**, and **Vanilla MLP** on the **UCI Adult Census Income** dataset ($N = 32,561$).

## Research Questions
* **RQ1 (Class Imbalance):** How does FT-Transformer perform on imbalanced tabular classification (~24% `>50K`) using imbalance-aware metrics (PR-AUC, ROC-AUC, validation-tuned Macro-F1)?
* **RQ2 (Missing-Value Robustness):** How robust is FT-Transformer's dedicated learnable `[Missing]` token (`missing_cat`) compared to train-only mode imputation (`mode_impute`) and train-only listwise deletion (`drop_missing_train`) on records containing `?` values ($2,399$ rows; $7.37\%$)?
* **RQ3 (Interpretability & Efficiency):** What feature interactions and dynamic attention reallocations are captured via Attention Rollout, and what is the computational trade-off relative to classical and MLP baselines?

## Repository Structure
```text
.
├── 01_eda_and_splits.ipynb          # EDA, '?' audit, and 5-seed stratified 70/10/20 splits
├── 02_baselines.ipynb               # GaussianNB, LogisticRegression, VanillaMLP (3 strategies x 5 seeds)
├── 03_ft_transformer.ipynb          # FT-Transformer (3 strategies x 5 seeds) + Attention Rollout extraction
├── 04_evaluation_and_plots.ipynb    # Paired t-tests, 300 DPI IEEE figures, error analysis, & bias audit
├── artifacts/
│   ├── splits_5seed.json            # Fixed 5-seed splits (seeds 42–46) stratified on target + missingness
│   ├── baselines_metrics.csv        # Raw per-seed baseline metrics
│   ├── ft_transformer_metrics.csv   # Raw per-seed FT-Transformer metrics
│   ├── paper_tables/                # Publication-ready CSV & LaTeX tables (Tables 1–6 + error cases)
│   └── paper_figures/               # 300 DPI figures (fig5–fig8)
├── requirements.txt
└── README.md
