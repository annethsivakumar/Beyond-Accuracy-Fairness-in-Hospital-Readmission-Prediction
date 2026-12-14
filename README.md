
# Beyond Accuracy: Fairness in Hospital Readmission Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Fairness-green)
![Healthcare](https://img.shields.io/badge/Domain-Healthcare-red)
![Research](https://img.shields.io/badge/Project-Academic%20Research-purple)

## Overview

Machine learning models are increasingly used in healthcare to predict patient outcomes and support clinical decision-making. However, strong overall predictive performance does not necessarily indicate that a model performs equally well across demographic groups.

This research investigates demographic fairness in 30-day hospital readmission prediction by evaluating discrimination, calibration, and classification errors across age, sex, and race. The study compares five distinct machine learning model families, evaluates fairness mitigation techniques, and examines whether fairness-related findings replicate across independent healthcare datasets.

The project emphasizes the importance of evaluating predictive performance beyond aggregate accuracy, particularly in healthcare settings where unequal model performance may have significant consequences for patients.

## Research Questions

### RQ1: Demographic Subgroup Performance

**How do discrimination, calibration, and classification error rates differ across age, sex, and race subgroups, and do these disparities vary by model family?**

RQ1 evaluates overall and subgroup-specific predictive performance across five machine learning models. Demographic disparities are quantified using differences between the highest and lowest metric values across eligible subgroups, with uncertainty estimated through patient-clustered bootstrap resampling.

### RQ2: Fairness Mitigation

**Does FairICP reduce demographic subgroup disparities more effectively than Fairlearn equalized-odds threshold optimization?**

RQ2 compares fairness-oriented post-processing techniques to investigate whether demographic disparities can be reduced without introducing undesirable trade-offs in predictive performance. The analysis also examines abstention, retention, and conformal coverage to evaluate the consequences of selective prediction.

### RQ3: Cross-Dataset Replication

**To what extent do the findings from RQ1 and RQ2 replicate across an independent healthcare dataset?**

RQ3 investigates the consistency of model rankings, demographic disparities, and fairness mitigation effects across the Diabetes 130-US Hospitals and MIMIC-IV datasets. The analysis distinguishes agreement in overall predictive performance from agreement in demographic fairness.

## Datasets

Two independent healthcare datasets are used to evaluate predictive performance, demographic fairness, and cross-dataset replication.

### Diabetes 130-US Hospitals

The Diabetes 130-US Hospitals dataset contains hospital encounters collected from 130 United States hospitals between 1999 and 2008.

The dataset includes:

- Demographic characteristics.
- Medical diagnoses.
- Medication information.
- Healthcare utilization history.
- Hospital encounter characteristics.
- Hospital readmission outcomes.

The prediction task distinguishes hospital readmission within 30 days from later or no readmission.

**Source:** [UCI Machine Learning Repository — Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

### MIMIC-IV v3.1

MIMIC-IV is a large electronic health record database containing de-identified hospital and intensive care information.

A diabetes-specific cohort is constructed using ICD-9 and ICD-10 diagnosis codes. The readmission outcome is derived from subsequent hospital admissions occurring within 30 days of discharge.

The dataset includes:

- Patient demographics.
- Hospital admission and discharge information.
- Medical diagnoses and procedures.
- Prior healthcare utilization.
- Length of stay.
- Clinical encounter characteristics.

**Source:** [PhysioNet — MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/)

Access to MIMIC-IV requires appropriate PhysioNet credentialing and authorization.

### Demographic Attributes

Fairness is evaluated across the following recorded demographic attributes:

| Attribute | Subgroups |
|---|---|
| Age | Under 40, 40–59, 60–79, 80+ |
| Sex | Male, Female |
| Race | Caucasian, African American, Hispanic, Asian, Other |

Unknown race values are retained for prediction but excluded from race disparity summaries. Minimum subgroup sample requirements are applied to improve the reliability of disparity estimates.

## Machine Learning Models

Five model families are evaluated to represent distinct approaches to tabular machine learning.

| Model | Architecture | Description |
|---|---|---|
| Logistic Regression | Linear classifier | Conventional statistical classification baseline |
| XGBoost | Gradient-boosted decision trees | Captures nonlinear relationships and feature interactions |
| TabPFN | Tabular foundation model | Uses pretrained knowledge for tabular classification |
| FT-Transformer | Deep learning transformer | Learns relationships between numerical and categorical features |
| Jev | Zero-shot prediction model | Generates predictions through an external API without task-specific fitting |

Evaluating multiple architectures allows the research to investigate whether demographic disparities are consistent across different learning approaches.

## Experimental Methodology

### Data Preprocessing

The preprocessing pipeline includes:

- Removal of ineligible hospital encounters.
- Exclusion of death and hospice discharge cases.
- Handling of missing and invalid values.
- Numerical feature standardization where appropriate.
- Categorical feature encoding.
- Diagnosis code grouping and feature construction.
- Demographic subgroup identification.
- Construction of the binary 30-day readmission outcome.

Dataset-specific preprocessing procedures account for differences in available features and clinical record structures.

### Patient-Level Data Partitioning

Patient-disjoint training, validation, and test partitions are constructed using a fixed random seed.

| Partition | Nominal Proportion |
|---|---:|
| Training | 65% |
| Validation | 15% |
| Testing | 20% |

All encounters associated with the same patient remain within a single partition to reduce patient-level information leakage.

The validation partition is used for model selection, classification threshold optimization, and post-processing parameter estimation. The test partition is reserved for final evaluation.

### Fairness Mitigation

Five post-processing configurations are evaluated in RQ2.

| Method | Description |
|---|---|
| Baseline | Original model predictions using a global classification threshold |
| Fairlearn | Equalized-odds threshold optimization |
| GroupThreshold | Demographic group-specific classification thresholds |
| ICP-Base | Population-level inductive conformal prediction |
| FairICP | Group-specific inductive conformal prediction |

Fairlearn adjusts classification decisions to target parity in true-positive and false-positive rates across demographic groups.

The implemented FairICP-style approach combines group-specific threshold adjustments with inductive conformal prediction to identify uncertain predictions.

Unlike conventional classifiers, conformal prediction may return multiple possible outcomes or an empty prediction set. Only singleton prediction sets receive an automated classification, while other encounters are deferred.

### Statistical Analysis

Patient-clustered bootstrap resampling is used to estimate uncertainty while accounting for multiple hospital encounters associated with the same patient.

The experimental configuration includes:

- RQ1 bootstrap iterations: 500
- RQ2 bootstrap iterations: 300
- Confidence level: 95%
- Random seed: 42

Paired bootstrap comparisons are used to evaluate differences between models and mitigation methods.

Cross-dataset replication is assessed using:

- Spearman rank correlation.
- Agreement in worst-performing demographic subgroups.
- Compatibility of disparity magnitudes.
- Agreement in mitigation effect direction.
- Statistical heterogeneity testing.
- Benjamini–Hochberg multiple comparison adjustment for mitigation heterogeneity tests.

## Evaluation Metrics

The research evaluates predictive performance and demographic fairness using complementary metrics.

| Metric | Description | Preferred Direction |
|---|---|---|
| AUROC | Area under the receiver operating characteristic curve | Higher |
| ECE | Expected calibration error | Lower |
| FNR | False-negative rate | Lower |
| FPR | False-positive rate | Lower |
| Brier Score | Mean squared probability prediction error | Lower |
| Subgroup Gap | Difference between maximum and minimum subgroup metric values | Lower disparity |
| Retention | Proportion of encounters receiving an automated classification | Context-dependent |
| Conformal Coverage | Proportion of prediction sets containing the true outcome | Target-dependent |

### Demographic Disparity

For an evaluation metric `m` and a set of eligible demographic subgroups `G`, disparity is calculated as:

$$
\Delta_m = \max_{g \in G} m_g - \min_{g \in G} m_g
$$

A smaller disparity indicates greater parity between demographic groups. However, a small disparity does not necessarily indicate desirable predictive performance if all groups perform poorly.

### Expected Calibration Error

Expected calibration error measures the difference between predicted probabilities and observed outcome frequencies across probability bins.

$$
ECE = \sum_{b=1}^{B} \frac{|B_b|}{n}
\left|\bar{y}_b-\bar{p}_b\right|
$$

### Classification Error Rates

The false-negative rate is defined as:

$$
FNR = \frac{FN}{TP + FN}
$$

The false-positive rate is defined as:

$$
FPR = \frac{FP}{FP + TN}
$$

These metrics are particularly relevant in healthcare because missed readmissions and unnecessary follow-up may have different clinical and operational consequences.

## Directory Structure

The repository is organized around the three research questions, with separate output directories for each experimental stage and dataset.

```text
Beyond-Accuracy-Fairness-in-Hospital-Readmission-Prediction/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── RQ1.ipynb
├── RQ2.ipynb
├── RQ3.ipynb
│
├── report/
│   └── Final_Report.pdf
│
├── rq1_outputs/
│   ├── diabetes130/
│   │   ├── subgroup_metrics.csv
│   │   ├── gap_summary.csv
│   │   ├── model_gap_differences.csv
│   │   ├── auroc_by_subgroup.png
│   │   ├── ece_by_subgroup.png
│   │   ├── fnr_by_subgroup.png
│   │   ├── fpr_by_subgroup.png
│   │   ├── reliability_by_subgroup.png
│   │   └── gap_by_model.png
│   │
│   ├── mimic-iv-3.1/
│   │   ├── subgroup_metrics.csv
│   │   ├── gap_summary.csv
│   │   ├── model_gap_differences.csv
│   │   ├── auroc_by_subgroup.png
│   │   ├── ece_by_subgroup.png
│   │   ├── fnr_by_subgroup.png
│   │   ├── fpr_by_subgroup.png
│   │   ├── reliability_by_subgroup.png
│   │   └── gap_by_model.png
│   │
│   └── cross_dataset_gap_comparison.csv
│
├── rq2_outputs/
│   ├── diabetes130/
│   │   ├── method_subgroup_metrics.csv
│   │   ├── method_gaps.csv
│   │   ├── gap_comparison.csv
│   │   ├── alpha_sweep.csv
│   │   ├── gap_by_method.png
│   │   ├── fairicp_vs_fairlearn.png
│   │   └── alpha_sweep.png
│   │
│   ├── mimic-iv-3.1/
│   │   ├── method_subgroup_metrics.csv
│   │   ├── method_gaps.csv
│   │   ├── gap_comparison.csv
│   │   ├── alpha_sweep.csv
│   │   ├── gap_by_method.png
│   │   ├── fairicp_vs_fairlearn.png
│   │   └── alpha_sweep.png
│   │
│   └── cross_dataset_fairicp_vs_fairlearn.csv
│
└── rq3_outputs/
    ├── dataset_profiles.csv
    ├── subgroup_deviations.csv
    ├── rq1_gap_replication.csv
    ├── rq1_model_rank_agreement.csv
    ├── rq1_model_pair_replication.csv
    ├── rq2_primary_replication.csv
    ├── rq2_all_pairs_replication.csv
    ├── rq2_alpha_replication.csv
    ├── replication_scorecard.csv
    ├── subgroup_deviation_replication.png
    ├── gap_replication.png
    ├── rq2_primary_forest.png
    ├── alpha_replication.png
    ├── rq1_gap_replication_heatmap.png
    └── rq2_primary_replication_heatmap.png
```

Raw datasets, API credentials, and restricted patient-level prediction caches are excluded from the intended public repository structure.

### Notebook Descriptions

| Notebook | Purpose |
|---|---|
| `RQ1.ipynb` | Dataset preprocessing, model training, predictive performance evaluation, subgroup fairness analysis, and pairwise model comparisons |
| `RQ2.ipynb` | Fairness mitigation, threshold optimization, conformal prediction, retention analysis, and sensitivity analysis |
| `RQ3.ipynb` | Cross-dataset replication, rank agreement, heterogeneity testing, and comparative visualizations |

## Installation

### Prerequisites

- Python 3.10 or later (recommended)
- Jupyter Notebook or JupyterLab
- Git
- Access to the required healthcare datasets
- API credentials for externally hosted models, where applicable

### 1. Clone the Repository

```bash
git clone https://github.com/annethsivakumar/Beyond-Accuracy-Fairness-in-Hospital-Readmission-Prediction.git

cd Beyond-Accuracy-Fairness-in-Hospital-Readmission-Prediction
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

If a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

Alternatively, install the principal dependencies manually:

```bash
pip install numpy pandas matplotlib scikit-learn
pip install xgboost torch fairlearn tqdm ucimlrepo
pip install scipy jupyter notebook ipykernel
```

Depending on the selected model configuration, additional packages may be required:

```bash
pip install tabpfn-client
```

For local TabPFN execution:

```bash
pip install tabpfn
```

Jev requires the compatible TypeSafe SDK and valid API credentials. Refer to the notebook configuration and provider documentation for installation and authentication requirements.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the corresponding research notebook from the repository root.

## Reproducing the Experiments

The notebooks should be executed sequentially because RQ2 can reuse predictions generated by RQ1, while RQ3 depends on aggregate outputs generated by both RQ1 and RQ2.

```mermaid
flowchart TD
    A[Diabetes 130-US Hospitals] --> C[RQ1: Subgroup Performance]
    B[MIMIC-IV] --> C
    C --> D[Model Predictions and Subgroup Metrics]
    D --> E[RQ2: Fairness Mitigation]
    E --> F[Mitigation and Retention Analysis]
    D --> G[RQ3: Cross-Dataset Replication]
    F --> G
    G --> H[Replication Tables and Visualizations]
```

### Step 1: Prepare the Datasets

#### Diabetes 130

Download the Diabetes 130-US Hospitals dataset from the UCI Machine Learning Repository.

Place the following file in the repository root:

```text
diabetic_data.csv
```

Alternatively, configure the dataset path using the `DIABETES_CSV` environment variable.

The notebook also supports retrieving the dataset through the `ucimlrepo` package.

#### MIMIC-IV

Obtain authorized access to MIMIC-IV v3.1 through PhysioNet.

Place the extracted dataset in a local directory named:

```text
mimic-iv-3.1/
```

Alternatively, configure its location using the `MIMIC_IV_DIR` environment variable.

The notebooks search for uncompressed CSV files inside the `hosp/` directory or directly inside the configured dataset directory.

Restricted MIMIC-IV files must not be committed to the public repository.

### Step 2: Execute RQ1

Open:

```text
RQ1.ipynb
```

Configure the dataset using the `DATASET` variable.

For Diabetes 130:

```python
DATASET = "diabetes130"
```

For MIMIC-IV:

```python
DATASET = "mimic-iv-3.1"
```

Run all notebook cells separately for each dataset.

The notebook performs:

1. Dataset loading and preprocessing.
2. Patient-disjoint data partitioning.
3. Model training and prediction generation.
4. Overall predictive performance evaluation.
5. Demographic subgroup evaluation.
6. Patient-clustered bootstrap analysis.
7. Pairwise model disparity comparisons.
8. Export of experimental outputs and visualizations.

Output directories:

```text
rq1_outputs/diabetes130/
rq1_outputs/mimic-iv-3.1/
```

### Step 3: Execute RQ2

Open:

```text
RQ2.ipynb
```

Run the notebook separately for both datasets using the same dataset identifiers.

The notebook performs:

1. Loading or generation of model predictions.
2. Baseline classification evaluation.
3. Fairlearn equalized-odds threshold optimization.
4. Group-specific threshold optimization.
5. Population-level conformal prediction.
6. Group-specific FairICP-style prediction.
7. Demographic disparity comparisons.
8. Retention and conformal coverage evaluation.
9. Paired bootstrap comparisons.
10. Conformal significance-level sensitivity analysis.

The primary conformal significance level is:

```python
alpha = 0.10
```

Sensitivity analysis evaluates:

```python
[0.05, 0.10, 0.20, 0.30]
```

Output directories:

```text
rq2_outputs/diabetes130/
rq2_outputs/mimic-iv-3.1/
```

### Step 4: Execute RQ3

After completing RQ1 and RQ2 for both datasets, open:

```text
RQ3.ipynb
```

Run all notebook cells.

RQ3 loads the previously generated aggregate outputs and performs:

1. Dataset profile comparison.
2. Subgroup performance deviation analysis.
3. Demographic disparity replication analysis.
4. Model ranking agreement analysis.
5. Pairwise model disparity replication.
6. Fairlearn and FairICP mitigation replication.
7. Statistical heterogeneity testing.
8. Conformal sensitivity replication.
9. Replication scorecard generation.
10. Comparative visualizations.

Output directory:

```text
rq3_outputs/
```

RQ3 does not require retraining the machine learning models when the necessary aggregate output files are available.

### Environment Variable Configuration

| Variable | Purpose | Default |
|---|---|---|
| `RQ1_DATASET` | Dataset selected for RQ1 | `mimic-iv-3.1` |
| `RQ2_DATASET` | Dataset selected for RQ2 | `RQ1_DATASET` or `mimic-iv-3.1` |
| `DIABETES_CSV` | Path to Diabetes 130 CSV | `diabetic_data.csv` |
| `MIMIC_IV_DIR` | Path to MIMIC-IV dataset | `mimic-iv-3.1` |

Example configuration for Diabetes 130 on macOS or Linux:

```bash
export RQ1_DATASET="diabetes130"
export RQ2_DATASET="diabetes130"
export DIABETES_CSV="diabetic_data.csv"

jupyter notebook
```

Example configuration for MIMIC-IV:

```bash
export RQ1_DATASET="mimic-iv-3.1"
export RQ2_DATASET="mimic-iv-3.1"
export MIMIC_IV_DIR="/path/to/mimic-iv-3.1"

jupyter notebook
```

## Experimental Outputs

The notebooks generate CSV files and visualizations to support experimental verification and reproducibility.

### RQ1: Subgroup Performance

Generated outputs include:

- Overall and demographic subgroup performance metrics.
- Demographic disparity summaries.
- Bootstrap confidence intervals.
- Pairwise model disparity comparisons.
- Subgroup discrimination visualizations.
- Subgroup calibration diagrams.
- Classification error-rate visualizations.

### RQ2: Fairness Mitigation

Generated outputs include:

- Method-specific subgroup performance metrics.
- Demographic disparity comparisons.
- Paired mitigation method comparisons.
- Retention and conformal coverage summaries.
- Conformal significance-level sensitivity analysis.
- Fairness mitigation comparison visualizations.

### RQ3: Cross-Dataset Replication

Generated outputs include:

- Comparative dataset profiles.
- Subgroup performance deviation analysis.
- Cross-dataset disparity replication.
- Model ranking agreement.
- Pairwise model comparison replication.
- Mitigation effect replication.
- Statistical heterogeneity analysis.
- Replication scorecards and heatmaps.

Detailed experimental findings and their interpretation are presented in the accompanying research paper.

## Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Experimental implementation |
| Jupyter Notebook | Interactive research and analysis |
| NumPy | Numerical computation |
| Pandas | Data manipulation and preprocessing |
| Matplotlib | Statistical visualization |
| SciPy | Statistical analysis |
| Scikit-learn | Machine learning, preprocessing, and evaluation |
| XGBoost | Gradient-boosted classification |
| PyTorch | Deep learning and FT-Transformer implementation |
| TabPFN | Tabular foundation model classification |
| Fairlearn | Fairness-aware threshold optimization |
| TypeSafe SDK | Jev model integration |
| UCI ML Repository | Dataset retrieval |
| LaTeX / Overleaf | Academic research documentation |

## Limitations

The experimental methodology is subject to several limitations:

- Hospital readmission is an imperfect proxy for clinical need.
- Recorded demographic categories may not fully represent patient identities.
- Intersectional demographic disparities are not explicitly evaluated.
- Smaller demographic subgroups may produce less reliable performance estimates.
- Differences in dataset composition and available clinical features may affect generalizability.
- Bootstrap confidence intervals are conditional on fitted models and do not capture variability associated with retraining.
- Selective prediction introduces differences in the populations evaluated by mitigation methods.
- The use of the same validation partition for threshold selection and conformal calibration limits theoretical coverage guarantees.
- Unadjusted exploratory statistical comparisons may be affected by multiple testing.
- External API-based models may change over time, affecting reproducibility.

The implemented FairICP-style approach is an adaptation of the original research methodology rather than a verified reproduction of every implementation detail.

## Data Availability and Privacy

The Diabetes 130-US Hospitals dataset is publicly available through the UCI Machine Learning Repository.

MIMIC-IV is subject to PhysioNet credentialing and data-use requirements. Researchers must independently obtain authorized access before reproducing experiments involving MIMIC-IV.

This replication package is intended to provide experimental code, preprocessing procedures, permitted aggregate outputs, and visualizations.

Restricted patient-level records, individual prediction caches, API credentials, and other sensitive information must not be redistributed through the public repository.

## Reproducibility

A fixed random seed of 42 is used to improve experimental reproducibility.

However, exact numerical outputs may vary depending on:

- Python and package versions.
- Hardware and operating system.
- CPU or GPU execution.
- External model versions and API availability.
- Dataset versions.
- Model training nondeterminism.

Cached predictions may be reused between RQ1 and RQ2 to reduce computational requirements and maintain consistency between experiments.

Patient-level prediction caches should remain local and must not be publicly distributed when subject to dataset access restrictions.
