# CCFRA

> A cross-fit feature-residual adaptation core for budget-aware prediction correction

This repository provides the core implementation of **CCFRA** (Cross-fit Feature Residual Adaptation). Given a frozen base classifier and a small labeled target set, CCFRA fits a feature-level residual on out-of-fold base probabilities and mixes the corrected probabilities back with the base prediction. The mixing weight grows with the annotation budget and is capped at one half.

> The current release is a core module extracted from a complete cross-user human activity recognition pipeline. It includes class-balanced weighting, random-forest cross-fitting, probability alignment, feature-residual optimization, and the budget-aware log-probability blend. Data preprocessing, feature extraction, active-learning query selection, cross-user splits, and result aggregation should be provided by the full experimental pipeline.

---

## 1. Overview

CCFRA corrects the base classifier without replacing it. At annotation budget 0, no residual is fit and the base probabilities are returned unchanged.

### Cross-fit feature residual

When the labeled target budget `b` is positive, each labeled target row is held out exactly once. The number of folds is `min(5, b)`. A new base model is trained on the source data plus the in-fold labeled rows, and its probabilities on the held-out rows become the out-of-fold predictions. A multinomial feature residual is then fit by L-BFGS-B. The residual design matrix is the standardized target features with an intercept column. Its offset is the logarithm of the base probabilities, so the residual models the correction rather than the full classifier.

### Budget-aware blend

The residual probabilities are mixed with the base probabilities in log space. The residual weight is

```text
w = 0.5 × min(1, b / 20)
```

The weight is 0 at budget 0, reaches its maximum of 0.5 at budget 20, and stays at 0.5 for larger budgets. The final prediction is

```text
p = softmax((1 - w) × log(p_base) + w × log(p_residual))
```

---

## 2. Core Functions

| Function | Description |
|---|---|
| `class_balanced_weights` | Assigns equal total weight to each observed class |
| `make_forest` | Builds the random forest used inside each cross-fit fold |
| `fit_model` | Fits one forest on source data plus the current target rows |
| `fit_rf` | Calls `fit_model` and checks the source and target weight masses |
| `align_proba` | Aligns forest probabilities to the fixed five-class label order |
| `correction_objective` | Weighted multinomial negative log-likelihood and its gradient |
| `fit_corrector` | Optimizes the feature residual and returns corrected probabilities |
| `ccfra` | Unified entry point for one CCFRA correction at a given budget |

---

## 3. Main Hyperparameters

| Parameter | Default | Description |
|---|---:|---|
| `folds` | `min(5, b)` | Out-of-fold splits over the labeled target rows |
| shrink threshold | `20` | Budget at which the residual weight reaches its cap |
| maximum residual weight | `0.5` | Upper bound of `w = 0.5 × min(1, b / 20)` |
| `REGULARIZATION` | `1.0` | L2 penalty on the residual coefficients |
| `PROBA_EPS` | `1e-6` | Lower clip applied before taking log-probabilities |
| `OPT_OPTIONS.maxiter` | `1000` | Maximum L-BFGS-B iterations |
| `OPT_OPTIONS.gtol` | `1e-8` | Gradient tolerance of the residual optimizer |
| `OPT_OPTIONS.ftol` | `1e-12` | Function tolerance of the residual optimizer |
| predictor | `FeatureResidual` | Residual design `[features, intercept]` |

The residual objective is the class-balanced weighted negative log-likelihood plus `REGULARIZATION / 2 × ||coef||²`. Class-balanced weights give every observed class the same total mass, and the weights of one domain sum to 1.

---

## 4. Budget-Aware Blend

The blend uses only the current annotation budget and the two probability matrices. It does not retrain the residual a second time.

```text
w = 0.5 × min(1, b / 20)

p = softmax(
      (1 - w) × log(clip(p_base, 1e-6, 1))
    + w × log(max(p_residual, 1e-300))
)
```

| Budget `b` | Residual weight `w` |
|---:|---:|
| 0 | 0 |
| 5 | 0.125 |
| 10 | 0.25 |
| 20 | 0.5 |
| 40 | 0.5 |

At budget 0, `ccfra` returns `pt` directly. No cross-fit model and no residual are trained.

---

## 5. Requirements

Python 3.9 or later is recommended.

Main dependencies:

```text
numpy
pandas
scipy
scikit-learn
```

Install them with:

```bash
pip install numpy pandas scipy scikit-learn
```

A minimal `requirements.txt` may contain:

```text
numpy>=1.23
pandas>=1.5
scipy>=1.9
scikit-learn>=1.2
```

Then run:

```bash
pip install -r requirements.txt
```

---

## 6. Repository Structure

For the current core release:

```text
D/
├── CCFRA.py
├── README .md
├── ScientISST MOVE/
├── UCI HAR/
└── USC-HAD/
```

`CCFRA.py` is the extracted framework. The three dataset directories store the original sensor files. This core module does not load those files by itself. The full pipeline is responsible for windowing, 43-dimensional feature extraction, source-only standardization, and the cross-user split.

---

## 7. Input Specification

The unified function `ccfra` expects:

- `b`: current annotation budget. The residual is skipped when `b` is 0.
- `idx`: indices of the currently labeled target rows. Its length must equal `b`.
- `seed`: integer seed used by the cross-fit forest and the fold shuffle.
- `X`: target adaptation features before standardization, with one row per pool window.
- `y`: target adaptation labels aligned with `X`.
- `z`: source-scaler transformation of the labeled target features.
- `zt`: source-scaler transformation of the evaluation features.
- `pt`: base-classifier probabilities on the same evaluation rows as `zt`.
- `ctx`: a dictionary containing `ctx["rf"]`, the random-forest parameters.
- `fold`: a dictionary containing `fold["xs"]` and `fold["ys"]`, the legal source matrix and labels.

The fixed label order in this module is:

```text
gesticulate, greetings, lift, run, walk
```

`align_proba` places every forest class into this order. A class outside the five labels raises an error. `pt` and the returned probabilities both have one column per label in this order.

---

## 8. Usage Example

```python
import numpy as np

from CCFRA import ccfra

budget = 10
labeled_index = np.arange(budget)
seed = 0

# X, y are the target adaptation pool.
# z and zt are produced by a scaler fit on the source domain only.
# pt comes from the frozen base classifier on the evaluation rows.
# fold["xs"], fold["ys"] are the source features and labels.
# ctx["rf"] is the frozen random-forest configuration.
corrected = ccfra(
    b=budget,
    idx=labeled_index,
    seed=seed,
    X=X,
    y=y,
    z=z[labeled_index],
    zt=zt,
    pt=pt,
    ctx=ctx,
    fold=fold,
)

prediction = ["gesticulate", "greetings", "lift", "run", "walk"][
    int(corrected[0].argmax())
]
```

Call `ccfra` again after the labeled target set changes. Each call trains its own cross-fit forests and residual for the budget it receives. The base probability matrix `pt` must come from a model that did not train on the evaluation rows.

---

## 9. Recommended Workflow

```text
1. Build the cross-user source, adaptation, and evaluation splits.
2. Fit the feature scaler on the legal source rows only.
3. Transform the source, adaptation, and evaluation features with that scaler.
4. Train the base classifier on the source domain and the current labeled target rows.
5. Predict base probabilities on the evaluation rows.
6. Call ccfra with the labeled adaptation indices and those base probabilities.
7. Use the returned probabilities as the CCFRA prediction.
8. Repeat Steps 4–7 when the annotation budget increases.
```

The source scaler, the cross-fit training rows, and the residual labels must not include evaluation rows. At budget 0, Step 6 returns the base probabilities unchanged.

---

## 10. Reproducibility Recommendations

For reproducible comparisons:

- pass the same `seed` to the cross-fit forest and the fold shuffle;
- keep the source matrix, scaler, and forest parameters fixed within a paired comparison;
- compare CCFRA with the uncorrected base probabilities from the same model;
- do not tune the residual weight on the evaluation set;
- keep the fold count at `min(5, budget)` and the residual weight at `0.5 × min(1, budget / 20)`;
- report the residual optimizer status instead of treating a failed optimization as success.

---

## 11. Notes

1. This release contains the CCFRA correction module rather than a complete activity-recognition pipeline.
2. Windowing, feature extraction, query selection, and metric aggregation are not included.
3. The extracted module fixes the label set to the five ScientISST MOVE activity names and allocates out-of-fold probabilities with five columns.
4. `fit_corrector` can also build a bias-only design, but `ccfra` calls it with `FeatureResidual` only.
5. Every labeled target row is used once as a validation row. Validation labels of a fold are not used to train that fold's forest.
6. A failed L-BFGS-B optimization raises `RuntimeError` and does not return a corrected probability matrix.
7. Random-forest fitting inside the cross-fit uses one job and the class-balanced sample weights from `class_balanced_weights`.

---

## 12. Experimental Datasets

Raw sensor files for the three evaluation datasets are stored beside this module:

- `ScientISST MOVE/`
- `UCI HAR/`
- `USC-HAD/`

Dataset access, licensing, and usage must follow the requirements of the original data providers. The core function does not read these directories directly.

---

## 13. Citation

If this code is useful for your research, please cite the corresponding paper:

```bibtex
@article{ccfra2026,
  title   = {CCFRA: Cross-Fit Feature Residual Adaptation for Cross-User Human Activity Recognition},
  author  = {Author names},
  journal = {Journal name},
  year    = {2026}
}
```

Please update the authors, journal, volume, pages, and DOI after formal publication.

---

## 14. License

Choose an open-source license that is appropriate for the project, such as the MIT License.

Before release, verify that the licenses of the datasets, pretrained models, and third-party code are compatible with the selected repository license.
