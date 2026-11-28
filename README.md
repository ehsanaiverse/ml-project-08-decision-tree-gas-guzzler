# Project 08: Can a Decision Tree Learn a Tax Law? The U.S. Gas Guzzler Tax

This project uses decision trees for an imbalanced binary classification problem: which passenger cars are subject to the U.S. Gas Guzzler Tax? A one-split tree rediscovers the legal limit of 22.5 MPG almost exactly. This is **Project 8 of 15** in my Machine Learning portfolio, which uses one dataset throughout.

![MPG distributions](results/figures/chart1_mpg_distributions.png)

## 1. Project Overview

| | |
|---|---|
| **Question** | Can a decision tree learn the Gas Guzzler Tax rule by itself? (Since 1991, passenger cars with an *unadjusted* combined fuel economy below **22.5 MPG** are taxed; pickups, vans and SUVs are not.) |
| **Target** | `is_guzzler` = 1 if `guzzler` is "G", "T" or "S" (see below), otherwise 0 |
| **Models** | DummyClassifier and three `DecisionTreeClassifier(class_weight="balanced")` models: **A** adjusted MPG, **B** specs only, **C** unadjusted (law) MPG |
| **Tuning** | `max_depth` 1-15 and cost-complexity pruning (`ccp_alpha`), with 5-fold group cross-validation on the training data only |
| **Metrics** | Recall, precision, F1, balanced accuracy, PR-AUC (and accuracy, to show why it is misleading) |
| **Tools** | Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook |
| **Notebook** | [`notebooks/08_decision_tree_gas_guzzler.ipynb`](notebooks/08_decision_tree_gas_guzzler.ipynb) |

## 2. Dataset

- **Source:** U.S. EPA and U.S. DOE, [FuelEconomy.gov](https://www.fueleconomy.gov/feg/download.shtml)
- **File:** `vehicles.csv.zip`, downloaded on 28 Nov 2026 (50,744 rows x 84 columns)
- **Used here:** 20,361 **passenger cars** (every `VClass` except pickups, vans, SUVs and special purpose vehicles), conventional gasoline, model years 1991-2026. 2027 is excluded because it is incomplete.
- **`guzzler` codes:**

  | Code | Cars | Years | Handling |
  |---|---|---|---|
  | empty | 17,916 | | not a guzzler (0) |
  | G | 1,798 | 1998-2026 | guzzler (1) |
  | T | 632 | 1991-2003 | guzzler (1) |
  | **S (undocumented)** | 15 | 1998-2005 | **guzzler (1)**: all 15 have "GUZZLER" in their engine description (Viper, Ferrari 360, Crown Victoria Police...) |

- **Class balance:** 2,445 guzzlers (**12.0%**), a strongly imbalanced problem.
- **Features:**
  - **Model A:** `comb08`, `city08`, `highway08` (adjusted MPG).
  - **Model B:** `displ`, `cylinders`, `year`, `drive_group` (FWD / RWD / AWD-4WD), `VClass` (car classes), `is_turbo`, `make_group` (top 20 + Other). No MPG at all.
  - **Model C:** `unadjusted_comb` = 1 / (0.55 / `UCity` + 0.45 / `UHighway`), EPA's 55% city / 45% highway mix of the raw test values, which the law uses.
- **License:** public domain (U.S. government data). This project is not endorsed by EPA or DOE.

The full dataset is not stored in this repository. Download it with `python src/download_data.py`. A 500-row sample is included in `data/sample/`. See [`data/README.md`](data/README.md).

## 3. Key Concepts (in simple words)

| Concept | What it means |
|---|---|
| **Decision tree** | Predicts with a series of yes/no questions ("Is MPG <= 22.3?"), like a flowchart. |
| **Gini impurity** | How mixed a group is: 0 = pure (one class), 0.5 = a 50/50 mix. The tree chooses the split that reduces impurity the most. |
| **Entropy** | The same idea, measured with logarithms (0 = pure, 1 = 50/50). |
| **max_depth** | The maximum number of questions in a row. Small = simple tree; large = complex tree that can overfit. |
| **Pruning (`ccp_alpha`)** | Cost-complexity pruning removes branches that add little purity for their size. A larger `ccp_alpha` gives a smaller tree. |
| **Overfitting** | The tree memorises the training data: the training score rises but the validation score does not. |
| **`class_weight="balanced"`** | Gives the rare class (guzzlers) more weight, so the tree does not ignore it. |
| **Why accuracy misleads** | 88% of cars are not guzzlers, so "always no" is about 88-92% accurate but finds none. |
| **Recall / Precision / F1** | Recall: share of real guzzlers found. Precision: share of flagged cars that really are guzzlers. F1: their balance. |
| **Balanced accuracy** | The average recall of both classes; "always no" scores 0.5. |
| **PR-AUC** | Average precision over all thresholds; a random model scores the guzzler share. |
| **Feature importance** | How much each feature reduced impurity across the tree (sums to 1). |

## 4. Steps

1. **Load** and **clean** the data: replace `""` and `-1` with `NaN`.
2. **Filter** to passenger cars, conventional gasoline, 1991-2026.
3. **Inspect all `guzzler` codes**, handle the unknown "S", create `is_guzzler`, and check the class balance.
4. **Create the features** for Models A, B and C (incl. unadjusted combined MPG).
5. **Split** by `baseModel` (80/20, `random_state=42`): 15,929 training cars (2,078 guzzlers, 13.0%) and 4,432 test cars (**367 guzzlers**, 8.3%).
6. **Tune `max_depth`** (1-15) for each model with 5-fold group CV on the training data (F1).
7. **Prune Model B** with `ccp_alpha` (25 values from the pruning path), with group CV.
8. **Evaluate** all models once on the test set.
9. **Read the learned rules:** a small Model C tree and its threshold; Model B's feature importance.

## 5. Leakage Control

| Excluded column | Why it leaks |
|---|---|
| `eng_dscr` | free-text engine notes; many guzzlers are literally marked **"GUZZLER"** (used only once, to check the "S" code, never as an input) |
| `model` | the model name identifies specific performance cars that are always guzzlers |

## 6. Results

### Tuning on the training data (5-fold group CV)

| Model | Best max_depth | Training F1 | CV F1 |
|---|---|---|---|
| A: adjusted MPG | 3 | 0.967 | 0.965 |
| B: specs only | 14 | 0.897 | 0.721 |
| C: unadjusted MPG | 3 | 0.995 | 0.993 |

![max_depth sweep](results/figures/chart2_max_depth_sweep.png)

Models A and C need only a few splits and do not overfit. Model B's training F1 rises with depth while its CV F1 stays near 0.72: that is **overfitting**.

![Pruning curve](results/figures/chart3_pruning_curve.png)

Pruning Model B cut the tree from **529 to 186 leaves** and slightly improved CV F1 (0.721 -> **0.732**). Heavier pruning (38 leaves) lowered it to about 0.70. (The x-axis uses a symlog scale to show 0; the empty negative part has no meaning.)

### Test results (4,432 cars of unseen car models, 367 guzzlers)

| Model | Recall | Precision | F1 | Balanced accuracy | PR-AUC | Accuracy |
|---|---|---|---|---|---|---|
| Dummy (always "not guzzler") | 0.000 | 0.000 | 0.000 | 0.500 | 0.083 | 0.917 |
| A: adjusted MPG (depth 3) | 0.997 | 0.901 | 0.947 | 0.994 | 0.975 | 0.991 |
| B: specs only (pruned, 186 leaves) | 0.834 | 0.516 | 0.638 | 0.882 | 0.512 | 0.921 |
| **C: unadjusted MPG (depth 3)** | **0.992** | **0.984** | **0.988** | **0.995** | **0.983** | **0.998** |

The Dummy is **91.7% accurate but finds zero guzzlers**, which shows why accuracy alone is misleading.

### The learned rule

![Model C tree](results/figures/chart4_tree_model_C.png)

| Model | First split | Compared with the law (22.5) |
|---|---|---|
| **C: unadjusted MPG** | `unadjusted_comb <= 22.29` | **only 0.21 MPG away** |
| A: adjusted MPG | `comb08 <= 17.5` | on a different scale (adjusted MPG ≈ 76% of unadjusted) |

Applied directly, the law's rule (unadjusted < 22.5) matches the labels for **99.1%** of all cars.

### Feature importance of Model B (specs only)

![Feature importance](results/figures/chart5_feature_importance_B.png)

- **`cylinders` dominates (0.65):** 87% of guzzlers have 8, 10 or 12 cylinders.
- **`make_group` (0.11)** comes next: BMW, Porsche, Mercedes-Benz, and the "Other" group with Ferrari, Rolls-Royce and Lamborghini.

## 7. Domain Rule vs Leakage

**Model C is not leakage.** Leakage means using information that contains the label (like "GUZZLER" in `eng_dscr`) or that would not be available in practice. Model C uses **the test measurement the law itself is based on**, which exists before the tax label. The label was created by a simple threshold on that measurement, so the tree **rediscovered the domain rule** with one split. This is a strength of decision trees: they find and *show* simple "if value < X" rules.

**Model A is blurred**, because the law uses **unadjusted** (raw lab) MPG, while `comb08` is **adjusted** (lowered by about 24% to match real driving) and rounded to whole numbers. The sharp 22.5 line becomes a fuzzy band around 17-18 MPG, so precision drops from 0.984 to 0.901.

**Lesson:** giving the model the *right* variable mattered more than model complexity. A 1-question tree on the law's MPG beat a 186-leaf tree on engine specs.

## 8. Key Findings

1. **The tree rediscovered the tax law:** on unadjusted MPG, the first split is **22.29 MPG**, only 0.21 away from the legal 22.5 limit (Model C: F1 0.988, recall 0.992).
2. **Accuracy is misleading for imbalanced data:** the Dummy is 91.7% accurate with 0% recall.
3. **Adjusted MPG blurs the rule** (split at 17.5 MPG, precision 0.901). **Specs alone** reach only F1 0.638, mostly through `cylinders`.
4. **Pruning fights overfitting:** Model B's tree went from 529 to 186 leaves with a slightly better CV F1 (0.732).

## 9. Conclusion

- Decision trees split the data with questions that make the groups as pure as possible. With the variable the law is based on, one question was enough to recover the U.S. Gas Guzzler Tax rule.
- **Limitations:**
  - the undocumented code "S" (15 cars) was treated as a guzzler;
  - about 0.9% of cars do not follow the simple 22.5 rule, and the data cannot explain why;
  - the guzzler share differs between training (13.0%) and test (8.3%) because of the group split;
  - the results come from one train/test split.
- **Next:** Project 09, Random Forest for EPA size-class prediction.

## 10. How to Run

### Option A: VS Code (on your computer)

```bash
git clone https://github.com/ehsanaiverse/ml-project-08-decision-tree-gas-guzzler.git
cd ml-project-08-decision-tree-gas-guzzler
python -m venv .venv
.venv\Scripts\activate            # on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
```

Then open `notebooks/08_decision_tree_gas_guzzler.ipynb` in VS Code (with the Python and Jupyter extensions installed), select the `.venv` kernel, and click **Run All**.

### Option B: Google Colab

1. In Colab, choose **File -> Open notebook -> GitHub** and open `notebooks/08_decision_tree_gas_guzzler.ipynb` from this repository.
2. Insert a new code cell at the very top, paste the following, and run it:

```
!git clone https://github.com/ehsanaiverse/ml-project-08-decision-tree-gas-guzzler.git
%cd ml-project-08-decision-tree-gas-guzzler
!python src/download_data.py
%cd notebooks
```

3. Choose **Runtime -> Run all**. No GPU is needed.

**Quick test without downloading:** set `USE_SAMPLE = True` in Step 2 of the notebook to use the 500-row sample. The sample has very few guzzlers, so the results will be very rough.

## Repository Structure

```
ml-project-08-decision-tree-gas-guzzler/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 08_decision_tree_gas_guzzler.ipynb
├── src/
│   └── download_data.py
├── data/
│   ├── README.md
│   ├── raw/                         # full dataset goes here (not uploaded to GitHub)
│   └── sample/
│       └── vehicles_sample_500.csv
└── results/
    └── figures/                     # the 5 charts
```

## Attribution

Data: U.S. EPA / U.S. DOE, FuelEconomy.gov (public domain).
Author: Ehsan Ullah, BS Artificial Intelligence, Machine Learning course project, 2026.
