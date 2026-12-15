# Venture Funding Classification — Baselines and Neural Network

This project compares classifiers on a historical applicant dataset. It includes a preserved **unfinished TensorFlow course notebook** and a separate **runnable scikit-learn implementation** with a majority-class baseline, logistic regression, and a small multilayer perceptron (MLP) neural network.

The objective is to demonstrate feature preparation, correct train/test separation, reproducible evaluation, and limitations—not to make real financial eligibility decisions.

## Important finding in the historical notebook

The [original TensorFlow exercise](Starter_Code/venture_funding_with_deep_learning.ipynb) includes unfinished `# YOUR CODE HERE` code cells and cannot run end to end as checked in. It also includes `IS_SUCCESSFUL` (the prediction target) in its list of categorical input columns, creating **target-leakage risk**. Its one-hot encoding step may also remove the unencoded target column that later cells expect.

This cleanup **does not claim to finish that notebook** or to validate a TensorFlow model. It preserves the historical artifact and adds an independently testable implementation.

## Run the reference pipeline

Install Python 3.11 or 3.12 and create an isolated environment:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

From the repository root:

```bash
python venture_funding.py --model all --output reports/latest.json
```

For faster evaluation of a single model:

```bash
python venture_funding.py --model logistic
python venture_funding.py --model mlp --sample 1500 --output reports/sample-mlp.json
```

The script loads [the original historical CSV](Starter_Code/Resources/applicants_data.csv). It validates binary target labels and handles both categorical and numeric features. It drops `EIN`, `NAME`, and **`IS_SUCCESSFUL`** from model inputs before training.

Every model uses the same stratified holdout split (25% by default, random seed 1). The preprocessing pipeline learns imputation values, category encodings, and scaling parameters **from the training portion only**. Test records are never used to fit preprocessing.

## Results

Holdout results from `python venture_funding.py --model all` (8,575 test applicants, stratified 25% split, seed 1; Python 3.12, scikit-learn 1.10). "Positive" means the venture was successful (`IS_SUCCESSFUL = 1`), which is 53% of the test set.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline | 0.532 | 0.500 | 0.532 | 1.000 | 0.695 |
| Logistic regression | 0.721 | 0.718 | 0.723 | 0.772 | 0.747 |
| MLP neural network | 0.726 | 0.722 | 0.728 | 0.774 | 0.750 |

Both learned models beat the baseline by about 19 points of accuracy. The small MLP adds only about half a point over logistic regression, which suggests most of the signal in these nine categorical and numeric features is close to linear. Results come from one split; small differences can appear across library versions.

The JSON report also records the split sizes and the exact input feature list, so a reader can confirm that the target and identifier columns were excluded.

This pipeline uses scikit-learn's `MLPClassifier`, not TensorFlow or PyTorch, and it is not production-ready. It does not include cross-validation, hyperparameter search, fairness assessment or calibrated decision thresholds.

## Verify

```bash
python -m unittest discover -s tests -v
```

GitHub Actions tests the code on Python 3.11 and 3.12, executes a full historical-data baseline, and runs a neural-network smoke test on a deterministic sample. These checks are separate from the lightweight source-integrity workflow.

## Skills and limitations

The project demonstrates supervised learning, categorical encoding, leakage prevention, class-imbalance awareness, repeatable splits and reproducible metrics.

The data is educational and historical; its provenance and licensing have not been independently established in this cleanup. No predictions should be used for actual loans, grants, hiring, or funding decisions. Any production model would require proper permission to use the data, robust validation, monitoring, and fairness review.
