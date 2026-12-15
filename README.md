# Venture Funding Classification — Baselines and Neural Network

This project compares classifiers on a historical applicant dataset. It includes a **TensorFlow/Keras notebook** that trains and compares three neural networks, and a separate **tested scikit-learn implementation** with a majority-class baseline, logistic regression, and a small multilayer perceptron (MLP) neural network.

The objective is to demonstrate feature preparation, correct train/test separation, reproducible evaluation, and limitations—not to make real financial eligibility decisions.

## TensorFlow notebook

The [deep-learning notebook](Starter_Code/venture_funding_with_deep_learning.ipynb) runs top to bottom with TensorFlow 2.22 and Keras 3. It one-hot encodes the categorical columns, scales the features on the training split only, and trains three networks on the same stratified 25% holdout (seed 1, 8,575 test applicants):

| Model | Structure | Test accuracy |
| --- | --- | ---: |
| Majority-class baseline | Always predicts "successful" | 0.5324 |
| Original | Two hidden layers (58 and 29 units), 50 epochs | 0.7307 |
| Alternative 1 | Three hidden layers (80, 40, 20 units), 50 epochs | 0.7276 |
| Alternative 2 | Two layers with dropout and early stopping (stopped at 19 epochs) | 0.7306 |

All three networks land within half a point of each other and about 20 points above the baseline, close to the scikit-learn models below. A bigger network does not help, which suggests the limit is the information in these features.

The course template listed `IS_SUCCESSFUL` (the prediction target) among the columns to encode, which would leak the answer into the inputs. The notebook keeps it out. It saves models in the native `.keras` format under `artifacts/models/`, since Keras 3 treats HDF5 (`.h5`) as a legacy format.

To run it, install the extra packages and open the notebook from the repository root (TensorFlow supports Python 3.12 here; training takes a few minutes on a CPU):

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter lab Starter_Code/venture_funding_with_deep_learning.ipynb
```

## Run the reference pipeline

Install Python 3.11, 3.12 or 3.13 and create an isolated environment:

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

Holdout results from `python venture_funding.py --model all` (8,575 test applicants, stratified 25% split, seed 1; Python 3.13, scikit-learn 1.10, pandas 3.1). "Positive" means the venture was successful (`IS_SUCCESSFUL = 1`), which is 53% of the test set.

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

GitHub Actions tests the code on Python 3.11, 3.12 and 3.13, evaluates the baseline and logistic regression on the full historical data, runs a neural-network smoke test on a deterministic sample, and executes the TensorFlow notebook from a fresh kernel. These checks are separate from the lightweight source-integrity workflow.

## Skills and limitations

The project demonstrates supervised learning, categorical encoding, leakage prevention, class-imbalance awareness, repeatable splits and reproducible metrics.

The data is educational and historical; its provenance and licensing have not been independently established in this cleanup. No predictions should be used for actual loans, grants, hiring, or funding decisions. Any production model would require proper permission to use the data, robust validation, monitoring, and fairness review.
