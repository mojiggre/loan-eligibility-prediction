# Loan Eligibility Predictor

Predicts whether a bank loan application would be approved, based on
applicant income, credit history, and other factors. Trains three
classifiers (Logistic Regression, Decision Tree, Random Forest) and
automatically deploys whichever scores highest on the test set, via an
interactive Streamlit app.

[https://uznwgg284jryck5cwhyyve.streamlit.app/](https://uznwgg284jryck5cwhyyve.streamlit.app/)


## Project Structure

```
loan-eligibility-prediction/
├── data/
│   └── credit.csv          # raw training data
├── models/
│   └── loan_model.pkl      # saved model + scaler (created by train.py)
├── src/
│   ├── data_loader.py      # load CSV
│   ├── preprocess.py       # clean, encode, scale, build single input row
│   ├── model.py             # train, evaluate, save, load model
│   └── utils.py             # logging setup
├── train.py                 # run once to train and save the model
├── app.py                   # Streamlit app (the demo)
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python train.py         # train + save the best model
streamlit run app.py    # launch the app
```

## Model

- **Candidates trained:** Logistic Regression, Decision Tree, Random Forest
- **Selection:** whichever has the highest accuracy on the held-out test set
- **Target variable:** `Loan_Approved` (Y/N)
- **Preprocessing:** missing-value imputation, one-hot encoding of
  categorical columns, Min-Max scaling
- **Data:** `credit.csv` — 614 historical loan applications

## Notes

- `train.py` must be run before `app.py`.
- The saved model file bundles the model, the fitted scaler, and the exact
  feature column order, so the app can build a correctly-shaped input row
  from raw form values every time.
