# ft_linear_regression

Predict the price of a car from its mileage, with a linear regression trained by gradient descent. The training is written by hand, without `scikit-learn`.

A project from the 42 AI branch.

## How it works

The model is a straight line: `price = theta0 + theta1 * mileage`.

1. **Load and check** `data.csv` (24 cars, columns `km` and `price`): missing file, missing columns and null values are reported.
2. **Standardize** mileage and price. Raw mileages are far larger than prices, which would make gradient descent unstable.
3. **Train**: at each step, compute the errors on all the cars, then update both parameters at the same time.
4. **Convert back** the parameters to real units and save them in `theta.json`.

## Result

The trained line reaches **R² = 0.733** on the dataset, the same score as NumPy's exact least-squares fit, which `bonus.py` draws next to it for comparison.

## Run it

Requires Python 3.

```bash
pip install -r requirements.txt
python3 train_model.py     # writes theta.json
python3 predict_price.py   # asks for a mileage, prints the estimated price
python3 bonus.py           # plots, R² score, comparison with NumPy
python3 vizualise.py       # slider to watch the line move during training
```

Try another setting with `python3 vizualise.py --lr 0.1 --iterations 200`.

Before any training, `predict_price.py` uses 0 for both parameters, as the subject requires.

## Files

| File | Role |
|---|---|
| `train_model.py` | Data checks, standardization, gradient descent |
| `predict_price.py` | Loads `theta.json` and estimates a price |
| `bonus.py` | Data and regression plots, R², comparison with NumPy |
| `vizualise.py` | Step-by-step view of the training, with a slider |
| `data.csv` | The dataset given by 42 |
