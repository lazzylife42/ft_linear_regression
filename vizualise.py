import sys
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def animate_gradient_descent(df: pd.DataFrame,
                              learning_rate: float,
                              iterations: int):
    mileages = df['km'].values.astype(float)
    prices = df['price'].values.astype(float)

    mileages_mean, mileages_std = mileages.mean(), mileages.std()
    prices_mean, prices_std = prices.mean(), prices.std()
    mileages_norm = (mileages - mileages_mean) / mileages_std
    prices_norm = (prices - prices_mean) / prices_std

    snapshots = sorted(set(
        i for exp in range(0, len(str(iterations)) + 1)
        for i in range(10 ** exp, 10 ** (exp + 1), 10 ** exp)
        if i <= iterations
    ) | {iterations})

    theta0, theta1 = 0.0, 0.0
    m = len(df)
    frames = []

    for i in range(1, iterations + 1):
        predictions = theta0 + theta1 * mileages_norm
        errors = predictions - prices_norm
        theta0 -= learning_rate * (1 / m) * errors.sum()
        theta1 -= learning_rate * (1 / m) * (errors * mileages_norm).sum()

        if i in snapshots:
            t1_real = theta1 * (prices_std / mileages_std)
            t0_real = prices_mean + prices_std * theta0 - t1_real * mileages_mean
            y_hat = t0_real + t1_real * mileages
            mse = np.mean((y_hat - prices) ** 2)
            r2 = 1 - (np.sum((y_hat - prices) ** 2) / np.sum((prices - prices.mean()) ** 2))
            frames.append((i, t0_real, t1_real, mse, r2))

    x_line = np.linspace(mileages.min(), mileages.max(), 100)
    fig, ax = plt.subplots(figsize=(9, 6))
    plt.subplots_adjust(bottom=0.2)
    ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03])
    slider = Slider(ax_slider, 'Iteration', 0, len(frames) - 1, valinit=0, valstep=1)

    def draw(frame_idx):
        ax.clear()
        i, t0, t1, mse, r2 = frames[int(frame_idx)]
        ax.scatter(mileages, prices, zorder=3, label="data")
        ax.plot(x_line, t0 + t1 * x_line, color='red', label="regression")
        ax.set_xlabel("km")
        ax.set_ylabel("price")
        ax.set_title(f"Iteration {i} — lr={learning_rate}")
        ax.legend(loc="upper right")
        ax.text(0.02, 0.05,
                f"theta0 = {t0:.2f}\ntheta1 = {t1:.6f}\nMSE = {mse:.2f}\nR² = {r2:.4f}",
                transform=ax.transAxes, fontsize=10, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        fig.canvas.draw_idle()

    slider.on_changed(draw)
    draw(0)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize linear regression training")
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate (default: 0.01)')
    parser.add_argument('--iterations', type=int, default=1000, help='Number of iterations (default: 1000)')
    args = parser.parse_args()

    if args.lr <= 0:
        print("Error: learning rate must be positive")
        sys.exit(1)
    if args.iterations <= 0:
        print("Error: iterations must be positive")
        sys.exit(1)

    try:
        df = pd.read_csv('data.csv')
    except FileNotFoundError:
        print("Error: data.csv not found")
        sys.exit(1)
    except pd.errors.ParserError:
        print("Error: data.csv is corrupted or malformed")
        sys.exit(1)

    if 'km' not in df.columns or 'price' not in df.columns:
        print("Error: CSV must contain 'km' and 'price' columns")
        sys.exit(1)

    if df[['km', 'price']].isnull().any().any():
        print("Error: CSV contains null values in 'km' or 'price'")
        sys.exit(1)

    try:
        with open('theta.json', 'r') as f:
            theta = json.load(f)
    except FileNotFoundError:
        print("theta.json not found, using theta0=0, theta1=0 for comparison")
        theta = {'theta0': 0, 'theta1': 0}
    except json.JSONDecodeError:
        print("Error: theta.json is corrupted")
        sys.exit(1)

    print(f"Running with lr={args.lr}, iterations={args.iterations}")
    animate_gradient_descent(df, args.lr, args.iterations)


if __name__ == "__main__":
    main()