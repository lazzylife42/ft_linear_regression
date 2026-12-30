import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def plot_distribution(df: pd.DataFrame):
	"""Plot the data to see distribution"""
	print("Plotting distribution...")
	df.plot.scatter(x="km", y="price")
	plt.title("Distribution")
	plt.show()


def plot_linear_regression(df: pd.DataFrame, theta0: float, theta1: float):
	"""Plot the data with linear regression line"""
	print("Plotting linear regression...")
	fig, ax = plt.subplots()
	ax.scatter(df["km"], df["price"], label="data")

	x = df["km"]
	ax.plot(x, theta0 + theta1 * x, color='red', label="regression")

	ax.set_xlabel("km")
	ax.set_ylabel("price")
	ax.legend()
	plt.title("Linear regression")
	plt.show()

def calculate_r_squared(y: pd.Series, y_hat: pd.Series) -> float:
	"""Calculate the r-squared value"""
	ss_res = np.sum((y_hat - y) ** 2)
	ss_tot = np.sum((y - y.mean()) ** 2)
	return 1 - (ss_res / ss_tot)


def plot_comparison(df: pd.DataFrame, theta0: float, theta1: float):
	"""Plot the data to see comparison"""
	print("Plotting comparison...")
	x = df["km"]
	y = df["price"]

	y_hat_ours = theta0 + theta1 * x

	coeffs = np.polyfit(x, y, 1)
	np_theta1, np_theta0 = coeffs
	y_hat_np = np_theta0 + np_theta1 * x

	r2_ours = calculate_r_squared(y, y_hat_ours)
	r2_numpy = calculate_r_squared(y, y_hat_np)

	fig, ax = plt.subplots()
	ax.scatter(x, y, label="data", zorder=3)
	ax.plot(x, y_hat_ours, color='red', label=f"ours R²={r2_ours:.4f}")
	ax.plot(x, y_hat_np, color='green', linestyle='--', label=f"numpy R²={r2_numpy:.4f}")

	ax.set_xlabel("km")
	ax.set_ylabel("price")
	ax.legend()
	plt.title("Regression comparison")
	plt.show()


def main():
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

	# Plot distribution
	plot_distribution(df)

	# Plot linear regression
	try:
		with open('theta.json', 'r') as file:
			theta = json.load(file)
	except FileNotFoundError:
		print("theta.json does not exist yet, theta0 and theta1 will be assign to '0'")
		theta = {'theta0': 0, 'theta1': 0}
	except json.JSONDecodeError:
		print("Error: theta.json is corrupted")
		sys.exit(1)

	plot_linear_regression(df, theta0=theta['theta0'], theta1=theta['theta1'])

	# Calculate and plot comparaison
	print("Calculating r-squared value...")
	y_hat = theta['theta0'] + theta['theta1'] * df["km"]
	r2 = calculate_r_squared(df["price"], y_hat)
	print(f"R² : {r2:.4f}")
	plot_comparison(df, theta['theta0'], theta['theta1'])


if __name__ == "__main__":
	main()