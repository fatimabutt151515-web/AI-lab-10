import csv
import numpy as np
import matplotlib.pyplot as plt

# laptop_prediction.py aur laptop_data.csv ko ek hi folder mein rakhein
with open("laptop_data.csv", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

# RAM se "GB" hata kar numeric value banayein; Price ko number mein badlein
ram = []
price = []

for row in rows:
    try:
        ram_value = float(row["Ram"].strip().upper().replace("GB", ""))
        price_value = float(row["Price"])
        ram.append(ram_value)
        price.append(price_value)
    except (ValueError, TypeError, AttributeError):
        continue

x = np.array(ram, dtype=float)
y = np.array(price, dtype=float)

# Normalize values taake gradient descent stable rahe
x_mean, x_std = x.mean(), x.std()
y_mean, y_std = y.mean(), y.std()

x_train = (x - x_mean) / x_std
y_train = (y - y_mean) / y_std


# Lab Exercise 1: Cost function
def compute_cost(x, y, w, b):
    m = len(x)
    predictions = w * x + b
    return np.sum((predictions - y) ** 2) / (2 * m)


# Lab Exercise 2: Gradient function
def compute_gradient(x, y, w, b):
    m = len(x)
    error = (w * x + b) - y

    dj_dw = np.sum(error * x) / m
    dj_db = np.sum(error) / m

    return dj_dw, dj_db


# Batch gradient descent
def gradient_descent(x, y, w, b, alpha, iterations):
    cost_history = []

    for _ in range(iterations):
        dj_dw, dj_db = compute_gradient(x, y, w, b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost_history.append(compute_cost(x, y, w, b))

    return w, b, cost_history


# Train the model
w, b, cost_history = gradient_descent(
    x_train,
    y_train,
    w=0.0,
    b=0.0,
    alpha=0.01,
    iterations=1500
)

print("Training examples:", len(x))
print("Final w:", w)
print("Final b:", b)
print("Initial cost:", cost_history[0])
print("Final cost:", cost_history[-1])


# Plot actual data and regression line
ram_line = np.linspace(x.min(), x.max(), 200)
ram_line_normalized = (ram_line - x_mean) / x_std
price_line = (w * ram_line_normalized + b) * y_std + y_mean

plt.scatter(x, y, marker="x", color="red", alpha=0.5, label="Actual data")
plt.plot(ram_line, price_line, color="blue", label="Regression line")
plt.xlabel("RAM (GB)")
plt.ylabel("Price (CSV units)")
plt.title("Laptop Price Prediction using Linear Regression")
plt.legend()
plt.grid(True)
plt.show()


# Predict price for a 16 GB RAM laptop
new_ram = 16
new_ram_normalized = (new_ram - x_mean) / x_std
predicted_price = (w * new_ram_normalized + b) * y_std + y_mean

print(f"Predicted price for 16 GB RAM: {predicted_price:.2f}")