# scripts/run_velocity_test.py
import os
import sys

# Ensure project root (parent of scripts/) is on sys.path so `src` is importable
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.synthetic import spring_mass_data
from src.preprocess import build_shift_features
from src.sr_run import run_pysr
from src.verify import compute_residuals
import numpy as np

# 1) generate clean data
d = spring_mass_data(m=1.0, k=2.0, x0=1.0, v0=0.0, dt=0.01, noise_std=0.0)
t, x = np.asanyarray(d["t"]), np.asanyarray(d["x"])

# 2) correctness: target = velocity
v = np.gradient(x, t)

# 3) build features for velocity discovery
X, _ = build_shift_features(t, x, shift_steps=1)
y = v[1:-1]     # align shape with X

# 4) split
N = len(y)
idx = np.random.permutation(N)
train_idx = idx[: int(0.8*N)]
test_idx  = idx[int(0.8*N):]

model = run_pysr(X[train_idx], y[train_idx], niter=300)
df = model.equations_
print("All equations:")
print(df)

df_good = df[df["loss"] < 1e-6]

# among these, choose the simplest
best_row = df_good.sort_values("complexity").iloc[0]
best_equation = best_row["equation"]

print("Best equation:", best_equation)


res, mse = compute_residuals(
    best_equation,
    X[test_idx],
    y[test_idx],
    symbol_map={"x0":0, "x1":1, "x2":2}
)

print("Test MSE:", mse)
