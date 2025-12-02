# src/verify.py
import sympy as sp
import numpy as np

def simplify_expr(expr_str):
    expr = sp.sympify(expr_str)
    return sp.simplify(expr)

def compute_residuals(expr_str, X, y, symbol_map):
    expr = sp.sympify(expr_str)
    # create variables from symbol_map keys
    syms = sp.symbols(list(symbol_map.keys()))
    # Lambdify expression
    f = sp.lambdify(syms, expr, "numpy")
    # Extract matching columns
    inputs = [X[:, symbol_map[name]] for name in symbol_map.keys()]
    y_pred = f(*inputs)
    res = y - y_pred
    return res, float(np.mean(res**2))

