# src/preprocess.py
import numpy as np

def central_difference(y, t):
    # returns derivative of y wrt t, same shape as y
    y = np.asarray(y)
    dt = t[1] - t[0]
    return np.gradient(y, dt, edge_order=2)

def build_shift_features(t, x, shift_steps=1):
    """
    Build features x_prev = x[t - shift], x_next = x[t + shift], dt
    shift_steps: integer number of indices to shift (1 => dt)
    Returns X matrix and y (velocity computed by central diff)
    """
    dt = t[1] - t[0]
    # compute numeric velocity as "label"
    v = central_difference(x, t)
    # prepare forward/backward indices (drop edges where shifted values not exist)
    idx = np.arange(shift_steps, len(t)-shift_steps)
    x_prev = x[idx - shift_steps]
    x_next = x[idx + shift_steps]
    t_mid = t[idx]
    v_mid = v[idx]
    # X: columns [x_prev, x_next, dt]
    X = np.vstack([x_prev, x_next, np.full_like(x_prev, dt)]).T
    return X, v_mid
