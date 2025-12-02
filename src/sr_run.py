# src/sr_run.py
import numpy as np
from pysr import PySRRegressor

def run_pysr(X, y, niter=500):
    model = PySRRegressor(
        niterations=niter,
        population_size=200,             
        tournament_selection_n=40,       
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[],   
        maxsize=40,
        progress=True,
    )
    model.fit(X, y)
    return model
