# 📘 Symbolic Discovery of Velocity Using PySR (AI-Newton Style)

## 🧠 Project Overview
This project demonstrates how to recreate a small but important part of the **AI-Newton** scientific discovery system using **symbolic regression** (PySR).  
The goal is to rediscover the **true physics equation for velocity** using only:

- Generated position data  
- Numerical derivatives  
- Shifted samples  
- Automatic equation search (PySR)  

This serves as a **minimal reproducible pipeline** of modern scientific AI systems like AI-Feynman and AI-Newton.

---

# 🧪 Physics Background

## 📌 1. Physical System
We simulate a classic **spring–mass oscillator**:

\[
m \frac{d^2 x}{dt^2} = -kx
\]

This system generates smooth sinusoidal motion.

---

## 📌 2. True Formula for Velocity
Velocity is defined as:

\[
v(t) = \frac{dx}{dt}
\]

However, since we only have discrete numerical samples, we use:

### ⭐ Central Difference Approximation  
\[
v(t) \approx \frac{x(t + dt) - x(t - dt)}{2dt}
\]

If the simulation uses:
dt = 0.01

## Project Structure
AI_newton/
│
├── data/
│   └── synthetic.py
│
├── src/
│   ├── preprocess.py
│   ├── sr_run.py
│   ├── verify.py
│   └── utils.py (optional)
│
├── scripts/
│   └── run_velocity_test.py
│
└── README.md


---

# 🧩 Functions Explained

## -----------------------------------------
##  `data/synthetic.py`
## -----------------------------------------

###  `integrate_euler(f, y0, t)`
A simple Euler integrator for solving ODEs:

\[
\frac{dy}{dt} = f(y, t)
\]

Used to simulate the spring–mass system.

**Inputs:**  
- `f`: derivative function  
- `y0`: initial state  
- `t`: time array  

**Output:**  
- simulated trajectory of system states

---

###  `spring_mass_data(m, k, x0, v0, dt, noise_std)`
Creates synthetic data using:

\[
m x'' = -kx
\]

**Returns:**

```python
{
  "t": time array,
  "x": noisy/discrete positions,
  "params": {m, k}
}
```

-----------------------------------------
 src/preprocess.py
-----------------------------------------
 1. central_difference(y, t)

Computes numerical derivative:

\[
dy/dt 
\]
	​


Uses NumPy’s gradient().

Used for:

computing velocity from position

2. build_shift_features(t, x, shift_steps)

Creates features:

x_prev = x[i-1]
x_next = x[i+1]
dt     = t[i+1] - t[i-1]


This forms the dataset for symbolic regression:

Feature	Meaning
x0	previous position
x1	next position
x2	time step
-----------------------------------------
🔹 src/sr_run.py
-----------------------------------------
 run_pysr(X, y, niter)

Runs the PySR symbolic regression engine to find a symbolic formula relating:

\[y = f(x_0, x_1, dt)\]
-----------------------------------------
🔹 src/verify.py
-----------------------------------------
 compute_residuals(expr_str, X, y, var_names)

Evaluates the discovered symbolic formula on real data.

Steps:

1. Convert string to SymPy expression

2. Lambdify → convert to NumPy function

3. Predict values

4. Compute residuals: \(y - \text{predicted}\)

5. Compute mean squared error (MSE): \( \text{MSE} = \text{mean}(\text{residuals}^2) \)

Used to verify correctness of symbolic formula.

-----------------------------------------
🔹 scripts/run_velocity_test.py
-----------------------------------------

This is the main experiment script.

Pipeline Steps:

1. Generate synthetic spring–mass data

2. Compute true velocity via gradient

3. Build shifted features

4. Train PySR

5. Filter equations

6. Select physically correct one

7. Evaluate MSE
    
The script outputs:

✔ All discovered equations
✔ The simplest correct one
✔ MSE error

Example output:

Best equation: (x1 - x0) * 50.000004
Test MSE: 7e-15


The velocity is the symmetric finite difference derivative of position.

## How to Run the Project
1. Install dependencies
pip install pysr sympy numpy pandas matplotlib


PySR will automatically install Julia.

2. Run the experiment
python scripts/run_velocity_test.py


You will see symbolic equations and the best detected law.

Why This Works (AI-Newton Style Reasoning)

Symbolic regression + finite differences let the program:

✔ Detect consistent patterns
✔ Search candidate equations
✔ Prefer simple explanations (Occam’s Razor)
✔ Verify using numeric residuals
✔ Select physically meaningful equations

This small pipeline replicates the concept discovery step of AI-Newton.

🏁 Conclusion

This project demonstrates that:

You can rediscover physical laws automatically

Symbolic regression finds correct equations

Simulated data + derivatives + PySR can replicate core parts of AI-Newton

The discovered equation matches the true analytic velocity formula

It serves as a foundation for:

acceleration discovery

learning Hooke’s law

energy conservation discovery

multi-variable symbolic reasoning

full AI-Newton knowledge base architecture