import numpy as np

def integrate_euler(f, y0, t):
    y = np.zeros((len(t), len(y0)))
    y[0] = y0
    for i in range(1, len(t)):
        dt = t[i] - t[i-1]
        y[i] = y[i-1] + dt * f(y[i-1], t[i-1])
    return y

def spring_mass_data(m=1.0, k=1.0, x0=1.0, v0=0.0, t_end=10.0, dt=0.01, noise_std=0.0):
    t = np.arange(0, t_end, dt)
    def f(y, t):
        x, v = y
        a = - (k/m) * x
        return np.array([v, a])
    y0 = np.array([x0, v0])
    traj = integrate_euler(f, y0, t)
    x = traj[:,0]
    x_noisy = x + np.random.normal(scale=noise_std, size=x.shape)
    return dict(t=t, x=x_noisy, params=dict(m=m, k=k))