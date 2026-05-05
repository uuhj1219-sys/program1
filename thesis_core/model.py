import numpy as np

class Lorenz96:
    """
    Highly optimized vectorized Lorenz-96 model.
    No Numba dependency, compatible with NumPy 2.x.
    Supports structural errors for Experiment 2.
    """
    def __init__(self, n_state=40, forcing=8.0, dt=0.01, structural_error=False):
        self.n_state = n_state
        self.forcing = forcing
        self.dt = dt
        self.structural_error = structural_error
        self.time = 0.0

    def rhs(self, x, t=None):
        """Vectorized right-hand side."""
        f = (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + self.forcing
        
        if self.structural_error:
            # Exp 2: Add damping and periodic fluctuation
            damping = -0.15 * x * np.abs(x) / 5.0
            time = t if t is not None else self.time
            fluctuation = 1.5 * np.sin(2 * np.pi * time / 0.5)
            f += damping + fluctuation
            
        return f

    def step_rk4(self, x, t=None):
        """Standard RK4 integration step."""
        dt = self.dt
        curr_t = t if t is not None else self.time
        
        k1 = self.rhs(x, curr_t)
        k2 = self.rhs(x + 0.5 * dt * k1, curr_t + 0.5 * dt)
        k3 = self.rhs(x + 0.5 * dt * k2, curr_t + 0.5 * dt)
        k4 = self.rhs(x + dt * k3, curr_t + dt)
        
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def forward(self, x0, n_steps, model_errors=None):
        """Integrate model forward."""
        traj = np.zeros((n_steps + 1, self.n_state))
        traj[0] = x0
        x = x0.copy()
        self.time = 0.0
        for i in range(n_steps):
            # Apply weak-constraint model error before the step
            step_error = model_errors[i] if model_errors is not None else 0.0
            x = self.step_rk4(x) + step_error
            self.time += self.dt
            traj[i+1] = x
        return traj

    def adj_rhs(self, x, lam):
        """Adjoint operator (Vectorized)."""
        return -lam + \
               np.roll(x, 2) * np.roll(lam, 1) + \
               (np.roll(x, -2) - np.roll(x, 1)) * np.roll(lam, -1) - \
               np.roll(x, -1) * np.roll(lam, -2)

    def step_adj_rk4(self, x, lam_out):
        """RK4 Adjoint step (Vectorized)."""
        dt = self.dt
        a, b, c = 0.5 * dt, dt, dt / 6.0

        k1 = self.rhs(x)
        x2 = x + a * k1
        k2 = self.rhs(x2)
        x3 = x + a * k2
        k3 = self.rhs(x3)
        x4 = x + b * k3

        lam_dx = lam_out.copy()
        l1, l2, l3, l4 = c*lam_out, 2*c*lam_out, 2*c*lam_out, c*lam_out

        u4 = self.adj_rhs(x4, l4); lam_dx += u4; l3 += b * u4
        u3 = self.adj_rhs(x3, l3); lam_dx += u3; l2 += a * u3
        u2 = self.adj_rhs(x2, l2); lam_dx += u2; l1 += a * u2
        lam_dx += self.adj_rhs(x, l1)
        return lam_dx
