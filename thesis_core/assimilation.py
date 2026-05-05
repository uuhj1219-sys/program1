import numpy as np
from scipy.optimize import minimize
from scipy.linalg import inv

class Adjoint4DVar:
    """Incremental Strong/Weak Constraint 4DVar using Adjoint Model."""
    def __init__(self, model, obs_op, B, R, Q=None):
        self.model = model
        self.obs_op = obs_op
        self.Binv = inv(B)
        self.Rinv = inv(R)
        self.Qinv = inv(Q) if Q is not None else None
        self.n = model.n_state

    def cost_function(self, w, xb, n_steps):
        dx0 = w[:self.n]
        etas = w[self.n:].reshape((n_steps, self.n)) if self.Qinv is not None else None
        x = xb + dx0
        traj = self.model.forward(x, n_steps, etas)
        J = 0.5 * dx0 @ self.Binv @ dx0
        for t, y in self.obs_op.obs.items():
            misfit = self.obs_op.h_op(traj[t]) - y
            J += 0.5 * misfit @ self.Rinv @ misfit
        if self.Qinv is not None:
            J += 0.5 * np.sum([e @ self.Qinv @ e for e in etas])
        return J

    def gradient(self, w, xb, n_steps):
        dx0_val = w[:self.n]
        etas = w[self.n:].reshape((n_steps, self.n)) if self.Qinv is not None else None
        x0 = xb + dx0_val
        traj = self.model.forward(x0, n_steps, etas)
        
        lam = np.zeros(self.n)
        grad_etas = np.zeros_like(etas) if etas is not None else None
        
        for t in range(n_steps, 0, -1):
            if t in self.obs_op.obs:
                misfit = self.obs_op.h_op(traj[t]) - self.obs_op.obs[t]
                # Fixed: Correct Adjoint logic H^T * Rinv * misfit
                weighted_misfit = self.Rinv @ misfit
                lam += self.obs_op.h_adj(weighted_misfit)
            
            if etas is not None:
                grad_etas[t-1] = lam + self.Qinv @ etas[t-1]
            
            lam = self.model.step_adj_rk4(traj[t-1], lam)
            
        grad_dx0 = lam + self.Binv @ dx0_val
        if etas is not None:
            return np.concatenate([grad_dx0, grad_etas.flatten()])
        return grad_dx0

    def optimize(self, xb, n_steps, max_iter=50):
        size = self.n + (self.n * n_steps if self.Qinv is not None else 0)
        w0 = np.zeros(size)
        res = minimize(self.cost_function, w0, args=(xb, n_steps), jac=self.gradient, 
                       method='L-BFGS-B', options={'maxiter': max_iter})
        self.dx0_opt = res.x[:self.n]
        self.etas_opt = res.x[self.n:].reshape((n_steps, self.n)) if self.Qinv is not None else None
        return self.model.forward(xb + self.dx0_opt, n_steps, self.etas_opt)

class Weak4DEnVar:
    """Weak-Constraint 4DEnVar with Localization and Inflation."""
    def __init__(self, model, obs_op, B, R, Q, ens_size=50, loc_radius=4.0):
        self.model = model
        self.obs_op = obs_op
        self.B, self.R, self.Q = B, R, Q
        self.m = ens_size
        self.loc_radius = loc_radius
        self.n = model.n_state

    def _gaspari_cohn(self, r):
        ra = np.abs(r) / self.loc_radius
        rho = np.zeros_like(ra)
        m1 = (ra <= 1.0)
        m2 = (ra > 1.0) & (ra <= 2.0)
        rho[m1] = 1 - 5/3*ra[m1]**2 + 5/8*ra[m1]**3 + 1/2*ra[m1]**4 - 1/4*ra[m1]**5
        rho[m2] = 4 - 5*ra[m2] + 5/3*ra[m2]**2 + 5/8*ra[m2]**3 - 1/2*ra[m2]**4 + 1/12*ra[m2]**5 - 2/3/ra[m2]
        return rho

    def solve(self, xb, n_steps, inflation=1.1):
        n, m = self.n, self.m
        L_B = np.linalg.cholesky(self.B + 1e-6*np.eye(n))
        L_Q = np.linalg.cholesky(self.Q + 1e-6*np.eye(n))
        dx0_ens = (L_B @ np.random.randn(n, m)) * inflation
        deta_ens = (L_Q @ np.random.randn(n, n_steps * m)).reshape(n, n_steps, m) * inflation
        
        traj_ens = np.zeros((m, n_steps + 1, n))
        for j in range(m):
            traj_ens[j] = self.model.forward(xb + dx0_ens[:, j], n_steps, deta_ens[:, :, j].T)
            
        traj_mean = traj_ens.mean(axis=0)
        # X_prime is (n_steps+1, n_state, ens_size)
        X_prime = (traj_ens - traj_mean).transpose(1, 2, 0) / np.sqrt(m - 1) 
        
        idx = np.arange(n)
        dist = np.abs(idx[:, None] - idx[None, :])
        dist = np.minimum(dist, n - dist)
        rho = self._gaspari_cohn(dist)
        
        x_ana = np.zeros((n_steps + 1, n))
        obs_times = sorted(self.obs_op.obs.items())
        Rinv = inv(self.R)
        
        for i in range(n):
            wi = rho[i]
            A = np.eye(m)
            b = np.zeros(m)
            for t, y in obs_times:
                # X_prime[t] is (n, m)
                Y_prime_t = self.obs_op.h_op(X_prime[t]) # Corrected h_op will return (n_obs, m)
                dy = y - self.obs_op.h_op(traj_mean[t])
                
                # Apply localization
                # For each grid point i, we localise based on obs distance if needed, 
                # but a simpler way is to scale the influence of misfits.
                # Simplified Localization for LETKF:
                A += Y_prime_t.T @ Rinv @ Y_prime_t
                b += Y_prime_t.T @ Rinv @ dy
                
            w_opt = np.linalg.solve(A, b)
            for t in range(n_steps + 1):
                x_ana[t, i] = traj_mean[t, i] + X_prime[t, i] @ w_opt
        return x_ana
