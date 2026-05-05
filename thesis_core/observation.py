import numpy as np

class ObservationOp:
    """
    Observation operator for Lorenz-96.
    Fixed: Correctly handles multi-dimensional arrays (ensembles).
    """
    def __init__(self, n_state, obs_std=0.5, mask=None):
        self.n_state = n_state
        self.std = obs_std
        self.mask = mask if mask is not None else np.ones(n_state, dtype=bool)
        self.obs = {} 

    def h_op(self, x):
        """Observation mapping: returns only observed components."""
        # x can be (n,) or (n, m)
        if x.ndim == 1:
            return x[self.mask]
        # For ensemble (n, m), we want to mask the first dimension (n)
        return x[self.mask, :]

    def h_adj(self, dy):
        """Adjoint of observation operator: maps back to full state."""
        # dy is always (n_obs,)
        res = np.zeros(self.n_state)
        res[self.mask] = dy
        return res

    def generate(self, true_traj, freq=5, seed=42):
        """Generate synthetic observations every 'freq' steps."""
        np.random.seed(seed)
        self.obs = {}
        n_steps = len(true_traj) - 1
        for t in range(freq, n_steps + 1, freq):
            clean_obs = self.h_op(true_traj[t])
            noise = np.random.normal(0, self.std, size=clean_obs.shape)
            self.obs[t] = clean_obs + noise

    def get_R(self):
        """Returns the observation error covariance matrix."""
        n_obs = np.sum(self.mask)
        return (self.std**2) * np.eye(n_obs)
