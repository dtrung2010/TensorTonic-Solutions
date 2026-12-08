import numpy as np

def bootstrap_mean(x, n_bootstrap, ci, seed):
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    rng = np.random.default_rng(seed)
    
    # Sinh tất cả chỉ số: shape (B, N), mỗi hàng là 1 resample có hoàn lại
    idx = rng.integers(0, N, size=(n_bootstrap, N))
    boot_means = x[idx].mean(axis=1)          # shape (B,)
    
    alpha = (1 - ci) / 2
    lower = np.quantile(boot_means, alpha)
    upper = np.quantile(boot_means, 1 - alpha)
    
    return {
        "bootstrap_mean": float(boot_means.mean()),
        "lower": float(lower),
        "upper": float(upper),
    }