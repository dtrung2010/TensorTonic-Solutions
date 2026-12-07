import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    X=np.asarray(X)
    trungbinh=np.mean(X, axis=axis, keepdims=True)
    phuongsai=np.std(X, axis=axis, keepdims=True)
    phuongsai_safe=np.where(phuongsai<=eps,1,phuongsai)
    z=(X-trungbinh)/(phuongsai_safe)
    return z