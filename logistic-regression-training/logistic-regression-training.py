import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    n,m=X.shape
    w=np.zeros(m)
    b=0.0
    for _ in range(steps):
        z=X@w+b
        p=_sigmoid(z)
        loss=-np.mean(y*np.log(p)+(1-y)*np.log(1-p))
        grad_loss=(p-y)/n
        grad_w=X.T@grad_loss
        grad_b=np.sum(grad_loss)
        w=w-lr*grad_w
        b=b-lr*grad_b
    return w,b