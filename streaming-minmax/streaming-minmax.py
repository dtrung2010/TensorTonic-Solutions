import numpy as np

def streaming_minmax(D: int, batches: list, eps: float = 1e-8) -> dict:
    minn=np.full(D, np.inf)
    maxx=np.full(D, -np.inf)
    normal=[]
    for x in batches:
        minn=np.minimum(minn,np.min(x,axis=0))
        maxx=np.maximum(maxx,np.max(x,axis=0))
        dominator=np.maximum(maxx-minn, eps)
        scaled=(x-minn)/dominator
        normal.append(scaled)

    return {"normalized_batches": normal, 'min': minn, 'max': maxx}