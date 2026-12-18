import numpy as np

def bootstrap(values,repeats=1000,statistic=np.mean,seed=42):
    rng=np.random.default_rng(seed); values=np.asarray(values,dtype=float); results=[]
    for _ in range(repeats):
        sample=rng.choice(values,size=len(values),replace=True)
        results.append(statistic(sample))
    return np.array(results)

def bootstrap_interval(values):
    values=np.asarray(values,dtype=float); values=values[np.isfinite(values)]
    if len(values)<2:return 0.0,0.0,float(values.mean()) if len(values) else 0.0
    if len(values)>10000:values=values[:10000]
    result=bootstrap(values)
    low,high=np.percentile(result,[2.5,97.5])
    return round(float(low),3),round(float(high),3),round(float(values.mean()),3)
