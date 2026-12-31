"""Recompute and verify paired metrics from the saved assignments."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import dec

folder = Path('comparison')
y = np.load(sys.argv[1])['y']
df = pd.read_csv(folder/'scores.csv').set_index(['seed','stage'])
assert len(df) == 15
for seed in range(377,382):
    trial = np.load(folder/f'{seed}.npz')
    history = trial['history']
    assert np.all(history[:-1,1] >= .001)
    assert history[-1,0] == 80 or history[-1,1] < .001
    assert history[-1,0] == df.loc[(seed,'dec'),'epochs']
    for name, p in zip(['raw','ae','dec'],trial['predictions']):
        values = [dec.acc(y,p), dec.nmi(y,p), dec.ari(y,p)]
        np.testing.assert_allclose(values, df.loc[(seed,name),['acc','nmi','ari']])
    print(seed, history[-1])
raw, ae, final = [df.xs(k,level='stage').drop(columns='epochs') for k in ['raw','ae','dec']]
summary = []
for stage, scores in [('raw',raw),('ae',ae),('dec',final),('ae-raw',ae-raw),('dec-ae',final-ae),('dec-raw',final-raw)]:
    for metric, s in scores.items():
        summary.append([stage,metric,s.mean(),s.std(),int((s>0).sum()) if '-' in stage else None])
result = pd.DataFrame(summary,columns=['stage','metric','mean','sample_sd','wins'])
result.to_csv(folder/'summary.csv',index=False)
print(result.to_string(index=False))
