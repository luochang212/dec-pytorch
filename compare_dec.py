"""Paired comparison on the same CIFAR-100 DINOv2 embeddings."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import dec


def fit(X, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dataset = TensorDataset(torch.arange(len(X)), torch.from_numpy(X))
    ae = dec.Autoencoder([768, 256, 32])
    dec.pretrain(ae, DataLoader(dataset, 256, shuffle=True), 40, 'cpu')
    with torch.no_grad():
        Z = ae.encoder(dataset.tensors[1]).numpy()
    params = dict(n_clusters=100, n_init=20, random_state=seed)
    raw = KMeans(**params).fit_predict(X)
    km = KMeans(**params).fit(Z)
    model = dec.DEC(cluster_number=100, hidden_dimension=32, encoder=ae.encoder,
                    alpha=1., cluster_centers=torch.tensor(km.cluster_centers_))
    initial = dec.infer_embeddings(model, X)
    assert np.array_equal(initial, km.labels_)
    history = []
    model, _ = dec.train_dec(model, DataLoader(dataset, 256), 80, 'cpu', X,
                             interval=10, tol=.001, history=history)
    final = dec.infer_embeddings(model, X)
    return [raw, initial, final], history


def main():
    data = np.load(sys.argv[1])
    X = data['X'].astype(np.float32)
    assert X.shape == (10000, 768) and np.isfinite(X).all()
    out = Path('comparison')
    out.mkdir(exist_ok=True)
    rows = []
    torch.set_num_threads(2)
    for seed in range(377, 382):
        with threadpool_limits(limits=1, user_api='blas'):
            predictions, history = fit(X, seed)
        np.savez(out/f'{seed}.npz', predictions=predictions, history=history)
        y = data['y']
        for name, p in zip(['raw', 'ae', 'dec'], predictions):
            rows.append(dict(seed=seed, stage=name, acc=dec.acc(y,p), nmi=dec.nmi(y,p),
                             ari=dec.ari(y,p), epochs=history[-1][0] if name=='dec' else 0))
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)


if __name__ == '__main__':
    main()
