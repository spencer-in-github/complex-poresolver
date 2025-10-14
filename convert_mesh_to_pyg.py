#!/usr/bin/env python3
"""
Convert V/E Flow txt pairs into PyTorch Geometric graphs (node-wise supervision).

Assumptions:
- Each V_Flow_XXXXX.txt row:  x, y, vx, vy  (vx,vy are targets to predict)
- Each E_Flow_XXXXX.txt row:  xc, yc, ex, ey (optional auxiliary element features; not required)
- A "field" (one sample) is the pair with the same numeric suffix XXXXX.
- We build k-NN edges over vertex coordinates (default k=16).
- Inputs (node features) start as just [x, y]. You can add more channels later (BCs, params, etc.).
- We split by field ID: 80% train, 10% val, 10% test.

Outputs:
- /out_dir/{train,val,test}.pt    : lists of PyG Data objects
- /out_dir/norm_stats.pt          : normalization stats (mean/std) for x & y over the train split

Usage:
  python convert_mesh_to_pyg.py --data_dir /path/to/folder --out_dir /path/to/out --k 16 --seed 42
"""
import os, re, glob, random, argparse
import numpy as np
import torch

def natural_key(s: str):
    # Sort strings by any number inside (e.g., 09980)
    return [int(t) if t.isdigit() else t for t in re.findall(r'\d+|\D+', s)]

def list_field_ids(data_dir):
    v_files = glob.glob(os.path.join(data_dir, 'V_Flow_*.txt'))
    ids = []
    for vf in v_files:
        m = re.search(r'V_Flow_(\d+)\.txt$', os.path.basename(vf))
        if m:
            ids.append(m.group(1))
    return sorted(set(ids))

def load_vertices(path):
    """Returns:
      pos: (N,2) float32
      y  : (N,2) float32  # targets (vx,vy)
    """
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"{path} must have at least 4 columns: x y vx vy")
    pos = arr[:, :2].astype(np.float32)
    y   = arr[:, 2:4].astype(np.float32)
    return pos, y

def load_elements(path):
    """Optional: element-centered data (xc, yc, ex, ey). Not required for this baseline."""
    if not os.path.exists(path):
        return None, None
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None, None
    pos_e = arr[:, :2].astype(np.float32)     # (E,2)
    feat_e = arr[:, 2:].astype(np.float32) if arr.shape[1] > 2 else None
    return pos_e, feat_e

def knn_graph_numpy(pos, k=16):
    """Brute-force kNN (no torch_cluster). Returns undirected edge_index (2,M)."""
    N = pos.shape[0]
    # Compute squared distances
    d2 = np.sum((pos[None, :, :] - pos[:, None, :])**2, axis=-1)  # (N,N)
    np.fill_diagonal(d2, np.inf)
    # For each node, pick k nearest neighbors
    kk = min(k, max(1, N-1))
    knn = np.argpartition(d2, kth=kk-1, axis=1)[:, :kk]  # (N,k)
    src = np.repeat(np.arange(N), knn.shape[1])
    dst = knn.reshape(-1)
    # Make undirected by adding reverse and removing duplicates
    edges = np.stack([src, dst], axis=0)
    edges_rev = np.stack([dst, src], axis=0)
    edges = np.concatenate([edges, edges_rev], axis=1)
    # Remove self-loops and duplicates
    mask = edges[0] != edges[1]
    edges = edges[:, mask]
    # Unique columns
    tuples = set()
    uniq_src, uniq_dst = [], []
    for s, d in zip(edges[0], edges[1]):
        key = (int(s), int(d))
        if key not in tuples:
            tuples.add(key)
            uniq_src.append(s); uniq_dst.append(d)
    edge_index = np.stack([np.array(uniq_src, dtype=np.int64),
                           np.array(uniq_dst, dtype=np.int64)], axis=0)
    return edge_index

def build_data_object(pos, y, k=16):
    """Build a minimal PyG-like dict to be torch.save-able."""
    edge_index = knn_graph_numpy(pos, k=k)  # (2,M)
    src, dst = edge_index
    dx = pos[dst] - pos[src]          # (M,2)
    dist = np.linalg.norm(dx, axis=1, keepdims=True)  # (M,1)
    edge_attr = np.concatenate([dx, dist], axis=1).astype(np.float32)  # (M,3)
    data = {
        'x': torch.from_numpy(pos.copy()),        # start with just coordinates as features
        'pos': torch.from_numpy(pos.copy()),
        'y': torch.from_numpy(y.copy()),
        'edge_index': torch.from_numpy(edge_index.astype(np.int64)),
        'edge_attr': torch.from_numpy(edge_attr),
    }
    return data

def compute_norm_stats(datas):
    xs = torch.cat([d['x'] for d in datas], dim=0).float()
    ys = torch.cat([d['y'] for d in datas], dim=0).float()
    x_mean, x_std = xs.mean(0), xs.std(0).clamp_min(1e-8)
    y_mean, y_std = ys.mean(0), ys.std(0).clamp_min(1e-8)
    return {'x_mean': x_mean, 'x_std': x_std, 'y_mean': y_mean, 'y_std': y_std}

def normalize_inplace(datas, stats):
    for d in datas:
        d['x'] = (d['x'].float() - stats['x_mean']) / stats['x_std']
        d['y'] = (d['y'].float() - stats['y_mean']) / stats['y_std']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str, required=True, help='Folder with V_Flow_*.txt and E_Flow_*.txt')
    ap.add_argument('--out_dir', type=str, required=True)
    ap.add_argument('--k', type=int, default=16, help='k for kNN graph')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--train_frac', type=float, default=0.8)
    ap.add_argument('--val_frac', type=float, default=0.1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)

    field_ids = list_field_ids(args.data_dir)
    if not field_ids:
        raise RuntimeError('No V_Flow_*.txt files found.')

    # split by field id
    ids = field_ids[:]
    random.shuffle(ids)
    n = len(ids)
    n_train = max(1, int(n * args.train_frac))
    n_val = max(1, int(n * args.val_frac))
    n_test = max(1, n - n_train - n_val)
    if n_train + n_val + n_test > n:
        n_test = n - n_train - n_val

    train_ids = set(ids[:n_train])
    val_ids   = set(ids[n_train:n_train+n_val])
    test_ids  = set(ids[n_train+n_val:])

    print(f'Total fields: {n} | train: {len(train_ids)} | val: {len(val_ids)} | test: {len(test_ids)}')

    splits = {'train': [], 'val': [], 'test': []}

    for fid in field_ids:
        v_path = os.path.join(args.data_dir, f'V_Flow_{fid}.txt')
        e_path = os.path.join(args.data_dir, f'E_Flow_{fid}.txt')
        if not os.path.exists(v_path):
            print(f'[WARN] Missing {v_path}, skipping')
            continue
        pos, y = load_vertices(v_path)
        # optional: pos_e, feat_e = load_elements(e_path)  # not used for now
        data = build_data_object(pos, y, k=args.k)

        if fid in train_ids:
            splits['train'].append(data)
        elif fid in val_ids:
            splits['val'].append(data)
        else:
            splits['test'].append(data)

    # normalization (train only)
    stats = compute_norm_stats(splits['train'])
    normalize_inplace(splits['train'], stats)
    normalize_inplace(splits['val'],   stats)
    normalize_inplace(splits['test'],  stats)

    # save
    torch.save(splits['train'], os.path.join(args.out_dir, 'train.pt'))
    torch.save(splits['val'],   os.path.join(args.out_dir, 'val.pt'))
    torch.save(splits['test'],  os.path.join(args.out_dir, 'test.pt'))
    torch.save(stats,           os.path.join(args.out_dir, 'norm_stats.pt'))
    print('Saved to:', args.out_dir)

if __name__ == '__main__':
    main()
