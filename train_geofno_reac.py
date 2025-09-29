#!/usr/bin/env python3
import os, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from neuralop.models.gino import GINO
from neuralop.training.trainer import Trainer


# ---------------------------
# Data loader: wide -> long (x,y,t)->c
# ---------------------------
def load_xy_t_c_from_folder(
    data_dir: str,
    pattern: str = "*_Reac_*.txt",
    assume_header: bool = False,   # your sample looks headerless
    delim=None,                    # autodetect
    dtype=np.float32,
    times: np.ndarray = None,  # if None -> 0..K-1
):
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    assert files, f"No files matched {pattern} in {data_dir}"

    X_list, Y_list, used = [], [], []
    K_ref = None

    for f in files:
        # Try pandas first to handle arbitrary whitespace; fallback to numpy
        try:
            df = pd.read_csv(f, sep=delim, header=0 if assume_header else None, engine="python")
        except Exception:
            arr = np.loadtxt(f)
            df = pd.DataFrame(arr)

        arr = df.to_numpy(dtype=dtype)
        assert arr.shape[1] >= 3, f"{f} must have >=3 columns (x,y, c(t0..)). Got {arr.shape[1]}"
        xy = arr[:, :2]                         # (N_pts, 2)
        C  = arr[:, 2:]                         # (N_pts, K)

        # consistency check across files
        K = C.shape[1]
        if K_ref is None:
            K_ref = K
            print(f"Detected K={K} timesteps per point from {f}")
        else:
            if K > K_ref:
                print(f"⚠️ Warning: {f} has {K} timesteps; truncating to K_ref={K_ref}.")
                C = C[:, :K_ref]
                K = K_ref
            elif K < K_ref:
                raise ValueError(
                    f"File {f} has fewer timesteps ({K}) than K_ref ({K_ref}). "
                    "Ensure all files have at least K_ref columns of concentrations."
                )

        # build time vector with the (possibly truncated) K
        if times is None:
            t = np.arange(K, dtype=dtype)
        else:
            t = np.asarray(times, dtype=dtype)
            if t.shape[0] < K:
                raise ValueError(f"Provided times has length {t.shape[0]} < K={K}")
            elif t.shape[0] > K:
                print(f"⚠️ Warning: times has {t.shape[0]} entries; truncating to first {K}.")
                t = t[:K]


        # expand to long form: for each point i and each time k, sample (x_i, y_i, t_k) -> c_i,k
        N = xy.shape[0]
        xy_rep = np.repeat(xy, K, axis=0)                   # (N*K, 2)
        t_tile = np.tile(t.reshape(-1, 1), (N, 1)).reshape(-1, 1)  # (N*K, 1)
        X = np.concatenate([xy_rep, t_tile], axis=1)        # (N*K, 3)
        Y = C.reshape(-1, 1)                                 # (N*K, 1)

        X_list.append(X); Y_list.append(Y); used.append(f)

    X_all = np.concatenate(X_list, axis=0)
    Y_all = np.concatenate(Y_list, axis=0)
    return X_all, Y_all, used, (K_ref, times if times is not None else np.arange(K_ref, dtype=dtype))


def make_point_split(N, val_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_val = int(N * val_frac)
    return perm[n_val:], perm[:n_val]  # train_idx, val_idx


# ---------------------------
# Datasets (same semantics)
# ---------------------------
class GlobalPointsDataset(Dataset):
    def __init__(self, X, Y, points_per_batch=8192, steps_per_epoch=500, seed=0):
        super().__init__()
        assert X.shape[0] == Y.shape[0]
        self.X, self.Y = X, Y
        self.N = X.shape[0]
        self.ppb = int(points_per_batch)
        self.spe = int(steps_per_epoch)
        self.rng = np.random.default_rng(seed)

    def __len__(self): return self.spe

    def __getitem__(self, _):
        replace = self.ppb > self.N
        idx = self.rng.choice(self.N, size=self.ppb, replace=replace)
        x = torch.from_numpy(self.X[idx])
        y = torch.from_numpy(self.Y[idx])
        return {"x": x, "y": y}


class FixedSetDataset(Dataset):
    def __init__(self, X, Y, max_points=None):
        super().__init__()
        assert X.shape[0] == Y.shape[0]
        if max_points is not None and max_points < X.shape[0]:
            X, Y = X[:max_points], Y[:max_points]
        self.X = torch.from_numpy(X)
        self.Y = torch.from_numpy(Y)

    def __len__(self): return 1
    def __getitem__(self, _): return {"x": self.X, "y": self.Y}


def passthrough(b): return b[0]


# ---------------------------
# GINO wrapper for (x,y,t)->c
# ---------------------------
class GINOWrapper(nn.Module):
    def __init__(self, gino_model, n_latent_xy=16, n_latent_t=8, mins=None, ranges=None, y_mean=None, y_std=None):
        super().__init__()
        self.gino = gino_model
        self.n_latent_xy = n_latent_xy
        self.n_latent_t  = n_latent_t

        # input normalization
        self.register_buffer("mins",   torch.from_numpy(mins.astype(np.float32)) if mins is not None else None)   # (3,)
        self.register_buffer("ranges", torch.from_numpy(ranges.astype(np.float32)) if ranges is not None else None)

        # optional target standardization (helps regression stability)
        self.register_buffer("y_mean", torch.tensor(float(y_mean), dtype=torch.float32) if y_mean is not None else None)
        self.register_buffer("y_std",  torch.tensor(float(y_std),  dtype=torch.float32) if y_std  is not None else None)

    def forward(self, x, y=None, **kwargs):
        # x: (B,3) if batched tensors are concatenated by our Dataset (we pass as a single batch dict)
        device = x.device

        # normalize inputs to ~[0,1]
        if self.mins is not None and self.ranges is not None:
            x = (x - self.mins) / torch.clamp(self.ranges, min=1e-8)

        # positions (now 3D: x,y,t)
        input_geom    = x
        output_queries = x

        # 3D latent grid over [0,1]^3
        gx = torch.linspace(0, 1, self.n_latent_xy, device=device)
        gy = torch.linspace(0, 1, self.n_latent_xy, device=device)
        gt = torch.linspace(0, 1, self.n_latent_t,  device=device)
        mx, my, mt = torch.meshgrid(gx, gy, gt, indexing="ij")
        latent_queries = torch.stack([mx, my, mt], dim=-1)   # (Lx, Ly, Lt, 3)

        # features: [1, x, y, t] -> in_channels=4
        ones = torch.ones((input_geom.shape[0], 1), device=device)
        # x_input = torch.cat([ones, input_geom], dim=1)
        x_input = input_geom   # (N,3)

        out = self.gino(input_geom, latent_queries, output_queries, x=x_input)  # -> (B, 1)
        # de-standardize prediction if we standardized targets
        if self.y_mean is not None and self.y_std is not None:
            out = out * torch.clamp(self.y_std, min=1e-8) + self.y_mean
        return out

    # (optional) checkpoints
    def save_checkpoint(self, save_dir: str, save_name: str = "model"):
        os.makedirs(save_dir, exist_ok=True)
        torch.save({"state_dict": self.state_dict()}, os.path.join(save_dir, f"{save_name}.pt"))

    def load_checkpoint(self, load_dir: str, load_name: str = "model", map_location=None, strict: bool = True):
        ckpt = torch.load(os.path.join(load_dir, f"{load_name}.pt"), map_location=map_location)
        self.load_state_dict(ckpt.get("state_dict", ckpt), strict=strict)


# ---------------------------
# Training
# ---------------------------
def main():
    # ===== CONFIGURE for data/ReacFile =====
    DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "R")
    PATTERN = "*_Reac_*.txt"       # or "*.csv"
    ASSUME_HEADER = False   # your sample was headerless
    DELIM = None            # auto
    TIMES = None            # or np.array([...]) if you have real time values

    seed = 0
    points_per_batch = 8192
    steps_per_epoch  = 500
    n_epochs = 100
    # points_per_batch = 100
    # steps_per_epoch  = 1
    # n_epochs = 1
    val_frac = 0.1
    val_max_points = None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device {device}") 

    torch.manual_seed(seed); np.random.seed(seed)

    # ---- Load & reshape
    X_all, Y_all, files, (K, Tvec) = load_xy_t_c_from_folder(
        DATA_DIR, pattern=PATTERN, assume_header=ASSUME_HEADER, delim=DELIM, dtype=np.float32, times=TIMES
    )
    N = X_all.shape[0]
    print(f"Loaded {len(files)} files from {DATA_DIR}")
    print(f"Expanded samples: {N:,} (K timesteps per point: {K})  X shape {X_all.shape}, Y shape {Y_all.shape}")

    # ---- Split
    train_idx, val_idx = make_point_split(N, val_frac=val_frac, seed=seed)
    X_tr, Y_tr = X_all[train_idx], Y_all[train_idx]
    X_va, Y_va = X_all[val_idx],  Y_all[val_idx]
    print(f"Train: {X_tr.shape[0]:,} | Val: {X_va.shape[0]:,}")

    # ---- Normalize inputs (per-dimension x,y,t)
    mins   = X_tr.min(axis=0)           # (3,)
    ranges = X_tr.max(axis=0) - mins

    # ---- (Optional) standardize targets
    y_mean = float(Y_tr.mean())
    y_std  = float(Y_tr.std() + 1e-12)

    # ---- Datasets & Loaders
    train_ds = GlobalPointsDataset(X_tr, Y_tr, points_per_batch=points_per_batch, steps_per_epoch=steps_per_epoch, seed=seed)
    val_ds   = FixedSetDataset(X_va, Y_va, max_points=val_max_points)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=passthrough)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False, collate_fn=passthrough)
    test_loaders = {"val": val_loader}

    # ---- Model
    # in_channels = 1 (bias) + 3 (x,y,t) = 4 ; out_channels = 1 (concentration)

    # SZ: if we change the in_channels to 4,
    # we also need to change the fno_in_chanels to match the internal MLP in GINO
    gino = GINO(
        in_channels=3,
        out_channels=1,
        gno_coord_dim=3,
        gno_coord_embed_dim=24,
        gno_radius=0.15,              # you can tune this spatial-temporal neighborhood radius
        fno_n_modes=[12, 12, 6],      # 3D modes (x,y,t); tune as needed
        fno_hidden_channels=64,
        gno_use_open3d=False,
    )

    model = GINOWrapper(
        gino_model=gino,
        n_latent_xy=16, n_latent_t=8,   # small 3D latent grid
        mins=mins, ranges=ranges,
        y_mean=y_mean, y_std=y_std
    ).to(device)

    # ---- Sanity forward
    with torch.no_grad():
        batch = next(iter(train_loader))
        x = batch["x"].to(device)
        yhat = model(x)
        print(f"Sanity: x {tuple(x.shape)} -> yhat {tuple(yhat.shape)}")

    # ---- Optimizer / Scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    # ---- Trainer
    trainer = Trainer(model=model, n_epochs=n_epochs, device=device, verbose=True)
    trainer.train(
        train_loader=train_loader,
        test_loaders=test_loaders,
        optimizer=optimizer,
        scheduler=scheduler,
        training_loss=None,   # default LpLoss
        eval_losses=None,
        save_every=10,
        save_dir="./checkpoints_reac_files",
    )


if __name__ == "__main__":
    main()
