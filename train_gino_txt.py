import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

from neuralop.models.gino import GINO
from neuralop.training.trainer import Trainer


# ---------------------------
# Utilities
# ---------------------------
def load_all_flow_txt(data_dir, pattern="*_Flow_*.txt", dtype=np.float32, return_file_ids=False):
    import glob, os
    xs, ys, files = [], [], []
    file_ids = []
    for fid, path in enumerate(sorted(glob.glob(os.path.join(data_dir, pattern)))):
        arr = np.loadtxt(path).astype(dtype)
        xy = arr[:, :2]; uv = arr[:, 2:4]
        xs.append(xy); ys.append(uv); files.append(path)
        if return_file_ids:
            file_ids.append(np.full(xy.shape[0], fid, dtype=np.int32))
    x_all = np.vstack(xs); y_all = np.vstack(ys)
    if return_file_ids:
        return x_all, y_all, files, np.concatenate(file_ids)
    return x_all, y_all, files


def make_point_split(N, val_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_val = int(N * val_frac)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return train_idx, val_idx


# ---------------------------
# Datasets
# ---------------------------
class GlobalPointsDataset(Dataset):
    """
    Virtual-mini-batch dataset:
    - Holds all (x,y) points in memory.
    - Each __getitem__ returns a random subset (mini-batch) of points.
    - __len__ controls how many steps per epoch.
    """
    def __init__(self, x_all, y_all, points_per_batch=8192, steps_per_epoch=500, seed=0):
        super().__init__()
        assert x_all.shape[0] == y_all.shape[0] # check sample size
        self.x_all = x_all
        self.y_all = y_all
        self.N = x_all.shape[0]
        self.points_per_batch = int(points_per_batch) # number of samples per batch
        self.steps_per_epoch = int(steps_per_epoch) # number of batches per epoch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.steps_per_epoch

    def __getitem__(self, _):
        replace = self.points_per_batch > self.N
        idx = self.rng.choice(self.N, size=self.points_per_batch, replace=replace)
        x = torch.from_numpy(self.x_all[idx])
        y = torch.from_numpy(self.y_all[idx])
        return {"x": x, "y": y}


class FixedSetDataset(Dataset):
    """
    Deterministic evaluation set:
    - Returns one batch (all points, or a capped subset).
    - __len__ = 1 to make a single evaluation batch.
    """
    def __init__(self, x, y, max_points=None):
        super().__init__()
        assert x.shape[0] == y.shape[0]
        if max_points is not None and max_points < x.shape[0]:
            idx = np.arange(max_points)
            x = x[idx]
            y = y[idx]
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return 1

    def __getitem__(self, _):
        return {"x": self.x, "y": self.y}


def passthrough(batch):
    # DataLoader with batch_size=1 gives a list of length 1; unwrap it.
    return batch[0]


# ---------------------------
# Model wrapper
# ---------------------------
class GINOWrapper(nn.Module):
    def __init__(self, gino_model, n_latent=32, mins=None, ranges=None):
        super().__init__()
        self.gino = gino_model
        self.n_latent = n_latent
        self.register_buffer("mins", torch.from_numpy(mins.astype(np.float32)) if mins is not None else None)
        self.register_buffer("ranges", torch.from_numpy(ranges.astype(np.float32)) if ranges is not None else None)

    def forward(self, x, y=None, **kwargs):
        device = x.device

        # normalize x to [0,1] if stats provided
        if self.mins is not None and self.ranges is not None:
            x = (x - self.mins) / torch.clamp(self.ranges, min=1e-8)

        input_geom = x                      # (N,2)
        output_queries = x

        # latent grid in [0,1]^2
        grid = torch.linspace(0, 1, self.n_latent, device=device)
        mx, my = torch.meshgrid(grid, grid, indexing="ij")
        latent_queries = torch.stack([mx, my], dim=-1)   # (L,L,2)

        # make 3-channel input features: [1, x, y]
        ones = torch.ones((input_geom.shape[0], 1), device=device)
        x_input = torch.cat([ones, input_geom], dim=1)   # (N,3)

        out = self.gino(input_geom, latent_queries, output_queries, x=x_input)
        return out
    
    def save_checkpoint(self, save_dir: str, save_name: str = "model"):
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"{save_name}.pt")
        torch.save({"state_dict": self.state_dict()}, path)

    def load_checkpoint(self, load_dir: str, load_name: str = "model",
                        map_location=None, strict: bool = True):
        path = os.path.join(load_dir, f"{load_name}.pt")
        ckpt = torch.load(path, map_location=map_location)
        state = ckpt.get("state_dict", ckpt)  # tolerate raw state_dict saves
        self.load_state_dict(state, strict=strict)



# ---------------------------
# Training script
# ---------------------------
def main():
    # ---- Config ----
    seed = 0
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    pattern = "*_Flow_*.txt"

    points_per_batch = 8192     # tune to fit GPU memory
    steps_per_epoch = 500       # how many updates per epoch
    n_epochs = 100
    val_frac = 0.1
    val_max_points = None       # or an int to cap validation size (e.g., 200_000)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- Load all points ----

    x_all, y_all, files, file_ids = load_all_flow_txt(data_dir, pattern=pattern, dtype=np.float32, return_file_ids=True)

    gss = GroupShuffleSplit(test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(gss.split(x_all, y_all, groups=file_ids))

    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val,   y_val   = x_all[val_idx],   y_all[val_idx]


    # x_all, y_all, files = load_all_flow_txt(data_dir, pattern=pattern, dtype=np.float32)
    # N = x_all.shape[0]
    print(f"Loaded {len(files)} files, total points: {x_all.shape[0]:,}")

    # # ---- Split points into train / val ----
    # train_idx, val_idx = make_point_split(N, val_frac=val_frac, seed=seed)
    # x_train, y_train = x_all[train_idx], y_all[train_idx]
    # x_val,   y_val   = x_all[val_idx],   y_all[val_idx]
    print(f"Train points: {x_train.shape[0]:,} | Val points: {x_val.shape[0]:,}")

    # ---- Datasets & Loaders ----
    train_ds = GlobalPointsDataset(
        x_train, y_train,
        points_per_batch=points_per_batch,
        steps_per_epoch=steps_per_epoch,
        seed=seed
    )
    val_ds = FixedSetDataset(x_val, y_val, max_points=val_max_points)

    # Important: batch_size=1 and passthrough collate because each dataset yields a full mini-batch dict
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=passthrough)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False, collate_fn=passthrough)
    test_loaders = {
        "test": val_loader   # your single DataLoader
    }

    # ---- Model ----
    gino = GINO(
        in_channels=3,
        out_channels=2,
        gno_coord_dim=2,
        gno_coord_embed_dim=16,
        gno_radius=0.1,
        fno_n_modes=[16, 16],
        fno_hidden_channels=64,
        gno_use_open3d=False,
    )
    model = GINOWrapper(gino).to(device)

    # quick sanity pass (one batch)
    with torch.no_grad():
        sample = next(iter(train_loader))
        out = model(sample["x"].to(device))
        print(f"Sanity forward: x={tuple(sample['x'].shape)} -> out={tuple(out.shape)}")

    # ---- Optimizer / Scheduler ----
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    # ---- Trainer ----
    trainer = Trainer(
        model=model,
        n_epochs=n_epochs,
        device=device,
        verbose=True,
    )

    trainer.train(
        train_loader=train_loader,
        test_loaders=test_loaders,     # keep API same as your original (single val loader)
        optimizer=optimizer,
        scheduler=scheduler,
        training_loss=None,          # default LpLoss in neuralop
        eval_losses=None,
        save_every=10,
        save_dir="./checkpoints",
    )

if __name__ == "__main__":
    main()
