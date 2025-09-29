#!/usr/bin/env python3
import os, glob
import numpy as np
import pandas as pd
import torch
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, TriAnalyzer

# --------------------
# CONFIG
# --------------------
CHECKPOINT_DIR = "./checkpoints_reac_files"
CHECKPOINT_NAME = "model.pt"      # your uploaded model
OUTDIR = "./inference_plots"

# Option A: evaluate files with same format as training (x, y, c(t0..))
DATA_DIR = "./data/ReacFile"      # <- change to your unseen folder
PATTERN  = "*_Reac_*.txt"         # or "*.csv"

# Choose time step:
#   TIME_MODE="index" -> pick column index (0-based into the concentration-time columns)
#   TIME_MODE="value" -> supply an actual time value; wrapper will normalize internally
TIME_MODE = "index"
K = 0               # if TIME_MODE="index"
T_VALUE = 0.0       # if TIME_MODE="value"

# Option B: evaluate arbitrary coordinates at a time value
COORDS_CSV = None   # e.g., "./coords_unseen.csv" with columns ["x","y"]; set to a str to enable
COORDS_T_VALUE = 0.0

# Plot style
DPI = 300
CMAP = "viridis"
FIGSIZE = (6, 4)
POINT_ALPHA = 0.75
TITLE = "Predicted concentration"

# --------------------
# Model definition (must match training)
# --------------------
# You trained with a GINOWrapper around neuralop.models.gino.GINO
# To load, we rebuild the same shapes and then load the state_dict.
# (If you changed these hyperparameters during training, mirror them here.)
try:
    from neuralop.models.gino import GINO
except ImportError as e:
    raise SystemExit(
        "neuralop is not installed in this environment. "
        "Install your training environment (pip/conda) so imports succeed."
    )

import torch.nn as nn

class GINOWrapper(nn.Module):
    def __init__(self, gino_model, n_latent_xy=16, n_latent_t=8, mins=None, ranges=None, y_mean=None, y_std=None):
        super().__init__()
        self.gino = gino_model
        self.n_latent_xy = n_latent_xy
        self.n_latent_t  = n_latent_t

        # normalization buffers (populated by checkpoint load)
        self.register_buffer("mins",   torch.as_tensor(mins,   dtype=torch.float32) if mins   is not None else None)
        self.register_buffer("ranges", torch.as_tensor(ranges, dtype=torch.float32) if ranges is not None else None)
        self.register_buffer("y_mean", torch.as_tensor(y_mean, dtype=torch.float32) if y_mean is not None else None)
        self.register_buffer("y_std",  torch.as_tensor(y_std,  dtype=torch.float32) if y_std  is not None else None)

    def forward(self, x):
        # normalize inputs to ~[0,1] with training mins/ranges
        if self.mins is not None and self.ranges is not None:
            x = (x - self.mins) / torch.clamp(self.ranges, min=1e-8)

        # positions (3D: x,y,t)
        input_geom     = x
        output_queries = x

        # 3D latent grid over [0,1]^3
        gx = torch.linspace(0, 1, self.n_latent_xy, device=x.device)
        gy = torch.linspace(0, 1, self.n_latent_xy, device=x.device)
        gt = torch.linspace(0, 1, self.n_latent_t,  device=x.device)
        mx, my, mt = torch.meshgrid(gx, gy, gt, indexing="ij")
        latent_queries = torch.stack([mx, my, mt], dim=-1)

        # inputs to GINO — you trained with in_channels=3 (x,y,t)
        out = self.gino(input_geom, latent_queries, output_queries, x=input_geom)

        # de-standardize if present
        if self.y_mean is not None and self.y_std is not None:
            out = out * torch.clamp(self.y_std, min=1e-8) + self.y_mean
        return out

def build_model_device(map_location=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if map_location is None:
        map_location = device

    gino = GINO(
        in_channels=3,
        out_channels=1,
        gno_coord_dim=3,
        gno_coord_embed_dim=24,
        gno_radius=0.15,
        fno_n_modes=[12, 12, 6],
        fno_hidden_channels=64,
        gno_use_open3d=False,
    )

    model = GINOWrapper(
        gino_model=gino,
        n_latent_xy=16,
        n_latent_t=8,
        mins=None, ranges=None, y_mean=None, y_std=None
    ).to(device)

    # Load checkpoint
    ckpt_path = os.path.join(CHECKPOINT_DIR, CHECKPOINT_NAME)
    ckpt = torch.load(ckpt_path, map_location=map_location)
    state = ckpt.get("state_dict", ckpt)  # supports raw state_dict or wrapped {"state_dict": ...}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, device

# --------------------
# Data utilities
# --------------------
def read_matrix_file(path, assume_header=False, delim=None, dtype=np.float32):
    # returns: xy (N,2), C (N,K)
    try:
        df = pd.read_csv(path, sep=delim, header=0 if assume_header else None, engine="python")
    except Exception:
        arr = np.loadtxt(path)
        df = pd.DataFrame(arr)
    arr = df.to_numpy(dtype=dtype)
    if arr.shape[1] < 3:
        raise ValueError(f"{path} must have at least 3 columns: x, y, c(t0..). Got {arr.shape[1]}")
    xy = arr[:, :2]
    C  = arr[:, 2:]
    return xy, C

def build_xt_from_xy_time(xy, time_value):
    # xy: (N,2) raw physical units; time_value: raw physical time
    tcol = np.full((xy.shape[0], 1), float(time_value), dtype=np.float32)
    X = np.concatenate([xy.astype(np.float32), tcol], axis=1)  # (N,3)
    return X

# --------------------
# Plotting
# --------------------
def plot_scattered_field(xy, c, title, outpath,
                         figsize=(6,4), dpi=300, cmap="viridis",
                         point_alpha=0.75, levels=20,
                         mask_flat=True, flat_thresh=0.01,
                         mask_long_edges=True, edge_factor=2.5,
                         show_mesh=False):
    """
    xy: (N,2) points
    c:  (N,) values aligned with xy
    mask_flat: remove skinny/degenerate triangles
    mask_long_edges: remove triangles with an edge much longer than median spacing (avoid bridging gaps)
    """

    # --- basic checks & cleaning ---
    xy = np.asarray(xy, dtype=float)
    c  = np.asarray(c,  dtype=float).reshape(-1)
    assert xy.ndim == 2 and xy.shape[1] == 2, "xy must be (N,2)"
    assert c.shape[0] == xy.shape[0], "c length must match xy rows"

    # drop NaNs (both in xy or c)
    good = np.isfinite(xy).all(axis=1) & np.isfinite(c)
    xy, c = xy[good], c[good]
    x, y = xy[:,0], xy[:,1]

    # --- triangulate ---
    triang = Triangulation(x, y)

    # optional: mask “flat” triangles (numerical artifacts)
    if mask_flat:
        tri_an = TriAnalyzer(triang)
        mask = tri_an.get_flat_tri_mask(min_circle_ratio=flat_thresh)
        triang.set_mask(mask if mask is not None else None)

    # optional: mask triangles that span long edges (avoid bridging sparse gaps)
    if mask_long_edges:
        # compute edge lengths and mask triangles with edges above threshold
        triangles = triang.triangles
        pts = np.c_[x, y]
        def edge_lengths(t):
            p = pts[t]
            a = np.linalg.norm(p[0]-p[1])
            b = np.linalg.norm(p[1]-p[2])
            c_ = np.linalg.norm(p[2]-p[0])
            return max(a,b,c_)
        max_edges = np.apply_along_axis(edge_lengths, 1, triangles)
        # robust scale: median edge among all triangle max-edges
        med = np.median(max_edges)
        long_mask = max_edges > (edge_factor * med)
        if triang.mask is None:
            triang.set_mask(long_mask)
        else:
            triang.set_mask(triang.mask | long_mask)

    # --- plot ---
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "figure.dpi": dpi,
    })

    fig, ax = plt.subplots(figsize=figsize)
    tc = ax.tricontourf(triang, c, levels=levels, cmap=cmap)
    ax.scatter(x, y, s=8, alpha=point_alpha)
    if show_mesh:
        ax.triplot(triang, lw=0.3, alpha=0.4)

    cb = plt.colorbar(tc, ax=ax, shrink=0.9)
    cb.set_label("Concentration")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight", dpi=dpi)
    plt.close(fig)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, TriAnalyzer

def _build_triang(xy, mask_flat=True, flat_thresh=0.01, mask_long_edges=True, edge_factor=2.5):
    x, y = xy[:,0], xy[:,1]
    triang = Triangulation(x, y)
    if mask_flat:
        tri_an = TriAnalyzer(triang)
        mask = tri_an.get_flat_tri_mask(min_circle_ratio=flat_thresh)
        if mask is not None:
            triang.set_mask(mask)
    if mask_long_edges:
        tris = triang.triangles
        pts = xy
        def max_edge(t):
            p = pts[t]
            a = np.linalg.norm(p[0]-p[1])
            b = np.linalg.norm(p[1]-p[2])
            c = np.linalg.norm(p[2]-p[0])
            return max(a,b,c)
        max_edges = np.apply_along_axis(max_edge, 1, tris)
        med = np.median(max_edges)
        long_mask = max_edges > (edge_factor * med)
        triang.set_mask(long_mask if triang.mask is None else (triang.mask | long_mask))
    return triang

def plot_pred_vs_true(
    xy, c_pred, c_true, title_pred="Predicted", title_true="Ground truth (t=0)",
    outpath="pred_vs_true.png", cmap="viridis", dpi=300, figsize=(20,8),
    show_mesh=False, scatter_alpha=0.7, levels=20, also_error=True
):
    """
    xy: (N,2)
    c_pred: (N,)
    c_true: (N,)  # ground truth at t=0 (aligned with xy)
    """
    # clean / align
    xy = np.asarray(xy, float)
    c_pred = np.asarray(c_pred, float).reshape(-1)
    c_true = np.asarray(c_true, float).reshape(-1)
    good = np.isfinite(xy).all(axis=1) & np.isfinite(c_pred) & np.isfinite(c_true)
    xy, c_pred, c_true = xy[good], c_pred[good], c_true[good]

    # common color scale
    vmin = np.nanmin([c_pred.min(), c_true.min()])
    vmax = np.nanmax([c_pred.max(), c_true.max()])
    if vmin == vmax:
        vmax = vmin + 1e-6

    triang = _build_triang(xy)

    # layout: 2 or 3 panels
    ncols = 3 if also_error else 2
    fig, axes = plt.subplots(1, ncols, figsize=figsize, dpi=dpi, constrained_layout=True)

    # panel 1: predicted
    ax = axes[0]
    tc = ax.tricontourf(triang, c_pred, levels=levels, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.scatter(xy[:,0], xy[:,1], s=0.1, alpha=scatter_alpha)
    if show_mesh:
        ax.triplot(triang, lw=0.3, alpha=0.4)
    ax.set_aspect("equal", adjustable="box"); ax.set_title(title_pred)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    cb = fig.colorbar(tc, ax=ax, shrink=0.9); cb.set_label("Concentration")

    # panel 2: ground truth
    ax = axes[1]
    tc2 = ax.tricontourf(triang, c_true, levels=levels, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.scatter(xy[:,0], xy[:,1], s=0.1, alpha=scatter_alpha)
    if show_mesh:
        ax.triplot(triang, lw=0.3, alpha=0.4)
    ax.set_aspect("equal", adjustable="box"); ax.set_title(title_true)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    cb2 = fig.colorbar(tc2, ax=ax, shrink=0.9); cb2.set_label("Concentration")

    # optional error map
    if also_error:
        err = c_pred - c_true
        emx = np.nanmax(np.abs(err))
        ax = axes[2]
        tce = ax.tricontourf(triang, err, levels=levels, vmin=-emx, vmax=emx, cmap="coolwarm")
        ax.scatter(xy[:,0], xy[:,1], s=0.1, alpha=scatter_alpha)
        if show_mesh:
            ax.triplot(triang, lw=0.3, alpha=0.4)
        ax.set_aspect("equal", adjustable="box"); ax.set_title("Error (pred - true)")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        cb3 = fig.colorbar(tce, ax=ax, shrink=0.9); cb3.set_label("Δ concentration")

    fig.suptitle("Prediction vs Ground Truth", fontsize=12)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

    # quick metrics
    mae = float(np.mean(np.abs(c_pred - c_true)))
    rmse = float(np.sqrt(np.mean((c_pred - c_true)**2)))
    # R^2 (with safe guard)
    ybar = float(np.mean(c_true))
    ss_tot = float(np.sum((c_true - ybar)**2)) + 1e-12
    ss_res = float(np.sum((c_true - c_pred)**2))
    r2 = 1.0 - ss_res/ss_tot
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


# --------------------
# Inference helpers
# --------------------
@torch.no_grad()
def predict_for_xy_time(model, device, xy, t_value, batch=200_000):
    # Evaluate in chunks for memory safety
    X = build_xt_from_xy_time(xy, t_value)
    preds = np.empty((X.shape[0],), dtype=np.float32)

    # send mins/ranges to same device for broadcast in forward
    X_tensor = torch.from_numpy(X).to(device)
    out_list = []
    for i in range(0, X_tensor.shape[0], batch):
        sl = slice(i, i+batch)
        yhat = model(X_tensor[sl])  # (n,1)
        out_list.append(yhat.squeeze(-1).detach().cpu().numpy())
    preds = np.concatenate(out_list, axis=0)
    return preds

# --------------------
# Main workflow
# --------------------
def main():
    model, device = build_model_device()
    os.makedirs(OUTDIR, exist_ok=True)

    # -------- Option A: folder of unseen files in training-like format
    files = sorted(glob.glob(os.path.join(DATA_DIR, PATTERN))) if os.path.isdir(DATA_DIR) else []
    for f in files:
        xy, C = read_matrix_file(f)

        if TIME_MODE == "index":
            k = int(K)
            if not (0 <= k < C.shape[1]):
                raise ValueError(f"k={k} out of range for {os.path.basename(f)} with K={C.shape[1]}")
            # You *could* just use C[:,k], but we go through the model to be consistent:
            t_for_k = k  # if your physical times were 0..K-1 during training
            c_pred = predict_for_xy_time(model, device, xy, t_for_k)
            title = f"{TITLE} (k={k})"
            outpng = os.path.join(OUTDIR, f"{os.path.splitext(os.path.basename(f))[0]}_k{k}_pred.png")

        elif TIME_MODE == "value":
            t_for_value = float(T_VALUE)
            c_pred = predict_for_xy_time(model, device, xy, t_for_value)
            title = f"{TITLE} (t={t_for_value})"
            outpng = os.path.join(OUTDIR, f"{os.path.splitext(os.path.basename(f))[0]}_t{t_for_value:g}_pred.png")
        else:
            raise ValueError("TIME_MODE must be 'index' or 'value'.")

        #plot_scattered_field(xy, c_pred, title, outpng)

        # inside main(), in the Option A loop

        # --- compare vs ground truth and save side-by-side figure + metrics ---
        c_true = C[:, k]
        metrics = plot_pred_vs_true(
            xy,
            c_pred=c_pred,
            c_true=c_true,
            title_pred=f"Predicted (t={k})",
            title_true=f"Ground truth (t={k})",
            outpath=os.path.join(OUTDIR, f"{os.path.splitext(os.path.basename(f))[0]}_t0_pred_vs_true.png"),
            also_error=True,
            show_mesh=False
        )
        print(f"[t=0] {os.path.basename(f)} metrics:", metrics)

        print(f"✅ Wrote {outpng}")

    # -------- Option B: custom coords + time
    if COORDS_CSV:
        dfc = pd.read_csv(COORDS_CSV)
        assert {"x","y"} <= set(dfc.columns), "COORDS_CSV must have columns x,y"
        xy = dfc[["x","y"]].to_numpy(dtype=np.float32)

        c_pred = predict_for_xy_time(model, device, xy, float(COORDS_T_VALUE))
        outpng = os.path.join(OUTDIR, f"custom_coords_t{float(COORDS_T_VALUE):g}_pred.png")
        plot_scattered_field(xy, c_pred, f"{TITLE} (t={COORDS_T_VALUE})", outpng)
        print(f"✅ Wrote {outpng}")

if __name__ == "__main__":
    main()
