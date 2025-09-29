#!/usr/bin/env python3
# infer_flow_and_plot.py
import os, glob
import numpy as np
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, TriAnalyzer

# ------------------ CONFIG ------------------
CHECKPOINT_PATH = "./checkpoints/model.pt"  # your uploaded model
UNSEEN_DIR      = "./data/UnseenFlow"  # <-- change me
PATTERN         = "*_Flow_*.txt"                 # files like [x, y, u, v]
OUTDIR          = "./flow_inference_plots"
DPI             = 300
FIGSIZE         = (10, 4)        # two panels (pred | true)
CMAP            = "viridis"
QUIVER_MAX_ARROWS = 600          # cap arrows to avoid clutter

# ------------------ MODEL (match training) ------------------
try:
    from neuralop.models.gino import GINO
except ImportError:
    raise SystemExit("Please install neuralop and your training env (GINO).")

class GINOWrapper(nn.Module):
    """
    Same idea as your training wrapper:
      - input_geom: (N,2) with [x,y]
      - constructs 3-ch input features [1,x,y]
      - builds 2D latent grid in [0,1]^2
      - out_channels=2 for (u,v)
      - optional normalization via mins/ranges buffers (if present in checkpoint)
    """
    def __init__(self, gino_model, n_latent=32, mins=None, ranges=None):
        super().__init__()
        self.gino = gino_model
        self.n_latent = n_latent
        if mins is None:
            self.register_buffer("mins",   None)
        else:
            self.register_buffer("mins",   torch.as_tensor(mins, dtype=torch.float32))
        if ranges is None:
            self.register_buffer("ranges", None)
        else:
            self.register_buffer("ranges", torch.as_tensor(ranges, dtype=torch.float32))

    def forward(self, x):
        device = x.device
        # normalize x-> [0,1] if stats available
        if self.mins is not None and self.ranges is not None:
            x = (x - self.mins) / torch.clamp(self.ranges, min=1e-8)

        input_geom = x                        # (N,2): [x,y]
        output_queries = x

        # latent grid (LxLx2) in [0,1]^2
        grid = torch.linspace(0, 1, self.n_latent, device=device)
        mx, my = torch.meshgrid(grid, grid, indexing="ij")
        latent_queries = torch.stack([mx, my], dim=-1)

        # features: [1, x, y]
        ones = torch.ones((input_geom.shape[0], 1), device=device)
        x_in = torch.cat([ones, input_geom], dim=1)   # (N,3)

        out = self.gino(input_geom, latent_queries, output_queries, x=x_in)  # (N,2)
        return out

def build_model(map_location=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if map_location is None:
        map_location = device

    gino = GINO(
        in_channels=3,
        out_channels=2,          # u,v
        gno_coord_dim=2,
        gno_coord_embed_dim=16,
        gno_radius=0.1,
        fno_n_modes=[16, 16],
        fno_hidden_channels=64,
        gno_use_open3d=False,
    )
    model = GINOWrapper(gino).to(device)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=map_location)
    state = ckpt.get("state_dict", ckpt)  # tolerate raw state_dict
    # Load buffers & weights even if some keys differ
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, device

# ------------------ IO ------------------
def read_flow_txt(path):
    """
    Expect at least 4 columns: x, y, u, v (extras are ignored).
    Returns xy: (N,2), uv: (N,2)
    """
    arr = np.loadtxt(path)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"{path} must have >=4 columns [x, y, u, v]. Got {arr.shape}")
    xy = arr[:, :2].astype(np.float32)
    uv = arr[:, 2:4].astype(np.float32)
    return xy, uv

# ------------------ METRICS ------------------
def vector_metrics(uv_pred, uv_true):
    """
    Per-component and vector (magnitude) metrics.
    Returns dict of MAE/RMSE/R2 for u, v, and |u|.
    """
    def _r2(yhat, y):
        y = y.astype(np.float64); yhat = yhat.astype(np.float64)
        ss_res = np.sum((y - yhat)**2)
        ss_tot = np.sum((y - np.mean(y))**2) + 1e-12
        return 1.0 - ss_res/ss_tot

    u_p, v_p = uv_pred[:,0], uv_pred[:,1]
    u_t, v_t = uv_true[:,0], uv_true[:,1]
    mag_p = np.linalg.norm(uv_pred, axis=1)
    mag_t = np.linalg.norm(uv_true, axis=1)

    mae_u  = float(np.mean(np.abs(u_p - u_t)))
    mae_v  = float(np.mean(np.abs(v_p - v_t)))
    mae_m  = float(np.mean(np.abs(mag_p - mag_t)))
    rmse_u = float(np.sqrt(np.mean((u_p - u_t)**2)))
    rmse_v = float(np.sqrt(np.mean((v_p - v_t)**2)))
    rmse_m = float(np.sqrt(np.mean((mag_p - mag_t)**2)))
    r2_u   = float(_r2(u_p, u_t))
    r2_v   = float(_r2(v_p, v_t))
    r2_m   = float(_r2(mag_p, mag_t))
    return {
        "MAE_u": mae_u, "RMSE_u": rmse_u, "R2_u": r2_u,
        "MAE_v": mae_v, "RMSE_v": rmse_v, "R2_v": r2_v,
        "MAE_mag": mae_m, "RMSE_mag": rmse_m, "R2_mag": r2_m
    }

# ------------------ PLOTTING ------------------
def _build_triang(xy, mask_flat=True, flat_thresh=0.01, mask_long_edges=True, edge_factor=2.5):
    x, y = xy[:,0], xy[:,1]
    triang = Triangulation(x, y)
    if mask_flat:
        tri_an = TriAnalyzer(triang)
        m = tri_an.get_flat_tri_mask(min_circle_ratio=flat_thresh)
        if m is not None:
            triang.set_mask(m)
    if mask_long_edges:
        tris = triang.triangles
        def max_edge(t):
            p0, p1, p2 = xy[t[0]], xy[t[1]], xy[t[2]]
            a = np.linalg.norm(p0 - p1); b = np.linalg.norm(p1 - p2); c = np.linalg.norm(p2 - p0)
            return max(a,b,c)
        max_edges = np.apply_along_axis(max_edge, 1, tris)
        med = np.median(max_edges)
        long_mask = max_edges > (edge_factor * med)
        triang.set_mask(long_mask if triang.mask is None else (triang.mask | long_mask))
    return triang

def _downsample_for_quiver(xy, uv, max_arrows=600):
    N = xy.shape[0]
    if N <= max_arrows:
        return xy, uv
    step = max(1, N // max_arrows)
    idx = np.arange(0, N, step)
    return xy[idx], uv[idx]

def plot_flow_side_by_side(xy, uv_pred, uv_true, outpng, title_pred="Predicted", title_true="Ground Truth"):
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "figure.dpi": DPI
    })

    # Magnitudes for background shading (shared scale)
    mag_p = np.linalg.norm(uv_pred, axis=1)
    mag_t = np.linalg.norm(uv_true, axis=1)
    vmin = np.nanmin([mag_p.min(), mag_t.min()])
    vmax = np.nanmax([mag_p.max(), mag_t.max()])
    if vmin == vmax:
        vmax = vmin + 1e-12

    triang = _build_triang(xy)

    # Downsample for quiver overlay
    xy_q_p, uv_q_p = _downsample_for_quiver(xy, uv_pred, QUIVER_MAX_ARROWS)
    xy_q_t, uv_q_t = _downsample_for_quiver(xy, uv_true, QUIVER_MAX_ARROWS)

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, constrained_layout=True)

    # Panel 1: Predicted
    ax = axes[0]
    tc = ax.tricontourf(triang, mag_p, levels=20, vmin=vmin, vmax=vmax, cmap=CMAP)
    ax.quiver(xy_q_p[:,0], xy_q_p[:,1], uv_q_p[:,0], uv_q_p[:,1], angles='xy', scale_units='xy', scale=None, width=0.002)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title_pred); ax.set_xlabel("x"); ax.set_ylabel("y")
    cb = fig.colorbar(tc, ax=ax, shrink=0.9); cb.set_label("|u|")

    # Panel 2: Ground Truth
    ax = axes[1]
    tc2 = ax.tricontourf(triang, mag_t, levels=20, vmin=vmin, vmax=vmax, cmap=CMAP)
    ax.quiver(xy_q_t[:,0], xy_q_t[:,1], uv_q_t[:,0], uv_q_t[:,1], angles='xy', scale_units='xy', scale=None, width=0.002)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title_true); ax.set_xlabel("x"); ax.set_ylabel("y")
    cb2 = fig.colorbar(tc2, ax=ax, shrink=0.9); cb2.set_label("|u|")

    os.makedirs(os.path.dirname(outpng), exist_ok=True)
    fig.savefig(outpng, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

# ------------------ INFERENCE ------------------
@torch.no_grad()
def predict_uv(model, device, xy, batch=200_000):
    """
    Chunked prediction for large N.
    xy: (N,2) float32
    returns uv_pred: (N,2)
    """
    xy_t = torch.from_numpy(xy).to(device)
    outs = []
    for i in range(0, xy_t.shape[0], batch):
        sl = slice(i, i+batch)
        yhat = model(xy_t[sl])            # (n,2)
        outs.append(yhat.detach().cpu().numpy().astype(np.float32))
    return np.vstack(outs)

def main():
    assert os.path.isfile(CHECKPOINT_PATH), f"Missing checkpoint: {CHECKPOINT_PATH}"
    assert os.path.isdir(UNSEEN_DIR), f"Missing unseen folder: {UNSEEN_DIR}"

    model, device = build_model()
    os.makedirs(OUTDIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(UNSEEN_DIR, PATTERN)))
    if not files:
        raise SystemExit(f"No files matched '{PATTERN}' in {UNSEEN_DIR}")

    all_metrics = []
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        outpng = os.path.join(OUTDIR, f"{base}_pred_vs_true.png")

        # load data
        xy, uv_true = read_flow_txt(f)

        # predict
        uv_pred = predict_uv(model, device, xy)

        # plot side-by-side
        plot_flow_side_by_side(xy, uv_pred, uv_true, outpng)
        print(f"✅ Saved {outpng}")

        # metrics
        m = vector_metrics(uv_pred, uv_true)
        m["file"] = base
        all_metrics.append(m)

    # write a quick CSV of metrics
    import csv
    csv_path = os.path.join(OUTDIR, "flow_inference_metrics.csv")
    keys = ["file","MAE_u","RMSE_u","R2_u","MAE_v","RMSE_v","R2_v","MAE_mag","RMSE_mag","R2_mag"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(all_metrics)
    print(f"📄 Metrics written to {csv_path}")

if __name__ == "__main__":
    main()
