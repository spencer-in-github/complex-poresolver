#!/usr/bin/env python3
"""
Minimal MeshGraphNet-style trainer (node-wise regression of (vx,vy)).

- Loads graphs produced by convert_mesh_to_pyg.py
- Simple message passing with MLPs on edge and node updates
- Predicts normalized targets; de-normalizes for reporting RMSE

Requirements:
  pip install torch torch_geometric  # (plus torch-scatter/cluster for your CUDA/CPU as per PyG docs)

Usage:
  python train_mesh_gnn.py --data_dir /path/to/out_from_converter --epochs 50
"""
import os, argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def collate_graphs(batch):
    # Batch a list of dict graphs into a single big graph with batch indexing.
    xs, poss, ys, eis, eas, batch_nodes = [], [], [], [], [], []
    node_offset = 0
    for b, d in enumerate(batch):
        x, pos, y = d['x'], d['pos'], d['y']
        ei, ea = d['edge_index'], d['edge_attr']
        xs.append(x); poss.append(pos); ys.append(y); eas.append(ea)
        ei = ei.clone()
        ei += node_offset
        eis.append(ei)
        batch_nodes.append(torch.full((x.shape[0],), b, dtype=torch.long))
        node_offset += x.shape[0]
    x = torch.cat(xs, dim=0)
    pos = torch.cat(poss, dim=0)
    y = torch.cat(ys, dim=0)
    edge_index = torch.cat(eis, dim=1)
    edge_attr = torch.cat(eas, dim=0)
    batch_vec = torch.cat(batch_nodes, dim=0)
    return {'x': x, 'pos': pos, 'y': y, 'edge_index': edge_index, 'edge_attr': edge_attr, 'batch': batch_vec}

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, num_layers=2):
        super().__init__()
        layers = []
        dims = [in_dim] + [hidden]*(num_layers-1) + [out_dim]
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class MeshGraphNet(nn.Module):
    def __init__(self, node_in=2, edge_in=3, node_hidden=128, edge_hidden=128, msg_passes=5, out_dim=2):
        super().__init__()
        self.node_encoder = MLP(node_in,  node_hidden, node_hidden)
        self.edge_encoder = MLP(edge_in,  edge_hidden, edge_hidden)
        self.msg_passes = msg_passes
        self.edge_mlp = MLP(node_hidden*2 + edge_hidden, edge_hidden, edge_hidden)
        self.node_mlp = MLP(node_hidden + edge_hidden, node_hidden, node_hidden)
        self.node_decoder = MLP(node_hidden, node_hidden, out_dim)

    def forward(self, data):
        x = data['x']
        ei = data['edge_index']
        ea = data['edge_attr']
        h = self.node_encoder(x)
        e = self.edge_encoder(ea)
        src, dst = ei

        for _ in range(self.msg_passes):
            h_src, h_dst = h[src], h[dst]
            m = torch.cat([h_src, h_dst, e], dim=-1)
            m = self.edge_mlp(m)  # (M, edge_hidden)
            # aggregate messages at destination nodes (sum)
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, m)
            h = self.node_mlp(torch.cat([h, agg], dim=-1)) + h  # residual

        y_hat = self.node_decoder(h)  # (N,2) normalized prediction
        return y_hat

def rmse(a, b):
    return torch.sqrt(torch.mean((a-b)**2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str, required=True, help='Folder with train.pt/val.pt/test.pt + norm_stats.pt')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    train_list = torch.load(os.path.join(args.data_dir, 'train.pt'))
    val_list   = torch.load(os.path.join(args.data_dir, 'val.pt'))
    stats      = torch.load(os.path.join(args.data_dir, 'norm_stats.pt'))
    y_mean, y_std = stats['y_mean'].to(args.device), stats['y_std'].to(args.device)

    train_loader = DataLoader(train_list, batch_size=args.batch_size, shuffle=True, collate_fn=collate_graphs)
    val_loader   = DataLoader(val_list,   batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs)

    model = MeshGraphNet(node_in=2, edge_in=3, node_hidden=128, edge_hidden=128, msg_passes=5, out_dim=2).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs+1):
        # ---- train ----
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            for k in batch: batch[k] = batch[k].to(args.device)
            y_pred = model(batch)                     # normalized
            loss = torch.nn.functional.mse_loss(y_pred, batch['y'])
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item()
        tr_loss /= max(1, len(train_loader))

        # ---- val ----
        model.eval()
        with torch.no_grad():
            val_rmse = 0.0
            for batch in val_loader:
                for k in batch: batch[k] = batch[k].to(args.device)
                y_pred = model(batch)                 # normalized
                # de-normalize for RMSE in original units
                y_pred_denorm = y_pred * y_std + y_mean
                y_true_denorm = batch['y'] * y_std + y_mean
                val_rmse += rmse(y_pred_denorm, y_true_denorm).item()
            val_rmse /= max(1, len(val_loader))

        print(f'Epoch {epoch:03d} | train_mse: {tr_loss:.6f} | val_RMSE(orig units): {val_rmse:.6f}')

    torch.save(model.state_dict(), os.path.join(args.data_dir, 'meshgnn_vxy.pt'))
    print('Saved model to', os.path.join(args.data_dir, 'meshgnn_vxy.pt'))

if __name__ == '__main__':
    main()
