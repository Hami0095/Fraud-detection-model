#!/usr/bin/env python3
"""
train_gru.py

End-to-end training script for a GConvGRU-only Temporal GNN
on the HI-Small dataset, incorporating static account features for KYC compliance.
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric_temporal.nn.recurrent.gconv_gru import GConvGRU
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score

# ----- Dataset Definition -----


class TransactionDataset(Dataset):
    """
    Temporal transaction dataset with static account features.
    Returns: (u, v, t, edge_attr, static_u, static_v, y)
    """

    def __init__(self, trans_csv, patterns_txt, accounts_csv):
        # Load transactions
        df = pd.read_csv(trans_csv)
        # Normalize header names
        cols = [c.strip() for c in df.columns]
        new_cols = []
        acc_count = 0
        for c in cols:
            lc = c.lower()
            if 'timestamp' in lc:
                new_cols.append('Timestamp')
            elif 'from bank' in lc or 'frombank' in lc:
                new_cols.append('FromBank')
            elif 'to bank' in lc or 'tobank' in lc:
                new_cols.append('ToBank')
            elif 'account' in lc and acc_count == 0:
                new_cols.append('FromAccount')
                acc_count += 1
            elif 'account' in lc and acc_count == 1:
                new_cols.append('ToAccount')
                acc_count += 1
            elif 'amount paid' in lc:
                new_cols.append('AmountPaid')
            elif 'payment currency' in lc:
                new_cols.append('PaymentCurrency')
            elif 'payment format' in lc:
                new_cols.append('PaymentFormat')
            else:
                new_cols.append(c.replace(' ', ''))
        df.columns = new_cols

        # Parse timestamp
        df['ts'] = pd.to_datetime(df['Timestamp']).astype(np.int64) / 1e9

        # Node encoding
        acc_ids = np.concatenate([df['FromAccount'], df['ToAccount']])
        self.node_encoder = LabelEncoder().fit(acc_ids)
        df['u'] = self.node_encoder.transform(df['FromAccount'])
        df['v'] = self.node_encoder.transform(df['ToAccount'])
        num_nodes = len(self.node_encoder.classes_)

        # Edge feature: normalized amount
        df['amount'] = df['AmountPaid']
        self.amount_scaler = StandardScaler().fit(df[['amount']])
        df['amount_norm'] = self.amount_scaler.transform(df[['amount']])

        # Edge feature: categorical encodings
        fmt_ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        fmt = fmt_ohe.fit_transform(df[['PaymentFormat']])
        curr_ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        curr = curr_ohe.fit_transform(df[['PaymentCurrency']])

        # Combine edge attributes
        self.edge_feats = np.hstack(
            [df[['amount_norm']].values, fmt, curr]).astype(np.float32)

        # Static account features
        acct_df = pd.read_csv(accounts_csv)
        # Ensure bank_vals is always a Series
        if 'Bank' in acct_df.columns:
            bank_vals = acct_df['Bank']
        else:
            bank_vals = pd.Series(0, index=acct_df.index)
        acct_df['bank_norm'] = (
            bank_vals - bank_vals.mean()) / (bank_vals.std() or 1)
        # One-hot encode any categorical static fields
        cat_cols = [c for c in acct_df.columns if acct_df[c].dtype == object]
        static_ohe = OneHotEncoder(
            sparse_output=False, handle_unknown='ignore')
        cat_feats = static_ohe.fit_transform(
            acct_df[cat_cols]) if cat_cols else np.zeros((len(acct_df), 0))
        static_numeric = acct_df[['bank_norm']].values.reshape(-1, 1)
        static_feats = np.hstack(
            [static_numeric, cat_feats]).astype(np.float32)
        self.static_dim = static_feats.shape[1]
        self.node_static = np.zeros(
            (num_nodes, self.static_dim), dtype=np.float32)
        id_col = acct_df.columns[0]
        for idx, row in acct_df.iterrows():
            acct = row[id_col]
            if acct in self.node_encoder.classes_:
                node_idx = self.node_encoder.transform([acct])[0]
                self.node_static[node_idx] = static_feats[idx]

        # Labels from patterns
        df['y'] = 0
        suspicious = set()
        with open(patterns_txt) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 5:
                    try:
                        ts_p = pd.to_datetime(parts[0]).timestamp()
                        u_p = self.node_encoder.transform([parts[2]])[0]
                        v_p = self.node_encoder.transform([parts[4]])[0]
                        suspicious.add((ts_p, u_p, v_p))
                    except:
                        continue
        for i, row in df.iterrows():
            if (row['ts'], row['u'], row['v']) in suspicious:
                df.at[i, 'y'] = 1

        # Store arrays
        self.u = df['u'].values
        self.v = df['v'].values
        self.t = df['ts'].values.astype(np.float32)
        self.y = df['y'].values.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        u, v = self.u[idx], self.v[idx]
        return (
            u,
            v,
            self.t[idx],
            self.edge_feats[idx],
            self.node_static[u],
            self.node_static[v],
            self.y[idx]
        )


def collate_fn(batch):
    u, v, t, x, su, sv, y = zip(*batch)
    return (
        torch.tensor(u, dtype=torch.long),
        torch.tensor(v, dtype=torch.long),
        torch.tensor(t, dtype=torch.float32),
        torch.stack([torch.tensor(e) for e in x]),
        torch.stack([torch.tensor(e) for e in su]),
        torch.stack([torch.tensor(e) for e in sv]),
        torch.tensor(y, dtype=torch.float32)
    )

# ----- Model Definition -----


class GRUTemporalGNN(nn.Module):
    """Temporal GNN using GConvGRU for link classification"""

    def __init__(self, edge_in, static_dim, hidden, K=2):
        super().__init__()
        in_feat = edge_in + 2 * static_dim
        self.gru = GConvGRU(in_channels=in_feat, out_channels=hidden, K=K)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1)
        )

    def forward(self, u, v, t, edge_attr, su, sv):
        ea = torch.cat([edge_attr, su, sv], dim=-1)
        h_gru = self.gru(u, v, t, ea)
        h_edge = torch.cat([h_gru[u], h_gru[v]], dim=-1)
        return self.classifier(h_edge).squeeze()

# ----- Training Loop -----


def train():
    HERE = Path(__file__).resolve()
    ROOT = HERE.parents[1]
    data_dir = ROOT / 'data'
    trans_csv = data_dir / 'HI-Small_Trans.csv'
    patterns_txt = data_dir / 'HI-Small_Patterns.txt'
    accounts_csv = data_dir / 'HI-Small_accounts.csv'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = TransactionDataset(trans_csv, patterns_txt, accounts_csv)
    times = np.sort(ds.t)
    t0 = times[int(0.7 * len(times))]
    t1 = times[int(0.85 * len(times))]
    idx_train = ds.t <= t0
    idx_val = (ds.t > t0) & (ds.t <= t1)
    idx_test = ds.t > t1

    train_loader = DataLoader(
        torch.utils.data.Subset(ds, np.where(idx_train)[0]), batch_size=512,
        shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(ds, np.where(idx_val)[0]), batch_size=512,
        shuffle=False, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        torch.utils.data.Subset(ds, np.where(idx_test)[0]), batch_size=512,
        shuffle=False, collate_fn=collate_fn
    )

    edge_in = ds.edge_feats.shape[1]
    static_dim = ds.static_dim
    model = GRUTemporalGNN(edge_in, static_dim, hidden=64).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=1e-5)

    best_auc = 0.0
    for epoch in range(1, 61):
        model.train()
        total_loss = 0.0
        for u, v, t, x, su, sv, y in train_loader:
            u, v, t = u.to(device), v.to(device), t.to(device)
            x, su, sv, y = x.to(device), su.to(
                device), sv.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(u, v, t, x, su, sv)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * u.size(0)
        train_loss = total_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for u, v, t, x, su, sv, y in val_loader:
                u, v, t = u.to(device), v.to(device), t.to(device)
                x, su, sv = x.to(device), su.to(device), sv.to(device)
                p = torch.sigmoid(model(u, v, t, x, su, sv)).cpu().numpy()
                ps.append(p)
                ys.append(y.cpu().numpy())
        ys = np.concatenate(ys)
        ps = np.concatenate(ps)
        val_auc = roc_auc_score(ys, ps)
        print(
            f"Epoch {epoch:02d} | Train Loss {train_loss:.4f} | Val AUC {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), ROOT / 'best_gru.pth')

    # Final Test
    model.load_state_dict(torch.load(ROOT / 'best_gru.pth'))
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for u, v, t, x, su, sv, y in test_loader:
            u, v, t = u.to(device), v.to(device), t.to(device)
            x, su, sv = x.to(device), su.to(device), sv.to(device)
            p = torch.sigmoid(model(u, v, t, x, su, sv)).cpu().numpy()
            ps.append(p)
            ys.append(y.cpu().numpy())
    ys = np.concatenate(ys)
    ps = np.concatenate(ps)
    print(f"Test AUC: {roc_auc_score(ys, ps):.4f}")


if __name__ == '__main__':
    train()
