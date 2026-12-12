import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build

warnings.filterwarnings("ignore")

if len(sys.argv) < 2:
    sys.exit("Usage: python src/dl_forecast.py <dataset_csv> [horizon ...]   e.g. 24 48 72")

horizons = [int(h) for h in sys.argv[2:]] or [24]

WINDOW = 48          # the deep models look at the previous 48 hours
PATCH = 6            # the transformer cuts those 48 hours into 8 patches of 6 hours
EPOCHS = 15
BATCH = 256
SEEDS = [0, 1, 2]    # deep models vary from run to run, so we average 3 runs

FOLDS = [
    ("winter 2024-25", "2024-09-30", "2024-10-01", "2025-04-30"),
    ("winter 2025-26", "2025-09-30", "2025-10-01", "2026-04-30"),
]

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
om_cols = [c for c in df.columns if c.startswith("om_")]

# Hourly inputs for the sequence models. Only past data goes in.
inp = pd.DataFrame(index=df.index)
inp["pm25"] = df["pm25"].interpolate(limit=3, limit_area="inside")
inp["pm25_was_missing"] = df["pm25"].isna().astype(float)
for c in ["pm10", "no2", "co", "o3"]:
    if c in df:
        inp[c] = df[c].interpolate(limit=3, limit_area="inside")
for c in om_cols:
    inp[c] = df[c]
inp["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
inp["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
inp["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
inp["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)


class GRUNet(nn.Module):
    def __init__(self, n_in, n_extra):
        super().__init__()
        self.gru = nn.GRU(n_in, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(64 + n_extra, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, extra):
        out, _ = self.gru(x)
        h = out[:, -1]
        if extra is not None:
            h = torch.cat([h, extra], dim=1)
        return self.head(h).squeeze(1)


class PatchTransformer(nn.Module):
    def __init__(self, n_in, n_extra, d=64):
        super().__init__()
        self.n_patches = WINDOW // PATCH
        self.embed = nn.Linear(PATCH * n_in, d)
        self.pos = nn.Parameter(torch.zeros(self.n_patches, d))
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(d + n_extra, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, extra):
        b = x.shape[0]
        patches = x.reshape(b, self.n_patches, -1)
        z = self.encoder(self.embed(patches) + self.pos).mean(dim=1)
        if extra is not None:
            z = torch.cat([z, extra], dim=1)
        return self.head(z).squeeze(1)


def train_and_predict(kind, windows, extra, y_scaled, tr_idx, te_idx, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_in = windows.shape[2]
    n_extra = 0 if extra is None else extra.shape[1]
    model = (GRUNet if kind == "gru" else PatchTransformer)(n_in, n_extra)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(tr_idx) / BATCH))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    loss_fn = nn.L1Loss()                 # same thing the MAE score measures
    for _ in range(EPOCHS):
        model.train()
        order = np.random.permutation(tr_idx)
        for i in range(0, len(order), BATCH):
            b = order[i : i + BATCH]
            pred = model(windows[b], None if extra is None else extra[b])
            loss = loss_fn(pred, y_scaled[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(te_idx), 1024):
            b = te_idx[i : i + 1024]
            outs.append(model(windows[b], None if extra is None else extra[b]).numpy())
    return np.concatenate(outs)


rows = []
for h in horizons:
    core = build(df, h).dropna()
    pos_all = df.index.get_indexer(core.index)
    keep = pos_all >= WINDOW - 1
    core, pos = core[keep], pos_all[keep]
    feats = [c for c in core.columns if c != "target"]
    y = core["target"].to_numpy(dtype=float)
    fw_df = df[om_cols].shift(-h).add_prefix("fw_").reindex(core.index)

    for fold, train_end, test_start, test_end in FOLDS:
        tr = np.where(core.index <= pd.Timestamp(train_end))[0]
        te = np.where((core.index >= test_start) & (core.index <= pd.Timestamp(test_end + " 23:59")))[0]
        preds, times = {}, {}

        preds["persistence"] = core["pm25_now"].to_numpy()[te]

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(core[feats].iloc[tr], y[tr])
        preds["Ridge"] = ridge.predict(core[feats].iloc[te])
        Xfw = core[feats].join(fw_df)
        ridge_fw = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xfw.iloc[tr], y[tr])
        preds["Ridge + forecast weather*"] = ridge_fw.predict(Xfw.iloc[te])
        gbm = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
        gbm.fit(core[feats].iloc[tr], y[tr])
        preds["LightGBM"] = gbm.predict(core[feats].iloc[te])

        # Scale everything with statistics from the training period only
        hist = inp.loc[:train_end]
        mu, sd = hist.mean(), hist.std().replace(0, 1.0)
        Z = ((inp - mu) / sd).fillna(0.0).to_numpy(dtype=np.float32)
        Zt = torch.from_numpy(Z)
        all_windows = Zt.unfold(0, WINDOW, 1).permute(0, 2, 1)          # (hours, WINDOW, features)
        windows = all_windows[torch.from_numpy(pos - WINDOW + 1)]
        om_mu, om_sd = df[om_cols].loc[:train_end].mean(), df[om_cols].loc[:train_end].std().replace(0, 1.0)
        fw_scaled = ((df[om_cols].shift(-h) - om_mu) / om_sd).fillna(0.0).reindex(core.index)
        fw_t = torch.from_numpy(fw_scaled.to_numpy(dtype=np.float32))
        ym, ys = y[tr].mean(), y[tr].std()
        y_t = torch.from_numpy(((y - ym) / ys).astype(np.float32))

        for kind, label in [("gru", "GRU"), ("transformer", "Patch transformer")]:
            for use_fw in [False, True]:
                name = label + (" + forecast weather*" if use_fw else "")
                t0 = time.time()
                runs = [train_and_predict(kind, windows, fw_t if use_fw else None, y_t, tr, te, s) for s in SEEDS]
                preds[name] = np.mean(runs, axis=0) * ys + ym
                times[name] = time.time() - t0
                print(f"  h={h} {fold}: {name} trained ({times[name]:.0f}s for {len(SEEDS)} runs)", flush=True)

        for name, p in preds.items():
            err = y[te] - p
            rows.append({"horizon": h, "fold": fold, "model": name, "MAE": np.abs(err).mean()})

res = pd.DataFrame(rows)
order = ["persistence", "Ridge", "Ridge + forecast weather*", "LightGBM", "GRU", "Patch transformer",
         "GRU + forecast weather*", "Patch transformer + forecast weather*"]
for h in horizons:
    table = res[res["horizon"] == h].pivot(index="model", columns="fold", values="MAE").reindex(order)
    table["average of folds"] = table.mean(axis=1)
    print(f"\n=== Horizon {h} h: MAE (ug/m3), lower is better")
    print(table.round(1).to_string())
print("\n* uses real weather at the forecast time (a perfect forecast), so it is an upper bound.")
print(f"Deep models: average of {len(SEEDS)} runs, {EPOCHS} epochs, fixed settings, nothing tuned on the test winter.")
