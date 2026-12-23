import json
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from features import build_features
from tools import stratified_folds, split, metrics, confusion

SIZES = [1, 2, 4, 8, 16, 32]
torch.set_num_threads(1)   # small network: one thread is fastest

df = pd.read_csv("movies_model.csv")
X = build_features(df)
columns, X = list(X.columns), X.to_numpy(dtype=np.float32)
y = (df.label == "hit").to_numpy(dtype=np.float32)
tr = np.where(df.split == "train")[0]
te = np.where(df.split == "test")[0]
year = pd.to_datetime(df.release_date).dt.year.to_numpy()

def scaler(idx):
    mean, std = X[idx].mean(0), X[idx].std(0)
    std[std == 0] = 1
    return mean, std

def train_mlp(idx, hidden, seed=42):
    """One hidden layer. 15% of the training rows decide when to stop (early stopping)."""
    torch.manual_seed(seed)
    fit, val = split(idx, y, 0.15, seed)
    mean, std = scaler(fit)
    A, B = (torch.from_numpy((X[i] - mean) / std) for i in (fit, val))
    a, b = (torch.from_numpy(y[i]) for i in (fit, val))
    net = (nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1)) if hidden
           else nn.Linear(X.shape[1], 1))   # hidden=0 is logistic regression
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    best, wait, curve = float("inf"), 0, []
    for epoch in range(2000):
        opt.zero_grad()
        loss = loss_fn(net(A).squeeze(1), a)
        loss.backward()
        opt.step()
        with torch.no_grad():
            v = loss_fn(net(B).squeeze(1), b).item()
        curve.append((loss.item(), v))
        if v < best - 1e-4:
            best, wait, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait == 50:
                break
    net.load_state_dict(state)
    return net, mean, std, curve

def prob(model, idx):
    net, mean, std = model[:3]
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy((X[idx] - mean) / std)).squeeze(1)).numpy()

def logistic(train_idx, test_idx):
    return prob(train_mlp(train_idx, 0), test_idx)

def scores(idx, p):
    return metrics(y[idx], (p >= 0.5).astype(int))

# ---- 1. Cross-validation on the training set: 5 folds, 10 repeats ----
folds = [f for r in range(10) for f in stratified_folds(tr, y, 5, 42 + r)]
cv = {}
for name in SIZES + ["logistic"]:
    res = []
    for k, (i, j) in enumerate(folds):
        p = logistic(i, j) if name == "logistic" else prob(train_mlp(i, name, k), j)
        res.append(scores(j, p))
    res = pd.DataFrame(res)
    cv[name] = {m: (res[m].mean(), res[m].std()) for m in res}
    print(f"CV {name!s:>8}: F1={cv[name]['F1'][0]:.3f} ± {cv[name]['F1'][1]:.3f}  MCC={cv[name]['MCC'][0]:.3f}", flush=True)
best = max(SIZES, key=lambda h: cv[h]["F1"][0])
print("best size:", best)

# ---- 2. "Uncertain" limit, chosen from training data only (target: 95% correct when sure) ----
oof = np.zeros(len(df))
for i, j in stratified_folds(tr, y, 5, 1):
    oof[j] = prob(train_mlp(i, best), j)
for limit in np.arange(0.50, 0.91, 0.01):
    sure = tr[np.maximum(oof[tr], 1 - oof[tr]) >= limit]
    if ((oof[sure] >= 0.5) == y[sure]).mean() >= 0.95:
        break
limit = round(float(limit), 2)

# ---- 3. Final test ----
model = train_mlp(tr, best)
p, p_log = prob(model, te), logistic(tr, te)
sure = np.maximum(p, 1 - p) >= limit
test = {"neural_net": scores(te, p), "logistic": scores(te, p_log)}
print("\nTEST (all test hits and flops)")
for n, s in test.items():
    print(f"  {n:>10}: " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))
acc_sure = ((p[sure] >= 0.5) == y[te][sure]).mean()
print(f"uncertain limit={limit}: sure on {sure.mean():.1%} of test films, {acc_sure:.1%} correct among them")

mid = np.where(df.label == "middle")[0]
pm = prob(model, mid)
middle = {"flop": float((pm <= 1 - limit).mean()), "uncertain": float(((pm > 1 - limit) & (pm < limit)).mean()),
          "hit": float((pm >= limit).mean())}
print("middle films are called:", {k: f"{v:.0%}" for k, v in middle.items()})

# Older films -> newer films
used = np.where(df.label != "middle")[0]
old, new = used[year[used] < 2022], used[year[used] >= 2022]
time = scores(new, prob(train_mlp(old, best), new))
print(f"train <2022, test 2022+ ({len(new)} films):", {k: round(float(v), 3) for k, v in time.items()})

# ---- 4. Save model, results and figures ----
net, mean, std, curve = model
torch.save({"state": net.state_dict(), "hidden": best, "columns": columns, "mean": torch.from_numpy(mean),
            "std": torch.from_numpy(std), "limit": limit}, "model.pt")
json.dump({"cv": {str(k): v for k, v in cv.items()}, "best": best, "test": test, "limit": limit,
           "sure_share": float(sure.mean()), "sure_accuracy": float(acc_sure), "middle": middle,
           "newer_films": time, "epochs": len(curve), "features": len(columns), "confusion": confusion(y[te], (p >= 0.5).astype(int)).tolist(),
           "curve": curve, "train_n": len(tr), "test_n": len(te)},
          open("results.json", "w"), indent=2, default=float)

plt.figure(figsize=(5, 3.2))
plt.errorbar(range(len(SIZES)), [100 * cv[h]["F1"][0] for h in SIZES],
             [100 * cv[h]["F1"][1] for h in SIZES], marker="o", capsize=4)
plt.axhline(100 * cv["logistic"]["F1"][0], ls="--", c="green", label="lojistik regresyon")
plt.xticks(range(len(SIZES)), SIZES); plt.xlabel("Gizli katmandaki nöron sayısı"); plt.ylabel("F1 (%)")
plt.legend(); plt.tight_layout(); plt.savefig("fig_neurons.png", dpi=300); plt.close()

cm = confusion(y[te], (p >= 0.5).astype(int))
plt.figure(figsize=(3.2, 3))
plt.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    plt.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
plt.xticks([0, 1], ["flop", "hit"]); plt.yticks([0, 1], ["flop", "hit"])
plt.xlabel("Tahmin"); plt.ylabel("Gerçek"); plt.tight_layout(); plt.savefig("fig_confusion.png", dpi=300); plt.close()

plt.figure(figsize=(4, 3))
plt.plot([c[0] for c in curve], label="eğitim"); plt.plot([c[1] for c in curve], label="doğrulama")
plt.xlabel("Epoch"); plt.ylabel("Kayıp"); plt.legend(); plt.tight_layout(); plt.savefig("fig_loss.png", dpi=300)
print("saved model.pt, results.json and 3 figures")
