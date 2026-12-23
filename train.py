import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path("reproduction")
FEATURES = ["semantic", "environment", "hour", "prev_duration", "prev_feedback"]
VARIANTS = {"full": FEATURES, "no_cql": FEATURES, "no_iot": [FEATURES[i] for i in (0,2,3,4)],
            "no_semantics": FEATURES[1:], "no_history": FEATURES[:3]}
SEEDS = (42, 73, 109, 157, 211, 263, 331)

def tensors(frame, features):
    frame = frame.reset_index(drop=True)
    state = torch.tensor(frame[features].values, dtype=torch.float32)
    successor = frame.next_row.map(dict(zip(frame.row, frame.index)))
    terminal = frame.next_row.eq(-1)
    assert successor.isna().equals(terminal)
    return (state, torch.tensor(frame.action.values, dtype=torch.long), torch.tensor(frame.reward.values, dtype=torch.float32),
            state[successor.fillna(0).astype(int).values], torch.tensor(terminal.values, dtype=torch.bool))

def terms(network, target, batch):
    state, action, reward, successor, terminal = batch
    with torch.no_grad():
        y = reward + .93 * target(successor).amax(1).masked_fill(terminal, 0)
    q = network(state)
    logged = q.gather(1, action[:, None]).flatten()
    huber = F.huber_loss(logged, y, reduction="none", delta=1.)
    return q, logged, y, huber

@torch.no_grad()
def evaluate(network, target, batch):
    q, logged, y, loss = terms(network, target, batch)
    metrics = dict(huber=loss.mean().item(), td_mae=(logged-y).abs().mean().item(),
                   agreement=(q.argmax(1)==batch[1]).double().mean().item())
    return metrics, q, y

def fit(variant, seed, frames):
    features = VARIANTS[variant]
    train, valid, test = [tensors(f, features) for f in frames]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = nn.Sequential(nn.Linear(len(features), 128), nn.ReLU(), nn.Linear(128, 64),
                            nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4))
    target = copy.deepcopy(network).requires_grad_(False)
    optimizer = torch.optim.Adam(network.parameters(), lr=.001, eps=1e-7, weight_decay=.0001)
    root = OUT / variant / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    alpha = 0 if variant == "no_cql" else .17
    history, updates = [], 0
    anchor, minimum = float("inf"), float("inf")
    candidates = []
    for epoch in range(1, 318):
        for _ in range(int(np.ceil(len(train[0])/64))):
            indices = rng.choice(len(train[0]), 64, replace=False)
            q, logged, _, loss = terms(network, target, [x[indices] for x in train])
            objective = loss.mean() + alpha*(q.logsumexp(1)-logged).mean()
            optimizer.zero_grad()
            objective.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.37)
            optimizer.step()
            updates += 1
            if updates % 17 == 0:
                target.load_state_dict(network.state_dict())
        metrics, _, _ = evaluate(network, target, valid)
        h = metrics["huber"]
        train_metrics, _, _ = evaluate(network, target, train)
        history.append(dict(epoch=epoch, train_huber=train_metrics["huber"], **metrics))
        minimum = min(h, minimum)
        candidates = [c for c in candidates if c[0]-minimum < .001]
        if h-minimum < .001:
            candidates.append((h, metrics["td_mae"], epoch, copy.deepcopy(network.state_dict()),
                               copy.deepcopy(target.state_dict())))
        if anchor-h >= .001:
            anchor, improved = h, epoch
        if epoch-improved >= 19:
            break
    _, _, selected, online_weights, target_weights = min(candidates, key=lambda c:(c[1], c[0], c[2]))
    network.load_state_dict(online_weights)
    target.load_state_dict(target_weights)
    torch.save(dict(online=online_weights, target=target_weights, features=features, epoch=selected), root/"checkpoint.pt")
    pd.DataFrame(history).to_csv(root/"history.csv", index=False)
    summary = dict(variant=variant, seed=seed, selected=selected, stopped=epoch)
    for name, frame, batch in zip(("validation","test"), frames[1:], (valid,test)):
        metrics, q, y = evaluate(network, target, batch)
        summary.update({name+"_"+key:value for key,value in metrics.items()})
        rows = frame[["row","User_ID","action","reward","next_row"]].copy()
        rows[[f"q{i}" for i in range(4)]] = q.numpy()
        rows["target"] = y.numpy()
        rows["prediction"] = q.argmax(1).numpy()
        rows.to_csv(root/(name+".csv"), index=False)
    return summary

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = pd.read_csv(OUT/"transitions.csv")
    frames = [data[data.split==group] for group in ("train","validation","test")]
    runs = pd.DataFrame([fit(v,s,frames) for v in VARIANTS for s in SEEDS])
    runs.to_csv(OUT/"runs.csv", index=False)
    indices = np.random.default_rng(42).integers(0,7,(20000,7))
    np.save(OUT/"bootstrap_indices.npy", indices)
    summary = []
    for variant, group in runs.groupby("variant", sort=False):
        for metric in ("test_huber","test_td_mae","test_agreement"):
            values = group[metric].to_numpy()
            lo, hi = np.quantile(values[indices].mean(1), [.025,.975])
            summary.append(dict(variant=variant, metric=metric, mean=values.mean(),
                                sd=values.std(ddof=1), ci_low=lo, ci_high=hi))
    pd.DataFrame(summary).to_csv(OUT/"summary.csv", index=False)
