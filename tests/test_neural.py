import numpy as np
import polars as pl
import torch

from recsys.ltr.neural_rerank import (
    DCNv2ListNet,
    SetRankTransformer,
    fit_scaler,
    listnet_bce_loss,
    transform_features,
)
from recsys.ltr.seq_hstu import HSTUBSTModel
from recsys.ltr.stacking import MetaListNetLinear, Top40ResidualSetRank, _make_user_folds


def test_neural_rerankers_and_seq_hstu_step():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 15, 24)).astype(np.float32)
    mean, std = fit_scaler(X.reshape(-1, 24))
    Xs = transform_features(X.reshape(-1, 24), mean, std).reshape(4, 15, 24)
    assert np.isfinite(Xs).all() and np.max(np.abs(Xs)) <= 8.0

    mask = torch.ones((4, 15), dtype=torch.bool)
    mask[:, 12:] = False
    y = torch.zeros((4, 15), dtype=torch.float32)
    y[:, 0] = 1.0

    for model in [SetRankTransformer(24, d_model=32, nhead=4), DCNv2ListNet(24, d_model=32, rank=8)]:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(3):
            opt.zero_grad()
            logits = model(torch.from_numpy(Xs), mask)
            assert torch.isfinite(logits).all()
            loss = listnet_bce_loss(logits, y, mask)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        assert losses[-1] < losses[0]

    seq_m = HSTUBSTModel(emb_dim=48, seq_stat_dim=8, cand_extra_dim=6, d_model=32)
    sc = torch.randn(3, 10, 56)
    sk = torch.zeros((3, 10, 6), dtype=torch.long)
    sm = torch.ones((3, 10), dtype=torch.bool)
    sm[:, 7:] = False
    cf = torch.randn(3, 12, 62)
    cm = torch.ones((3, 12), dtype=torch.bool)
    cm[:, 9:] = False
    yc = torch.zeros((3, 12))
    yc[:, 1] = 1.0
    out = seq_m(sc, sk, sm, cf, cm)
    assert out.shape == (3, 12) and torch.isfinite(out).all()
    loss = listnet_bce_loss(out, yc, cm)
    loss.backward()


def test_stacking_modules():
    torch.manual_seed(0)
    # 1. MetaListNetLinear forward & backward
    meta = MetaListNetLinear(in_dim=45)
    xm = torch.randn(3, 10, 45)
    mask_m = torch.ones((3, 10), dtype=torch.bool)
    mask_m[:, 8:] = False
    ym = torch.zeros((3, 10), dtype=torch.float32)
    ym[:, 0] = 1.0
    logits_m = meta(xm)
    assert logits_m.shape == (3, 10) and torch.isfinite(logits_m).all()
    loss_m = listnet_bce_loss(logits_m, ym, mask_m, bce_weight=0.1)
    loss_m.backward()
    assert meta.linear.weight.grad is not None

    # 2. Top40ResidualSetRank forward & backward with padding mask
    top40 = Top40ResidualSetRank(in_dim=38, d_model=32, nhead=4, dropout=0.1)
    xt = torch.randn(4, 15, 38)
    base_z = torch.randn(4, 15)
    mask_t = torch.ones((4, 15), dtype=torch.bool)
    mask_t[:, 11:] = False
    yt = torch.zeros((4, 15), dtype=torch.float32)
    yt[:, 2] = 1.0
    logits_t = top40(xt, base_z, mask_t)
    assert logits_t.shape == (4, 15) and torch.isfinite(logits_t).all()
    loss_t = listnet_bce_loss(logits_t, yt, mask_t, bce_weight=0.2)
    loss_t.backward()
    assert top40.alpha.grad is not None

    # 3. _make_user_folds: zero user overlap across folds
    users = np.repeat(np.arange(100, 150, dtype=np.int64), 3)
    keys = pl.DataFrame({"request_id": np.arange(len(users)), "user_id": users})
    starts = np.arange(0, len(users), 2, dtype=np.int64)
    lens = np.full(len(starts), 2, dtype=np.int64)
    folds = _make_user_folds(keys, starts, lens, n_folds=5)
    assert folds.shape == (len(starts),)
    fold_users: dict[int, set[int]] = {}
    for q_idx, f in enumerate(folds):
        u = int(users[starts[q_idx]])
        fold_users.setdefault(int(f), set()).add(u)
    assert len(fold_users) == 5
    seen_u: set[int] = set()
    for s in fold_users.values():
        assert seen_u.isdisjoint(s)
        seen_u |= s
