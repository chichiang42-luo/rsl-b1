"""B1.9b Direction C. One train call per seed. Rescoring never updates E or F.

Only the train loop can access the two observed rays. Metadata, held-out rays
and the evaluation images are opened after the checkpoint has been committed.
See feedback_protocol.md for budgets and primary endpoints.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from models.rsl_encoder import RSLEncoder

DATA = Path(__file__).resolve().parents[1] / "B19" / "data"
PILOT = 31900
SEEDS = (31901, 31902, 31903, 31904, 31905)
OBS = [0, 8]
HELD = [i for i in range(16) if i not in OBS]
EVEN = list(range(0, 16, 2))
ODD = list(range(1, 16, 2))
BASE = torch.tensor([0., 0., 1., 0., 0.])
ANGLE = torch.arange(16) * (math.pi / 16)
UV = torch.stack([ANGLE.cos(), ANGLE.sin()], dim=1)
BATCH = 32


def array(split, suffix=""):
    return np.load(DATA / f"b19_shape_mix_{split}{suffix}.npy", mmap_mode="r")


def image_tensor(split):
    return torch.from_numpy(array(split).copy()).unsqueeze(1).float().div_(255.)


def batches(seed, count, n):
    return torch.randint(n, (count, BATCH), generator=torch.Generator().manual_seed(seed))


def scales(c):
    return (math.log(12.) + 0.5 * c[:, :2]).clamp(0.5, 3.8).exp()


class Law(nn.Module):
    """Same two 49-parameter curves and 5 coordinates as B19/exp_coevolution.py.

    Kept local to avoid import-time mkdir in the old packages.
    """
    def __init__(self):
        super().__init__()
        self.F_ell = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        self.F_rect = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        self.register_buffer("lags", torch.from_numpy(np.load(DATA / "sixteen_ray_lags.npy")).float())

    def forward(self, c, rays, parity=None):
        hx, hy = scales(c).split(1, dim=1)
        uc, us = c[:, 2], c[:, 3]
        n = (uc.square() + us.square() + 1.e-2).sqrt()
        angle = 0.5 * torch.atan2(us / n, (uc / n).clamp(-1 + 1.e-5, 1 - 1.e-5))
        co, si = angle.cos()[:, None], angle.sin()[:, None]
        u = UV[rays]
        p = (co * u[:, 0] + si * u[:, 1]).abs() / hx
        q = (-si * u[:, 0] + co * u[:, 1]).abs() / hy
        lag = self.lags[rays]
        if parity is not None:
            lag = lag[:, parity::2]
        def curve(f, r):
            return (3 * f((r[:, :, None] * lag).unsqueeze(-1)).squeeze(-1)).sigmoid()
        ell = curve(self.F_ell, (p.square() + q.square() + 1.e-10).sqrt())
        rect = curve(self.F_rect, p) * curve(self.F_rect, q)
        w = c[:, 4, None, None].sigmoid()
        return (1 - w) * ell + w * rect


class Proposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = RSLEncoder(dim=128, channels=(16, 32, 64), hidden=256)
        self.bn = nn.BatchNorm1d(128, affine=False, momentum=0.01)
        self.head = nn.Linear(128, 5)
        # Preserve nonzero random weights for the random-encoder intervention.
        with torch.no_grad():
            self.head.bias.copy_(BASE)

    def forward(self, x):
        return self.head(self.bn(self.body(x)))

    @torch.no_grad()
    def encode(self, x):
        self.eval()
        z = torch.cat([self.body(b) for b in x.split(64)])
        return z, self.head(self.bn(z))


def residual(pred, target):
    return (pred - target).square().mean(dim=(1, 2))


def invert(law, c0, rays, y, steps, lr, parity=None):
    """Independent Adam iterates per image, gradients only into local coordinates."""
    c = c0.detach().clone().requires_grad_(True)
    optim = torch.optim.Adam([c], lr=lr)
    first = torch.full((len(c),), steps + 1)
    for st in range(steps):
        err = residual(law(c, rays, parity), y)
        first[(first > st) & (err.detach() <= 0.0025)] = st
        c.grad, = torch.autograd.grad(err.mean(), c)
        optim.step()
    if parity is None:
        with torch.no_grad():
            criterion = residual(law(c, rays), y) <= 0.0025
            first[(first > steps) & criterion] = steps
    return c.detach(), first


def validate(law, c0, y, parity):
    """The verification half never contributes to the two local Adam steps."""
    star, _ = invert(law, c0, OBS, y[:, :, parity::2], 2, 0.08, parity)
    with torch.no_grad():
        cand = torch.cat([c0.detach(), star])
        chk = law(cand, OBS, 1 - parity)
        before, after = residual(chk, y[:, :, 1 - parity::2].repeat(2, 1, 1)).chunk(2)
        accept = after < before
    return star, accept, before, after


def independent(law, latent, y, schedule):
    """Free per-image mathematical coordinates. No visual network in this path."""
    theta = nn.Parameter(latent.clone())
    opt = torch.optim.AdamW([{"params": law.parameters(), "lr": .003},
                             {"params": [theta], "lr": .03}], weight_decay=.0001)
    for ix in schedule:
        loss = residual(law(theta[ix], OBS), y[ix]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return theta.detach()


def vision_opt(net, law=None):
    groups = [{"params": net.body.parameters(), "lr": .0004},
              {"params": net.head.parameters(), "lr": .003}]
    if law is not None:
        groups.append({"params": law.parameters(), "lr": .003})
    return torch.optim.AdamW(groups, weight_decay=.0001)


def direct(net, law, x, y, schedule, fixed=False):
    net.train()
    law.requires_grad_(not fixed)
    opt = vision_opt(net, None if fixed else law)
    for ix in schedule:
        loss = residual(law(net(x[ix]), OBS), y[ix]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    law.requires_grad_(True)


def feedback_stepper(net, law, x, y, schedule, *, gate, distill, update_law, cached=None):
    """Coordinates are detached before fitting the law. No unrolled gradients."""
    eopt = vision_opt(net.train()) if distill else None
    fopt = torch.optim.AdamW(law.parameters(), lr=.003, weight_decay=.0001) if update_law else None
    accepted, active = 0, 0
    for step, ix in enumerate(schedule):
        c0 = net(x[ix]) if distill else cached[ix]
        star, ok, _, _ = validate(law, c0, y[ix], step % 2)
        accepted += int(ok.sum())
        weights = ok.float() if gate else torch.ones_like(ok, dtype=torch.float32)
        if not weights.any():
            continue
        active += 1
        weights = weights / weights.sum()
        if fopt is not None:
            loss = (residual(law(star, OBS), y[ix]) * weights).sum()
            fopt.zero_grad(set_to_none=True)
            loss.backward()
            fopt.step()
        if eopt is not None:
            loss = ((c0 - star).square().mean(1) * weights).sum()
            eopt.zero_grad(set_to_none=True)
            loss.backward()
            eopt.step()
    return accepted / schedule.numel(), active


def train(seed):
    pilot = seed == PILOT
    # No opening of train metadata, dev/test images or their rays here.
    x = image_tensor("train")
    y = torch.from_numpy(array("train", "_16ray")[:, OBS, :].copy()).float()
    n = len(y)
    assert y.shape == (1536, 2, 32)
    n0, nw, steps = (32, 12, 24) if pilot else (80, 40, 180)
    schedule = batches(seed + 19875, steps, n)
    t0 = perf_counter()
    torch.manual_seed(seed + 19850)
    f0 = Law()
    lat = independent(f0, BASE.repeat(n, 1), y, batches(seed + 19870, n0, n))
    pre_f = perf_counter() - t0
    t0 = perf_counter()
    torch.manual_seed(seed + 19860)
    rnd = Proposer()
    weak = copy.deepcopy(rnd)
    direct(weak, f0, x, y, batches(seed + 19871, nw, n), fixed=True)
    pre_e = perf_counter() - t0
    bundle = dict(seed=seed, split="val" if pilot else "test", laws={}, encoders={}, arms={},
                  n0=n0, nw=nw, steps=steps, pre_f=pre_f, pre_e=pre_e,
                  ids_sha256=hashlib.sha256(schedule.numpy().tobytes()).hexdigest(),
                  n_unique=int(schedule.unique().numel()))

    def add(group, law, source, net, seconds, nlaw, nenc, local=0, accept=None, cache_s=0.):
        bundle["laws"][group] = law.state_dict()
        if net is not None:
            bundle["encoders"][source] = net.state_dict()
        bundle["arms"][group] = dict(source=source, seconds=seconds, law_steps=nlaw,
                                     enc_steps=nenc, inner_steps=local,
                                     accept=accept, cache_seconds=cache_s)

    add("Init", f0, "Weak", weak, pre_f + pre_e, n0, nw)
    t0 = perf_counter()
    f = copy.deepcopy(f0)
    reps = 3 if pilot else 7
    independent(f, lat, y, schedule.repeat(reps, 1))
    add("C0", f, None, None, perf_counter() - t0, reps * steps, 0)
    t0 = perf_counter()
    f, net = copy.deepcopy(f0), copy.deepcopy(weak)
    direct(net, f, x, y, schedule)
    add("C1", f, "C1", net, perf_counter() - t0, steps, steps)
    for group in ("C3", "C4"):
        t0 = perf_counter()
        f, net = copy.deepcopy(f0), copy.deepcopy(weak)
        accepted, active = feedback_stepper(net, f, x, y, schedule, gate=True,
                                           distill=True, update_law=group == "C3")
        add(group, f, group, net, perf_counter() - t0, active if group == "C3" else 0,
            active, local=steps * 2, accept=accepted)
    # The C4 encoder is independent of C3. Cache the full training coordinates
    # of each frozen proposal once. C2 and Weak share the same proposals.
    later = net
    for source, frozen, groups in (("Rand", rnd, ("Rand",)), ("Weak", weak, ("C2", "Weak")),
                                   ("C4", later, ("Later",))):
        t0 = perf_counter()
        _, cached = frozen.encode(x)
        cache_s = perf_counter() - t0
        for group in groups:
            t0 = perf_counter()
            f = copy.deepcopy(f0)
            accepted, active = feedback_stepper(None, f, x, y, schedule, gate=group != "C2",
                                               distill=False, update_law=True, cached=cached)
            add(group, f, source, frozen if group == "Rand" else None, perf_counter() - t0,
                active, 0, local=steps * 2, accept=accepted, cache_s=cache_s)
    for state in [*bundle["laws"].values(), *bundle["encoders"].values()]:
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise FloatingPointError(f"non-finite state at seed {seed}")
    return bundle


def probe(z, test, target, truth):
    """Head removed. Train-only standardization, independent ridge with intercept."""
    x, w = z.double(), test.double()
    mu, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1.e-8)
    x, w = (x - mu) / scale, (w - mu) / scale
    b = target.mean(0)
    beta = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1], dtype=torch.double), x.T @ (target - b))
    return float((w @ beta + b - truth).square().mean())


@torch.no_grad()
def physical(c, truth):
    """Uncalibrated physical-axis diagnostic. Sensitive to template scale gauge."""
    return float((scales(c).sort(dim=1, descending=True).values - truth).square().mean())


def quality(law, c0, y, truth):
    """Fixed initial-law diagnostic across three encoder interventions."""
    star, ok, pre, post = validate(law, c0, y[:, OBS], 0)
    z = torch.where(ok[:, None], star, c0)
    # Diagnostic shrinkage only. No additional training or test-time selection.
    w = ((pre - post) / pre.clamp_min(1.e-10)).clamp(0, 1)
    soft = c0 + w[:, None] * (star - c0)
    _, first = invert(law, c0, OBS, y[:, OBS], 35, .15)
    with torch.no_grad():
        def hold(c):
            return float(residual(law(c, HELD), y[:, HELD]).mean())
        return dict(common_first_step=float(first.float().mean()),
                    common_hit_rate=float((first <= 35).float().mean()),
                    common_pre_mse=hold(c0), common_post_mse=hold(z), common_soft_mse=hold(soft),
                    common_pre_axis_mse=physical(c0, truth), common_post_axis_mse=physical(z, truth),
                    common_accept=float(ok.float().mean()))


def score(bundle):
    split = bundle["split"]
    support = torch.arange(0, 1536, 3)
    tx = image_tensor("train")[support]
    tm = torch.from_numpy(array("train", "_meta")[::3, 1:3].copy()).double()
    x = image_tensor(split)
    truth = torch.from_numpy(array(split, "_meta")[:, 1:3].copy()).double()
    y = torch.from_numpy(array(split, "_16ray").copy()).float()
    assert x.shape == (384, 1, 64, 64) and len(tx) == len(tm) == 512
    default_c = BASE.repeat(len(x), 1)
    coords, metrics = {}, {}
    init = Law().requires_grad_(False)
    init.load_state_dict(bundle["laws"]["Init"])
    assert all(torch.equal(t, bundle["laws"]["C4"][k]) for k, t in init.state_dict().items())
    for name, state in bundle["encoders"].items():
        net = Proposer().eval()
        net.load_state_dict(state)
        with torch.no_grad():
            # Probe consumes only E, without accessing the old batch norm or head.
            z_train = torch.cat([net.body(b) for b in tx.split(64)])
            z_test, c = net.encode(x)
            coords[name] = c
            metrics[name] = dict(encoder_mse=probe(z_train, z_test, tm, truth),
                                 axis_mse=physical(c, truth))
        if name in ("Rand", "Weak", "C4"):
            metrics[name].update(quality(init, c, y, truth))
    rows, law_cache = [], {}
    keys = list(metrics["Weak"])
    for group in ("Init", "C0", "C1", "C2", "C3", "C4", "Rand", "Weak", "Later"):
        arm = bundle["arms"][group]
        source = arm["source"]
        f = Law().requires_grad_(False)
        f.load_state_dict(bundle["laws"][group])
        c0 = default_c if source is None else coords[source]
        # Even-to-odd and partial-to-held are separate, independent inversions.
        ref = "Init" if group == "C4" else group
        if ref not in law_cache:
            c8, _ = invert(f, default_c, EVEN, y[:, EVEN], 35, .15)
            law_cache[ref] = float(residual(f(c8, ODD), y[:, ODD]).mean())
        c2, first = invert(f, c0, OBS, y[:, OBS], 35, .15)
        sys_mse = float(residual(f(c2, HELD), y[:, HELD]).mean())
        forward = float(residual(f(c0, HELD), y[:, HELD]).mean()) if source is not None else None
        n = bundle["steps"]
        if group == "Init":
            cumulative = arm["seconds"]
        else:
            cumulative = arm["seconds"] + arm["cache_seconds"] + bundle["pre_f"]
            if source not in (None, "Rand"):
                cumulative += bundle["pre_e"]
            if group == "Later":
                cumulative += bundle["arms"]["C4"]["seconds"]
        rows.append(dict(seed=bundle["seed"], group=group, split=split, **arm,
                         cumulative_seconds=cumulative, pre_law_seconds=bundle["pre_f"],
                         pre_encoder_seconds=bundle["pre_e"], law_mse=law_cache[ref],
                         system_mse=sys_mse, forward_mse=forward,
                         first_step=float(first.float().mean()), hit_rate=float((first <= 35).float().mean()),
                         **{key: metrics.get(source, {}).get(key) for key in keys},
                         n_probe=len(tx) if source else 0, n_eval=len(truth) if source else 0,
                         n_supervised=0, n_select=0, n_calibration=0, n_eval_structures=len(y),
                         n_train_images=len(array("train")), n_rays=2,
                         n_post_batches=n if group != "Init" else 0, batch_size=BATCH,
                         n_post_unique=bundle["n_unique"] if group != "Init" else 0,
                         batch_sha256=bundle["ids_sha256"] if group != "Init" else None))
    return rows


def run(seed, out, mode="train"):
    """Train and score once, or load the original checkpoint for a read-only rescore."""
    if seed not in (PILOT, *SEEDS) or mode not in ("train", "rescore"):
        raise ValueError((seed, mode))
    out = Path(out)
    file = out / f"feedback_{seed}.pt"
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        if mode == "train":
            out.mkdir(parents=True, exist_ok=True)
            if file.exists():
                raise FileExistsError(f"{file} exists. Use rescore or an isolated reproduction directory.")
            bundle = train(seed)
            tmp = file.with_suffix(".partial")
            torch.save(bundle, tmp)
            tmp.rename(file)
        else:
            bundle = torch.load(file, map_location="cpu", weights_only=True)
        assert bundle["seed"] == seed and bundle["split"] == ("val" if seed == PILOT else "test")
        return score(bundle)

