"""Seal B19/registered.json BEFORE any formal training weights B19/weights/*.pt exist!"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

from B16.common import save_json, sha
from B19.common import B19_DIR, B19_W


def seal_preregistration() -> dict:
    existing_w = list(B19_W.glob("*.pt"))
    assert len(existing_w) == 0, f"Pre-registration violation: {len(existing_w)} formal weights already exist in {B19_W}!"

    files_to_seal = [
        "B19/protocol.md",
        "B19/math.md",
        "B19/common.py",
        "B19/data_b19.py",
        "B19/pilot_b19.py",
        "B19/exp_op_compat.py",
        "B19/exp_adaptive_readout.py",
        "B19/exp_native_stability.py",
        "B19/exp_structure_competition.py",
        "B19/exp_multidim.py",
        "B19/exp_coevolution.py",
        "B19/exp_recursive.py",
        "B19/results/pilot_collapse_trace.csv",
        "B19/results/pilot_op_compat.csv",
        "B19/results/pilot_compute_calibration.json",
    ]
    hashes = {}
    for rel in files_to_seal:
        p = Path(rel)
        assert p.exists(), f"Cannot seal missing file: {rel}"
        hashes[rel] = sha(p)

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    reg = dict(
        version="RSL-v0.2-Stage-B1.9-Formal-v1.0",
        sealed_at_utc=now_utc.isoformat(),
        sealed_epoch=time.time(),
        formal_weights_present_at_seal=0,
        locked_hyperparams=dict(
            pilot_seeds=[42, 43],
            formal_fresh_seeds5=[201, 202, 203, 204, 205],
            formal_fresh_seeds3=[201, 202, 203],
            b17_frozen_seeds5=[42, 43, 44, 45, 46],
            b18_frozen_seeds5=[101, 102, 103, 104, 105],
            main_steps=320,
            cnn_cm_steps=440,
            vit_cm_steps=360,
            op2_spline_knots=8,
            op2_steps=600,
            op3_steps=450,
            stab_unclamped_anchor_w=0.2,
            stab_barrier_bound=1.8,
            stab_barrier_w=2.0,
            stab_var_floor=0.25,
            stab_f_warmup_steps=40,
            dir_d_rounds=2,
            dir_d_total_steps=440,
            dir_e_steps=360,
            dir_f_coevo_steps=300,
            dir_f_indep_cm_steps=500,
            dir_g_rounds=5,
            dir_g_steps_per_round=80,
        ),
        protocol_sha256=hashes["B19/protocol.md"],
        files_sha256=hashes,
    )
    save_json(B19_DIR / "registered.json", reg)
    print(f"[B19 Seal] Sealed B19/registered.json at {reg['sealed_at_utc']} (0 formal weights, {len(hashes)} files hashed).", flush=True)
    return reg


if __name__ == "__main__":
    seal_preregistration()
