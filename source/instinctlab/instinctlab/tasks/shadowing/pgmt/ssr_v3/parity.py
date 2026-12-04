"""Eager vs CUDA-Graph actor updates with active SSR v3: same inputs, weights and RNG state.

Runs through ``train.main()`` (same task/config), replaces ``learn`` and exits. Writes
``parity.json`` under ``--out``. Pass criterion: per-call loss error < 1e-4 (relative) and
relative L2 of the parameter change after every call < 0.002.
"""

import copy
import json
import time
import torch

from . import train
from .runner import SSRRunnerV3

CALLS = 6  # capture_warmup=3 eager calls, then capture + replay, then two more replays.


def _params(learner):
    return torch.cat([p.detach().flatten() for p in learner.policy.network.parameters()]).clone()


def _rng(learner):
    return [g.get_state() for g in (learner.generator, learner.gradient_generator)], torch.cuda.get_rng_state()


def _set_rng(learner, state):
    for g, s in zip((learner.generator, learner.gradient_generator), state[0]):
        g.set_state(s)
    torch.cuda.set_rng_state(state[1])


def benchmark(self, iterations):
    self._before_iteration(False)
    self.collect(32)
    self.refresh_predictor()
    self.guidance.active.fill_(1.0)
    learner = self.policy_learner
    assert self.guidance.cfg["weight"] > 0 and learner.capture_actor
    inputs = torch.stack([self.wm_env.prepare(self.wm_env.sample_initial_states(), self.generators["observation"])])
    learner.policy.network.train()
    learner.policy.normalizer.eval()
    self.wm_env.dynamics.eval().requires_grad_(False)
    learner.value.requires_grad_(False)
    snapshot, rng = copy.deepcopy(learner.state_dict()), _rng(learner)
    start = _params(learner)
    runs = {}
    for name, fn in (("eager", learner._update_from), ("graph", None)):
        learner.load_state_dict(copy.deepcopy(snapshot))  # Also resets any captured graph.
        _set_rng(learner, rng)
        fn = fn or learner._actor_update
        torch.cuda.reset_peak_memory_stats()
        losses, params, seconds = [], [], []
        for _ in range(CALLS):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn(inputs)
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - t)
            losses.append(float(out["loss"]))
            params.append(_params(learner))
        runs[name] = dict(losses=losses, params=params, seconds=seconds, peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    report = dict(
        captured=learner.capture_status,
        ssr_weight=self.guidance.cfg["weight"],
        ssr_imagination_batch_size=self.wm_env.ssr_imagination_batch_size,
        calls=[],
    )
    ok = True
    for i in range(CALLS):
        e, g = runs["eager"], runs["graph"]
        change = (e["params"][i] - start).norm().clamp_min(1e-12)
        row = dict(
            call=i + 1,
            graph_phase="eager warmup" if i < 3 else ("capture+replay" if i == 3 else "replay"),
            loss_eager=e["losses"][i],
            loss_graph=g["losses"][i],
            loss_relative_error=abs(e["losses"][i] - g["losses"][i]) / max(abs(e["losses"][i]), 1e-12),
            param_change_relative_l2=float((g["params"][i] - e["params"][i]).norm() / change),
            seconds_eager=e["seconds"][i],
            seconds_graph=g["seconds"][i],
        )
        ok &= row["loss_relative_error"] < 1e-4 and row["param_change_relative_l2"] < 0.002
        report["calls"].append(row)
        print("SSR_V3_PARITY", json.dumps(row), flush=True)
    report.update(passed=bool(ok), peak_gb_eager=runs["eager"]["peak_gb"], peak_gb_graph=runs["graph"]["peak_gb"])
    (self.log_root / "parity.json").write_text(json.dumps(report, indent=2))
    print("SSR_V3_PARITY_RESULT", json.dumps({k: v for k, v in report.items() if k != "calls"}), flush=True)
    raise SystemExit(0 if ok else 3)


if __name__ == "__main__":
    # Only when run as a script: task auto-registration imports this module too.
    SSRRunnerV3.learn = benchmark
    train.main()
