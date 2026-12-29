"""Two-process PGMT prototype. Each process sees one card. No DDP process group.

The simulator owns replay, all sampling, collection, WM fitting and logging.
The worker owns the actor and critic optimizers, stochastic critic permutations
and clipping statistics. One in-flight update, with a synchronous policy barrier.
"""

import datetime
import json
import math
import os
import time
import torch
import torch.distributed as dist
from pathlib import Path
from tensordict import TensorDict


def schema(x, flat):
    if torch.is_tensor(x):
        assert x.is_cuda, (x.device, x.shape)
        flat.append(x.detach())
        return ["tensor", list(x.shape), str(x.dtype).removeprefix("torch.")]
    if isinstance(x, (dict, TensorDict)):
        batch = list(x.batch_size) if isinstance(x, TensorDict) else None
        return ["group", batch, [[k, schema(x[k], flat)] for k in sorted(x.keys())]]
    raise TypeError(type(x))


def rebuild(description, buffers, offsets):
    kind, shape, info = description
    if kind == "tensor":
        pos = offsets[info]
        n = math.prod(shape)
        offsets[info] += n
        return buffers[info].narrow(0, pos, n).view(shape)
    result = {k: rebuild(child, buffers, offsets) for k, child in info}
    return result if shape is None else TensorDict(result, batch_size=shape)


def counts(description, sizes):
    kind, shape, info = description
    if kind == "tensor":
        sizes[info] = sizes.get(info, 0) + math.prod(shape)
    else:
        for _, child in info:
            counts(child, sizes)


class Channel:
    """One fixed layout per direction. Pack by dtype and send on the private NCCL group."""

    def __init__(self, wire, name):
        self.wire = wire
        self.name = name
        self.desc = None

    def setup(self, desc):
        self.desc = desc
        sizes = {}
        counts(desc, sizes)
        self.buffers = {key: torch.empty(n, dtype=getattr(torch, key), device="cuda") for key, n in sizes.items()}
        self.views = rebuild(desc, self.buffers, dict.fromkeys(sizes, 0))
        self.flat = []
        assert schema(self.views, self.flat) == desc
        self.nbytes = sum(v.nbytes for v in self.buffers.values())
        print(f"[Pair] {self.name} {len(self.flat)} fields, {self.nbytes / 2**20:.3f} MiB", flush=True)

    @torch.no_grad()
    def send(self, contents):
        flat = []
        desc = schema(contents, flat)
        if self.desc is None:
            self.wire.store.set(self.name, json.dumps(desc))
            self.setup(desc)
        if desc != self.desc:
            raise RuntimeError(f"{self.name} schema changed")
        torch._foreach_copy_(self.flat, flat)
        for buf in self.buffers.values():
            if buf.numel():
                self.wire.pg.send([buf], self.wire.peer, 0).wait()

    def recv(self):
        if self.desc is None:
            self.setup(json.loads(self.wire.store.get(self.name)))
        for buf in self.buffers.values():
            if buf.numel():
                self.wire.pg.recv([buf], self.wire.peer, 0).wait()
        return self.views


class Wire:
    def __init__(self, rank):
        assert torch.cuda.device_count() == 1 and not dist.is_initialized()
        self.root = Path(os.environ["PAIR_ROOT"])
        self.store = dist.FileStore(str(self.root / "store"), 2)
        self.store.set_timeout(datetime.timedelta(minutes=6))
        self.pg = dist.ProcessGroupNCCL(self.store, rank, 2, datetime.timedelta(minutes=6))
        self.peer = 1 - rank
        self.boot = Channel(self, "constants")
        self.job = Channel(self, "job")
        self.reply = Channel(self, "reply")
        self.path = self.root / "optimizer.pt"

    def close(self):
        torch.cuda.synchronize()
        self.pg.shutdown()


def module_state(**modules):
    return {
        f"{key}.{name}": v.detach()
        for key, m in modules.items()
        for name, v in list(m.named_parameters()) + list(m.named_buffers())
        if v.is_cuda
    }


def constants(r):
    out = module_state(terrain=r.terrain)
    for prefix, owner in (("mdp", r.mdp), ("reward", r.rewards), ("field", r.mdp.heightfield)):
        for name, val in vars(owner).items():
            if torch.is_tensor(val) and val.is_cuda:
                out[f"{prefix}.{name}"] = val.detach()
    out["xi"] = r.wm_env.xi
    return out


def request_state(r):
    visual = module_state(vision=r.visual.active) if hasattr(r, "visual") else {}
    return (
        module_state(wm=r.wm_env.dynamics, normalizer=r.policy.normalizer)
        | visual
        | {
            "terrain_gate": r.policy.network.terrain_gate,
            "foot_scale": r.foot_rewards.scale,
        }
    )


def weights(r):
    return module_state(actor=r.policy.network, critic=r.value)


@torch.no_grad()
def copy_fields(dst, src):
    if dst.keys() != src.keys():
        raise RuntimeError(dst.keys() ^ src.keys())
    torch._foreach_copy_([dst[k] for k in src], list(src.values()))


def should_save(r, iteration):
    return iteration % r.cfg.save_interval == 0 or iteration == r.cfg.max_iterations


def save_peer(w, r):
    state = dict(
        policy=r.policy_learner.state_dict(),
        generators={k: r.generators[k].get_state() for k in ("critic", "gradient", "observation")},
    )
    temp = w.path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(w.path)


def load_peer(w, r):
    state = torch.load(w.path, weights_only=False, map_location=r.device)
    counts_before = r.policy_learner.actor_updates, r.policy_learner.critic_updates
    r.policy_learner.load_state_dict(state["policy"])
    assert (r.policy_learner.actor_updates, r.policy_learner.critic_updates) == counts_before
    for name, value in state["generators"].items():
        r.generators[name].set_state(value.cpu())
    w.path.unlink()


def prepare_packet(wm, data):
    # All rollout noise uses an independent generator, owned by the learner.
    # Keep the scan seed draw on the collector: it is shared with native sensing.
    packet = TensorDict(dict(data=TensorDict(data, batch_size=[])), batch_size=[])
    if wm.actor_scan is not None:
        packet["scan"] = wm.actor_scan.prepare(data, wm.horizon)
    return packet


def local_noise(r, packet):
    wm = r.wm_env
    if hasattr(r, "visual"):
        # The learner builds its own camera group table from episode_step.
        # T6 stores the pre-LN GRU state in each replay row's z64.
        inputs = wm.prepare(packet["data"].to_dict(), r.generators["observation"], defer_contexts=True)
        if "importance" in packet.keys():
            inputs["importance"] = packet["importance"]
        if wm.graph_overflow and r.policy_learner.capture_status["actor"]:
            r._reset_update_graphs()
            torch.cuda.empty_cache()
        return inputs
    ids = packet["data", "env_id"]
    batch = len(ids)
    prop, obs = wm.mdp.draw_rollout_noise(batch, wm.horizon, r.generators["observation"])
    inputs = packet.clone(recurse=False)
    inputs["prev_action"] = packet["data", "previous_action"][:, 0]
    inputs["sim_ctx"] = wm.xi[ids]
    inputs["proprio_noise"] = TensorDict(prop, batch_size=[wm.horizon, batch])
    inputs["observation_noise"] = TensorDict(obs, batch_size=[wm.horizon + 1, batch])
    return inputs


def peer(w, r):
    learner = r.policy_learner
    with torch.inference_mode():
        copy_fields(constants(r), w.boot.recv())
    torch.cuda.synchronize()
    w.boot = None
    print("[Pair] learner ready", flush=True)
    while r.current_learning_iteration < r.cfg.max_iterations:
        packet = w.job.recv()
        copy_fields(request_state(r), packet["wm"])
        r.update_learning_rates()
        torch.cuda.synchronize()
        ts = time.perf_counter()
        metrics = learner.update(local_noise(r, packet["inputs"]), train_actor=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - ts
        r.current_learning_iteration += 1
        r.learner_round += 1
        if should_save(r, r.current_learning_iteration):
            save_peer(w, r)
        status = learner.capture_status
        timing = torch.tensor(
            [
                seconds,
                torch.cuda.max_memory_allocated() / 2**30,
                status["actor"],
                status["critic"],
                learner.actor_updates,
                learner.critic_updates,
            ],
            dtype=torch.float64,
            device=r.device,
        )
        w.reply.send(dict(metrics=metrics, weights=weights(r), timing=timing))
        print(f"[Pair] finished {r.current_learning_iteration}, {seconds:.4f}s", flush=True)
    w.close()
    r._cleanup()


def comparison(expected, actual):
    assert expected.keys() == actual.keys()
    result = {}
    for key, x in expected.items():
        y = actual[key]
        assert x.shape == y.shape and x.dtype == y.dtype
        err = (x.double() - y.double()).abs()
        result[key] = torch.stack((err.max(), err.norm() / x.double().norm().clamp_min(1e-12)))
    data = torch.stack(list(result.values())).cpu().tolist()
    assert all(math.isfinite(x) for row in data for x in row)
    return dict(zip(result, data, strict=True))


class Collector:
    def __init__(self, w, runner):
        self.w, self.r = w, runner
        self.prev_update = runner.policy_learner.update
        self.prev_prepare = runner.wm_env.prepare
        self.serial_steps = int(os.getenv("PAIR_SERIAL", "1"))
        self.verify = os.getenv("PAIR_VERIFY") == "1"
        self.count = 0
        self.w.boot.send(constants(runner))
        torch.cuda.synchronize()
        self.w.boot = None
        runner.wm_env.prepare = self.prepare
        runner.policy_learner.update = self.dispatch
        runner.iteration = self.iteration

    def prepare(self, data, generator, *, defer_contexts):
        assert defer_contexts and generator is self.r.generators["observation"]
        if self.verify and self.count == 1:
            self.full = self.prev_prepare(data, generator, defer_contexts=True)
            return self.full.exclude(
                "prev_action", "sim_ctx", "proprio_noise", "observation_noise", "camera_ids", "camera_valid"
            )
        if hasattr(self.r, "visual"):
            self.r.wm_env.camera_groups(data["episode_step"][:, 0])
        return prepare_packet(self.r.wm_env, data)

    def collect_and_fit(self):
        r = self.r
        t = time.perf_counter()
        self.metrics.update(r.collect(r._steps_this_iteration()))
        r._synchronize()
        c = time.perf_counter()
        self.wm = r.world_model_learner.update(r._sample_wm_batches())
        r._synchronize()
        self.timings["Performance/collection_seconds"] = c - t
        self.timings["Performance/wm_seconds"] = time.perf_counter() - c

    def dispatch(self, inputs, *, train_actor):
        assert train_actor
        w, r = self.w, self.r
        learner = r.policy_learner
        prior_updates = learner.actor_updates, learner.critic_updates
        if hasattr(r, "visual"):
            self.timings["Pipeline/visual_version"] = r.visual.version
        w.job.send(dict(wm=request_state(r), inputs=inputs))
        r._synchronize()
        self.timings["Pipeline/dispatch_seconds"] = time.perf_counter() - self.begin_dispatch
        if self.verify and self.count == 1:
            assert not self.overlap
            if "importance" in inputs.keys():
                self.full["importance"] = inputs["importance"]
            reference = self.prev_update(self.full, train_actor=True)
            del self.full
        if self.overlap:
            self.collect_and_fit()
        wait = time.perf_counter()
        answer = w.reply.recv()
        r._synchronize()
        self.timings["Pipeline/wait_seconds"] = time.perf_counter() - wait
        elapsed, peak, actor_graph, critic_graph, au, cu = answer["timing"].tolist()
        self.timings.update(
            {
                "Performance/policy_critic_seconds": elapsed,
                "Performance/cuda_graph_actor": actor_graph,
                "Performance/cuda_graph_critic": critic_graph,
                "Pipeline/worker_peak_gib": peak,
                "Pipeline/request_mib": w.job.nbytes / 2**20,
                "Pipeline/response_mib": w.reply.nbytes / 2**20,
            }
        )
        if self.verify and self.count == 1:
            results = dict(
                weights=comparison(weights(r), answer["weights"]),
                metrics=comparison(reference, answer["metrics"]),
            )
            (Path(os.environ["PAIR_AUDIT"]) / "pair_parity.json").write_text(json.dumps(results, indent=2))
            print("[Pair] worst absolute deltas", {k: max(i[0] for i in rows.values()) for k, rows in results.items()})
        assert (
            au == prior_updates[0] + 1
            and cu == prior_updates[1] + learner.cfg.critic_epochs * learner.cfg.critic_minibatches
        )
        learner.actor_updates, learner.critic_updates = int(au), int(cu)
        copy_fields(weights(r), answer["weights"])
        if should_save(r, r.current_learning_iteration + 1):
            load_peer(w, r)
        return dict(answer["metrics"])

    def iteration(self, train_actor=True):
        r = self.r
        assert train_actor and r._updates_this_iteration() == 1 and not r.command.flat_warmup_active
        self.count += 1
        self.metrics = r._before_iteration(train_actor)
        self.overlap = self.count > self.serial_steps
        self.timings = {"Pipeline/lag_wm_updates": int(self.overlap)}
        if not self.overlap:
            self.collect_and_fit()
        elif self.count == 1:
            r.replay_buffer.prepare_recovery(r.options, r.command, r.mdp.reference_frames)
        self.begin_dispatch = time.perf_counter()
        policy = r._update_policy(train_actor)
        r._synchronize()
        if hasattr(r, "visual"):
            self.timings["Pipeline/lag_visual_versions"] = r.visual.version - self.timings["Pipeline/visual_version"]
        metrics = r._combine_metrics(self.metrics, self.wm, policy)
        metrics.update(self.timings)
        metrics["Performance/collection_steps"] = r.collection_steps
        metrics["Performance/collected_this_round"] = r.last_steps
        if r.current_learning_iteration + 1 == r.cfg.max_iterations:
            self.w.close()
        return metrics


def install(runner):
    role = os.getenv("PAIR_ROLE")
    if role is None:
        return False
    if (
        not runner.warmup_complete
        or runner.command.flat_warmup_active
        or not runner._capture_actor
        or runner.current_learning_iteration >= runner.cfg.max_iterations
        or runner.__class__.__name__ not in {"PGMTSuperMimicRunner", "TemporalRunner"}
    ):
        raise ValueError("The pair prototype needs a post-warmup K01 or K02 resume with CUDA Graph enabled")
    if hasattr(runner, "visual") and (runner.depth.architecture, runner.depth.variant, runner.depth.source) != (
        "t6",
        "C10LN",
        "online",
    ):
        raise ValueError("Only the K02 T6-Online depth variant has a compatible input contract")
    if role == "learner":
        peer(Wire(1), runner)
        return True
    if role != "collector":
        raise ValueError(role)
    Collector(Wire(0), runner)
    return False
