"""Train one representation from scratch. No policy or world model is loaded."""

import argparse
import copy
import json
import time
import torch
from pathlib import Path

from instinctlab.tasks.shadowing.pgmt.supermimic.config import OptimizerCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_learner_utils import (
    build_optimizers,
    hidden_matrices,
    optimize,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal import LAGS, TemporalModel
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_data import Trajectories
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.temporal_metrics import evaluate, probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=LAGS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    stream = torch.Generator(device=device).manual_seed(args.seed + 8137)
    data = Trajectories(args.data, device)
    model = TemporalModel(args.mode).to(device)
    enc = model.encoder
    target = copy.deepcopy(enc).eval().requires_grad_(False)
    target_decoder = copy.deepcopy(model.decoder).eval().requires_grad_(False)
    cfg = OptimizerCfg(kind="muon", lr=0.0002)
    matrices = [enc.cnn.projection[0].weight, *hidden_matrices(model.decoder)]
    if enc.fusion is not None:
        matrices.extend(hidden_matrices(enc.fusion))
    opt = build_optimizers(model, matrices, cfg)
    params = list(model.parameters())
    config = dict(
        mode=args.mode,
        seed=args.seed,
        steps=args.steps,
        frames_per_update=512,
        held=data.held,
        graph=args.graph,
        prefix=enc.prefix,
        clips_frames=len({(r["clip"], r["frame"]) for r in data.rows}),
        train_clips_frames=len({(data.rows[i]["clip"], data.rows[i]["frame"]) for i in data.groups["train"]}),
        splits={k: len(v) for k, v in data.groups.items()},
        table=data.digest,
        cases=len(data.rows),
        valid=int(data.ok.sum()),
        windows=len(data.windows),
        gpu=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in params),
    )
    print(config, flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    ids = torch.tensor(data.groups["motion"], device=device)
    ids = ids[data.ok[ids, :32].all(-1)][:64]
    assert len(ids) > 0
    state = None
    total = torch.zeros((), device=device)

    def update():
        raw, prop, mask, y = data.sample(enc.prefix, stream)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss = (model(raw, prop, mask) - y).square().mean()
        norm = optimize(opt, loss, params, cfg)
        total.add_(loss.detach())
        return norm, raw[0, -1].float().sum()

    def save(step, path):
        temp = path.with_suffix(".tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                target=target.state_dict(),
                target_decoder=target_decoder.state_dict(),
                config=config,
                step=step,
            ),
            temp,
        )
        temp.replace(path)

    graph = None
    work = torch.cuda.Stream()
    work.wait_stream(torch.cuda.current_stream())
    last = 0
    start = time.monotonic()
    with torch.cuda.stream(work):
        for step in range(1, args.steps + 1):
            if step == 11 and args.graph:
                graph = torch.cuda.CUDAGraph()
                graph.register_generator_state(stream)
                with torch.cuda.graph(graph, stream=work):
                    norm, check = update()
            if graph is None:
                norm, check = update()
            else:
                graph.replay()
            if step % 10 == 0 or step == args.steps:
                version = (step - 1) // 10
                decay = min(0.99, (version + 1) / (version + 10))
                with torch.no_grad():
                    for shadow, online in ((target, enc), (target_decoder, model.decoder)):
                        torch._foreach_lerp_(list(shadow.parameters()), list(online.parameters()), 1 - decay)
            if step in (1, 10, 11, 12, 100, 500, 1000, 12000) or step % 5000 == 0 or step == args.steps:
                mse = float(total) / (step - last)
                last = step
                total.zero_()
                row = dict(
                    step=step,
                    mse=mse,
                    grad_norm=float(norm),
                    sample_sum=int(check),
                    elapsed=time.monotonic() - start,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                )
                if step % 5000 == 0 or step == args.steps:
                    progress, state = probe(target, data, ids, state)
                    row.update(progress)
                with (out / "progress.jsonl").open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                print(row, flush=True)
            if step in (12000, 50000, 100000, 200000, 300000, 400000) and step != args.steps:
                dest = out / f"step-{step}"
                dest.mkdir()
                save(step, dest / "encoder.pt")
                metrics = evaluate(model, target, data, dest, target_decoder)
                (dest / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    torch.cuda.current_stream().wait_stream(work)
    save(args.steps, out / "encoder.pt")
    model.eval()
    metrics = evaluate(model, target, data, out, target_decoder)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print("Finished", args.mode, metrics["motion"]["ema/history"], flush=True)


if __name__ == "__main__":
    main()
