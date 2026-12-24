"""Isolated visual capacity and timing. No simulator, training run, or checkpoints."""

import argparse
import statistics
import torch

from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0 import D0Config, FrameReplay, VisualLearner


class Flat:
    def local(self, position, yaw):
        return -position[:, 2:3].expand(-1, 187), torch.ones_like(yaw, dtype=torch.bool)


def measure(name, fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(10):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    print(
        name,
        "median ms",
        round(statistics.median(samples), 3),
        "peak allocated MiB",
        round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved MiB",
        round(torch.cuda.max_memory_reserved() / 2**20, 1),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="B10")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    n = 4096
    cfg = D0Config(args.variant, frames=args.frames)
    print(torch.cuda.get_device_name(), torch.__version__, cfg)
    gen = torch.Generator(device=device).manual_seed(42)
    ids = torch.arange(n, device=device)
    state = torch.zeros(n, 71, device=device)
    state[:, 2], state[:, 6] = 0.8, 1
    raw = torch.randint(1, 2501, (n, 32, 48), dtype=torch.int16, device=device)
    start = torch.cuda.memory_allocated()
    replay = FrameReplay(n, cfg, device)
    copies = 2 if cfg.mode == "A" else 1
    holding = [
        torch.zeros((500, n, width), dtype=dtype, device=device)
        for width, dtype in ((64 * copies, torch.float16), (copies, torch.int32), (2 * copies - 1, torch.bool))
    ]
    print("rings MiB", (torch.cuda.memory_allocated() - start) / 2**20, len(holding))
    learner = VisualLearner(cfg, device, capture=args.capture)
    terrain = Flat()
    for _ in range(cfg.frames):
        replay.insert(ids, raw, state, terrain)
    measure("insert 4096", lambda: replay.insert(ids, raw, state, terrain))
    measure("encode 1024", lambda: learner.encode(raw[:1024]))
    measure("10 visual updates", lambda: learner.update(replay, ids, gen))
    if learner.predictor is not None:
        with torch.no_grad():
            x = torch.randn(n, 219, device=device)
            with learner.amp(x):
                measure("B direct 32x4096", lambda: [learner.predictor(x) for _ in range(32)])
    if args.render:
        import xml.etree.ElementTree as ET

        import warp as wp

        from instinctlab.assets.pgmt_g1 import G1_CYLINDER_CFG
        from instinctlab.tasks.shadowing.pgmt.supermimic.perception.d0_camera import DepthRenderer

        wp.init()
        urdf = G1_CYLINDER_CFG.spawn.asset_path
        names = [j.get("name") for j in ET.parse(urdf).findall("joint") if j.get("type") != "fixed"]
        ground = wp.Mesh(
            wp.array(
                [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [10.0, 10.0, 0.0], [-10.0, 10.0, 0.0]],
                dtype=wp.vec3,
                device="cuda:0",
            ),
            wp.array([0, 1, 2, 0, 2, 3], dtype=int, device="cuda:0"),
        )
        renderer = DepthRenderer(urdf, names, ground, device)
        image, robot = renderer(state[:1024], with_mask=True)
        clean = renderer(state[:1024], include_robot=False)
        torch.testing.assert_close(image[~robot], clean[~robot])
        assert (image[robot & (clean > 0)] <= clean[robot & (clean > 0)]).all()
        print("self pixels per image", robot[0].sum().item())
        print("mm", image[0, 16, 24].item(), image.min().item(), image.max().item())
        measure("flat FK + rays 1024", lambda: renderer(state[:1024]))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = renderer(state[:1024])
            z = learner.encode(captured)
        for height in (0.8, 1.0):
            state[:, 2] = height
            graph.replay()
            expected = renderer(state[:1024])
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
            torch.testing.assert_close(z, learner.encode(expected))
        assert not torch.equal(image, captured)
        measure("captured FK + rays + encoder 1024", graph.replay)


if __name__ == "__main__":
    main()
