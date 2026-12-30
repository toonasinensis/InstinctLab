"""C10 imagination with exposure-synchronous temporal features."""

import torch
from torch.nn import functional as F

from ..perception.temporal_live import advance, empty_memory
from .d0_env import D0Env


class TemporalEnv(D0Env):
    def prepare(self, data, generator, *, defer_contexts=False):
        overflow = getattr(self, "graph_overflow", False)
        inputs = super().prepare(data, generator, defer_contexts=defer_contexts)
        if overflow != self.graph_overflow and self.device.type == "cuda":
            # Cold starts can alternate between padded and dynamic camera
            # groups. Release inactive blocks in both directions on stream changes.
            torch.cuda.empty_cache()
        if getattr(self, "hoi", None) is not None:
            # TensorDict inputs are copied into the graph on every replay, including the ramp value.
            inputs["hoi_episode"] = data["hoi_episode"][:, 0].contiguous()
            inputs["hoi_step"] = data["episode_step"][:, 0].int()
        if self.visual.cfg.architecture == "t4":
            inputs["prefix"] = self.journal.read(data["env_id"], data["frame_count"][:, 0], data["episode_step"][:, 0])
        return inputs

    def _on_reset(self, inputs):
        super()._on_reset(inputs)
        cfg = self.visual.cfg
        if getattr(self, "hoi", None) is not None:
            self.hoi_episode, self.hoi_step = inputs["hoi_episode"], inputs["hoi_step"]
        if cfg.architecture == "t4":
            self.memory = inputs["prefix"].clone()
        elif cfg.architecture == "t6":
            # Store the pre-LN recurrent state in the same 64 fp16 slots as C10.
            self.memory = self.data["z"][:, 0].clone()
            self.visual_path[0] = F.layer_norm(self.memory.float(), (64,)).half().float()
        else:
            self.memory = empty_memory(cfg, len(self.ids), self.ids.device)

    @torch.no_grad()
    def external_latent(self, state, step, history=None):
        cfg = self.visual.cfg
        previous = self.visual_path[-1]
        if step == self.horizon:
            return previous
        phase = step % cfg.period
        fresh, valid = self.groups[0][phase], self.groups[1][phase]
        z = previous.clone()
        for ids, mask in zip(fresh.split(cfg.chunk), valid.split(cfg.chunk), strict=True):
            pose = state.detach()[ids]
            if getattr(self, "hoi", None) is not None:
                frame = (self.hoi_step[ids] + step) // cfg.period
                raw, params, changed = self.hoi.render(self.renderer, pose, self.hoi_episode[ids], frame)
                if hasattr(self, "hoi_audit"):
                    # In-place counters survive CUDA Graph replay. Exclude padding.
                    self.hoi_audit.add_(
                        torch.stack(
                            (
                                mask.sum(),
                                (mask & (params[:, 15] > 0)).sum(),
                                (changed & mask[:, None, None]).sum(),
                                (mask & (params[:, 11] > 0)).sum(),
                            )
                        )
                    )
            else:
                raw = self.renderer(pose)
            old = self.memory[ids]
            proposal, new = advance(
                cfg,
                self.visual.active,
                raw,
                history.detach()[ids, -5:],
                old,
                previous[ids].half(),
                blur_batch=cfg.chunk,
            )
            if old.shape[1]:
                self.memory[ids] = torch.where(mask.view(-1, *([1] * (old.ndim - 1))), new, old)
            z[ids] = torch.where(mask[:, None], proposal.float(), previous[ids])
        return z
