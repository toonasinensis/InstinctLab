import math
import torch

from ..selection import TERRAIN_FAMILIES
from ..tensor_math import yaw_angle


def actor_scan_pose(state, layout):
    return torch.cat((state[:, layout["position"]], yaw_angle(state[:, layout["rotation"]])[:, None]), dim=-1)


class ActorHeightScan:
    def __init__(
        self,
        rate_hz,
        step_dt,
        section,
        noise_std_m=0.0,
        random_phase=False,
        flat_zero_probability=0.0,
        delay_range_ms=None,
    ):
        if not math.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError("Actor heightscan frequency must be positive and finite")
        ratio = 1.0 / (step_dt * rate_hz)
        period = round(ratio)
        if period < 1 or not math.isclose(ratio, period, rel_tol=1e-7):
            raise ValueError("Actor heightscan frequency must divide the policy control frequency")
        if not math.isfinite(noise_std_m) or noise_std_m < 0:
            raise ValueError("Actor heightscan noise standard deviation must be finite and nonnegative")
        if not 0 <= flat_zero_probability <= 1:
            raise ValueError("Actor heightscan flat zero probability must be in [0, 1]")
        self.period = period
        self.section = section
        self.noise_std_m = noise_std_m
        self.random_phase = random_phase
        self.flat_zero_probability = flat_zero_probability
        self.delay_range_ms = tuple(delay_range_ms) if delay_range_ms is not None else None
        if self.delay_range_ms is not None:
            low, high = self.delay_range_ms
            if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
                raise ValueError("Actor heightscan delay bounds must be finite, nonnegative, and ordered")
            step_ms = step_dt * 1000
            self.delay_steps = math.ceil(low / step_ms - 1e-7), math.floor(high / step_ms + 1e-7)
            if self.delay_steps[0] > self.delay_steps[1]:
                raise ValueError("Actor heightscan delay range must contain a whole number of control steps")
            self.delay_slots = 1 + self.delay_steps[1] // period + int(random_phase)

    def refresh(self, episode_step, phase, accept=True):
        return (episode_step == 0) | ((episode_step.remainder(self.period) == phase) & accept)

    def hold(self, previous, current, episode_step, phase=0, accept=True):
        return torch.where(self.refresh(episode_step, phase, accept)[:, None], current, previous)

    def draw_delay(self, shape, device, generator):
        low, high = self.delay_steps
        return torch.randint(low, high + 1, shape, device=device, dtype=torch.int32, generator=generator)

    def advance_delay(self, state, frame, episode_step, delay, phase=0, accept=True):
        if state is None:
            frames = frame.new_zeros(len(frame), 1 + self.delay_slots, frame.shape[-1])
            arrivals = delay.new_full((len(frame), 1 + self.delay_slots), -1)
        else:
            frames, arrivals = state
        reset = episode_step == 0
        held, captures = frames[:, 0], frames[:, 1:]
        arrivals = arrivals.masked_fill(reset[:, None], -1)
        held_arrival, scheduled = arrivals[:, 0], arrivals[:, 1:]
        capture = self.refresh(episode_step, phase, accept)
        scheduled = torch.where(
            capture[:, None],
            torch.cat(((episode_step + delay).to(arrivals.dtype)[:, None], scheduled[:, :-1]), dim=1),
            scheduled,
        )
        captures = torch.where(capture[:, None, None], torch.cat((frame[:, None], captures[:, :-1]), dim=1), captures)
        ready = (scheduled >= 0) & (scheduled <= episode_step[:, None])
        delivered = ready.any(dim=1)
        index = ready.to(torch.int32).argmax(dim=1, keepdim=True)
        latest = captures.gather(1, index[:, :, None].expand(-1, -1, frame.shape[-1])).squeeze(1)
        held = torch.where(delivered[:, None], latest, held.masked_fill(reset[:, None], 0))
        held_arrival = torch.where(delivered, scheduled.gather(1, index).squeeze(1), held_arrival)
        return torch.cat((held[:, None], captures), dim=1), torch.cat((held_arrival[:, None], scheduled), dim=1)

    def draw_noise(self, shape, device, generator):
        noise = torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
        return (noise * self.noise_std_m).to(torch.float16)

    @staticmethod
    def add_noise(scan, noise):
        return scan if noise is None else (scan + noise.to(scan.dtype)).clamp(-5, 5)

    def flat_zero_mask(self, previous, family, episode_step, generator):
        flat = family == TERRAIN_FAMILIES["flat"]
        draw = torch.rand(family.shape, device=family.device, generator=generator)
        selected = flat & (draw < self.flat_zero_probability)
        return selected if previous is None else torch.where(episode_step == 0, selected, previous & flat)

    def observation(self, observation, held_scan, zero_mask=None, keep_cells=None):
        if zero_mask is not None:
            mask = zero_mask[:, None]
            if keep_cells is not None:
                mask = mask & ~keep_cells
            held_scan = held_scan.masked_fill(mask, 0)
        return torch.cat((observation[:, : self.section.start], held_scan), dim=-1)
