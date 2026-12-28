"""Single-rank PGMT diagnostics. Accumulate sums and counts, never average per-step ratios."""
import torch
from ...selection import CLIP_DIRECTIONS


class TerrainMetrics:
    def __init__(self, terms, seconds, device):
        self.terms, self.seconds = terms, seconds
        self.flags = ("root_height", "root_tilt", "body_error", "motion_end", "tile_exit")
        self.sums = torch.zeros(3, 10 * len(CLIP_DIRECTIONS), len(terms) + 3 + len(self.flags), device=device)
        self.round = 0

    def index(self, data, start=False):
        group = data["clip_direction"] if "clip_direction" in data else data["family"]
        idx = group.long() * 10 + data["level"].long().clamp(0, 9)
        return idx[:, 0] if start else idx.flatten()

    @torch.no_grad()
    def add(self, kind, index, terms):
        x = terms.reshape(-1, len(self.terms)).float()
        self.sums[kind, :, :x.size(1)+1].index_add_(0, index, torch.cat((torch.ones_like(x[:, :1]), x), 1))

    @torch.no_grad()
    def finish(self, group, done, running, terms, length, manager):
        idx = done.nonzero().flatten()
        flags = [manager.get_term(k)[idx] for k in self.flags]
        fail = flags[0] | flags[1] | flags[2]
        extra = torch.stack([length[idx], fail, *flags], 1).float()
        total = (running[idx] + terms[idx]) / self.seconds
        self.sums[2].index_add_(0, group[idx], torch.cat((torch.ones_like(total[:, :1]), total, extra), 1))

    def take(self):
        self.round += 1
        if self.round != 1 and self.round % 25:
            return {}
        stats = self.sums.cpu().numpy().copy().reshape(3, len(CLIP_DIRECTIONS), 10, -1)
        self.sums.zero_()
        result = {}
        for k, prefix in enumerate(("RealReward", "ImaginedReward", "EpisodeReward")):
            for name, levels in zip(CLIP_DIRECTIONS, stats[k]):
                terrain = name.title().replace("_", "")
                row = levels.sum(0)
                n = row[0]
                if n == 0:
                    continue
                values = row[1:1+len(self.terms)] / n
                key = f"{prefix}ByTerrain/{terrain}/"
                result[key+"samples"] = n
                result[key+"total"] = values.sum()
                result.update({key+t: v for t,v in zip(self.terms, values)})
                if k == 0:
                    result[f"TerrainShare/{terrain}"] = n / stats[0,:,:,0].sum()
                if k == 2:
                    for term, value in zip(("length","failure_rate","root_height_or_recovery_timeout","root_tilt_or_drift",*self.flags[2:]), row[1+len(self.terms):]):
                        result[f"TerminationByTerrain/{terrain}/{term}"] = value / n
        return result
