from tensordict import TensorDict

from ..supermimic.envs.pgmt_world_model_env import PGMTWorldModelEnv
from ..supermimic.pgmt_sim_context import ordinary
from ..supermimic.runners.pgmt_runner import PGMTSuperMimicRunner


class OnlineWorldModelEnv(PGMTWorldModelEnv):
    def reference_contexts(self, data):
        names = [key.removeprefix("mm_before_") for key in data if key.startswith("mm_before_")]
        initial = {k: data["mm_before_" + k][:, 0] for k in names}
        batch = len(data["env_id"])
        contexts = [TensorDict(initial, batch_size=[batch])]
        for step in range(self.horizon):
            values = {k: data["mm_after_" + k][:, step] for k in names}
            contexts.append(TensorDict(values, batch_size=[batch]))
        return contexts


class OnlineRunner(PGMTSuperMimicRunner):
    imagination_type = OnlineWorldModelEnv

    def snapshot_reference(self, prefix):
        placement = self.mdp.placement()
        context = self.mdp.context(dict(placement, env_id=self.ids))
        context["phase"] = self.env.unwrapped.episode_length_buf.float() / self.env.unwrapped.max_episode_length
        return {prefix + key: ordinary(value) for key, value in context.items()}

    def _collection_fields(self):
        return self.snapshot_reference("mm_before_")

    def _capture_transition(self, dt):
        reward = super()._capture_transition(dt)
        self.terminal.update(self.snapshot_reference("mm_after_"))
        return reward
