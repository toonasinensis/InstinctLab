from tensordict import TensorDict

from ..supermimic.envs.pgmt_world_model_env import PGMTWorldModelEnv
from ..supermimic.runners.pgmt_runner import PGMTSuperMimicRunner


class PacketWorldModelEnv(PGMTWorldModelEnv):
    replay_references = True

    def reference_contexts(self, data):
        placement = self.start(data)
        batch = len(data["env_id"])
        contexts = [TensorDict(self.mdp.context(placement), batch_size=[batch])]
        for step in range(self.horizon):
            placement["motion"] = data["mm_next_motion"][:, step]
            placement["frame"] = data["mm_next_frame"][:, step]
            contexts.append(TensorDict(self.mdp.context(placement), batch_size=[batch]))
        return contexts


class PacketRunner(PGMTSuperMimicRunner):
    imagination_type = PacketWorldModelEnv

    def _capture_transition(self, dt):
        result = super()._capture_transition(dt)
        self.terminal["mm_next_motion"] = self.command.motion_ids.clone()
        self.terminal["mm_next_frame"] = self.command.motion.cursor * 11
        return result
