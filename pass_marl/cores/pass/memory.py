import torch
from acac.acac_marl.cores.acac.memory import Memory_epi


class PASSMemory(Memory_epi):
    """
    Extended experience replay buffer for PASS framework.

    Inherits from ACAC's Memory_epi and extends ZERO_PADDING from 12 fields
    to 15 fields by adding: goal_ids, j_r_env_orig, j_r_llm.

    The caller must pass obs_size_with_goal (e.g. [42,42,42]) as obs_dims
    so that the parent class creates 42-dim ZERO_OBS automatically.
    """

    def __init__(self, *args, n_goal_types=0, **kwargs):
        # obs_dims (first positional arg) must already include goal dimensions
        # e.g. [42, 42, 42] for 3 agents with 32-dim obs + 10 goal types
        super().__init__(*args, **kwargs)
        self.n_goal_types = n_goal_types

        # New padding constants for the 3 extra fields
        self.ZERO_GOAL = [torch.tensor(0).view(1, -1)] * self.n_agent
        self.ZERO_R_ORIG = torch.tensor(0.0).view(1, -1)
        self.ZERO_R_LLM = torch.tensor(0.0).view(1, -1)

        # Rebuild ZERO_PADDING as 15-field version
        self.ZERO_PADDING = [(self.ZERO_OBS,          # 0: obs (with goal dim)
                              self.ZERO_VALID,         # 1: mac_start
                              self.ZERO_AVAIL_ACT,     # 2: avail_act
                              self.ZERO_ACT,           # 3: action
                              self.ZERO_REWARD,        # 4: reward
                              self.ZERO_JOINT_REWARD,  # 5: joint_reward
                              self.ZERO_OBS,           # 6: next_obs (with goal dim)
                              self.ZERO_AVAIL_ACT,     # 7: next_avail_act
                              self.ZERO_TERMINATE,     # 8: terminate
                              self.ZERO_VALID,         # 9: mac_valid
                              self.ZERO_JOINT_VALID,   # 10: joint_mac_valid
                              self.ZERO_EXPV,          # 11: exp_valid
                              self.ZERO_GOAL,          # 12: goal_ids
                              self.ZERO_R_ORIG,        # 13: j_r_env_orig
                              self.ZERO_R_LLM)]        # 14: j_r_llm
