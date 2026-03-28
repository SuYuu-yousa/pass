from acac.acac_marl.cores.acac.controller import MAC


class PASSMAC(MAC):
    """
    PASS v3 Multi-Agent Controller.

    Extends ACAC's MAC by augmenting actor and critic input dimensions
    with subtask hint dimensions: n_agent (one scalar per agent) + 1 (progress).
    When n_subtask_dims=0, behavior is identical to the base MAC class.
    """

    def __init__(self, env, obs_last_action=False, n_subtask_dims=0, **kwargs):
        self.n_subtask_dims = n_subtask_dims
        super().__init__(env, obs_last_action=obs_last_action, **kwargs)

    def _get_actor_input_shape(self, agent_idx):
        base = super()._get_actor_input_shape(agent_idx)
        return base + self.n_subtask_dims

    def _get_critic_input_shape(self):
        base = super()._get_critic_input_shape()
        return [dim + self.n_subtask_dims for dim in base]
