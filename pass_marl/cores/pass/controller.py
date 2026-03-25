from acac.acac_marl.cores.acac.controller import MAC


class PASSMAC(MAC):
    """
    PASS Multi-Agent Controller.

    Extends ACAC's MAC by augmenting actor and critic input dimensions
    with goal one-hot encoding dimensions (n_goal_types).
    When n_goal_types=0, behavior is identical to the base MAC class.
    """

    def __init__(self, env, obs_last_action=False, n_goal_types=0, **kwargs):
        self.n_goal_types = n_goal_types
        super().__init__(env, obs_last_action=obs_last_action, **kwargs)

    def _get_actor_input_shape(self, agent_idx):
        base = super()._get_actor_input_shape(agent_idx)
        return base + self.n_goal_types

    def _get_critic_input_shape(self):
        base = super()._get_critic_input_shape()
        return [dim + self.n_goal_types for dim in base]
