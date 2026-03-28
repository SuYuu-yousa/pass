from acac.acac_marl.cores.acac.learner_acac import Learner_ACAC


class PASSLearner(Learner_ACAC):
    """
    PASS v3 Learner.

    Standard 12-field transitions, standard GAE.
    Only override: _get_input_shape adds n_subtask_dims to critic input
    so the joint critic sees the augmented obs dimensions.
    """

    def __init__(self, *args, n_subtask_dims=0, **kwargs):
        self.n_subtask_dims = n_subtask_dims
        super().__init__(*args, **kwargs)

    def _get_input_shape(self):
        base = super()._get_input_shape()
        if self.n_subtask_dims > 0:
            return [d + self.n_subtask_dims for d in base]
        return base
