from acac.acac_marl.cores.acac.memory import Memory_epi


class PASSMemory(Memory_epi):
    """
    PASS v3 experience replay buffer.

    Identical to base Memory_epi. The caller passes obs_size already
    augmented with subtask dims (e.g. [36,36,36] for 3 agents with
    32-dim env obs + 3 subtask hints + 1 progress).

    Standard 12-field transitions — no extra fields.
    """
    pass
