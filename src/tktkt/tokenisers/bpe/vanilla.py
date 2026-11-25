from ._base import _DeterministicBPETokeniser


class ClassicBPE(_DeterministicBPETokeniser):
    """
    BPE with binary merges (that's what the P stands for).
    Technically the constructor allows merges with more than two types.
    """
    pass
