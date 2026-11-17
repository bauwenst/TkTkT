from ._base import _DeterministicBPETokeniser, WithSpecials


class ClassicBPE(_DeterministicBPETokeniser[WithSpecials]):
    """
    BPE with binary merges (that's what the P stands for).
    Technically the constructor allows merges with more than two types.
    """
    pass
