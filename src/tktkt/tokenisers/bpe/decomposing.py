"""
Tokenisers that have flags attached to types in the vocabulary and recursively decompose the results of BPE merging
until no token has a flag.

ScaffoldBPE and TrimmedBPE are like this.
"""
from functools import lru_cache

from ._base import _DeterministicBPETokeniser, MergeList
from ...interfaces.tokenisers import *
from ...util.types import NamedIterable, Tokens

__all__ = ["ScaffoldBPE", "TrimmedBPE"]


class RecursivelyDecomposingBPE(_DeterministicBPETokeniser[WithSpecials]):
    """
    First applies BPE like normal, and then recursively undoes applied merges until all tokens are NOT in a predefined set of illegal types.
    """

    def __init__(self, preprocessor: Preprocessor,
                 expanded_vocab: Vocab[WithSpecials], merges: MergeList,  # TODO: Although you need the expanded vocabulary in the constructor (you need the full BPE graph), you should report a smaller vocabulary size and have a compacted ID mapping for downstream models, lest you have unused embeddings. The same is true for BPE-knockout and PickyBPE.
                 disabled_set: set[str]):
        """
        :param expanded_vocab: Vocabulary including both the types that remain accessible AND the types to be disabled.
        """
        super().__init__(
            preprocessor=preprocessor,

            vocab=expanded_vocab,
            merges=merges
        )
        self._disabled = disabled_set & set(expanded_vocab.keys())

    @lru_cache(maxsize=1024*1024)
    def tokenise(self, pretoken: str) -> Tokens:
        # Do BPE
        old_tokens = super().tokenise(pretoken)

        # Undo BPE
        new_tokens = []
        for token in old_tokens:
            new_tokens.extend(self._recursivelyDecompose(token))
        return new_tokens

    def _recursivelyDecompose(self, token: str) -> Tokens:
        if token not in self.vocab:  # Might be a problem considering that BTE doesn't automatically convert unknown characters to [UNK].
            raise ValueError(f"Cannot decompose token that doesn't have a type in the vocabulary: {token}")

        if token not in self._disabled:
            return [token]
        else:
            part1, part2 = self.merge_graph.merges_of[token][0].parts
            return self._recursivelyDecompose(part1) + self._recursivelyDecompose(part2)


class ScaffoldBPE(RecursivelyDecomposingBPE):
    """
    ScaffoldBPE is a recursively decomposing BPE tokeniser which flags types based on their frequency during training.
    During segmentation (after vocabularisation), it is just another recursively decomposing BPE tokeniser.
    https://arxiv.org/abs/2404.17808v2
    """
    pass


class TrimmedBPE(RecursivelyDecomposingBPE):
    """
    Flags types for decomposition if they are too infrequent.
    https://aclanthology.org/2024.insights-1.7/
    """
    pass
