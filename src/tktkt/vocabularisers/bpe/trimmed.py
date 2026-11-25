from typing_extensions import Self
from pathlib import Path
from abc import abstractmethod

from collections import Counter
import numpy.random as npr

from .vanilla import BPEArtifacts, CacheableBPEArtifacts
from ...tokenisers.bpe._base import Vocab, MergeList
from ...tokenisers.bpe.vanilla import ClassicBPE
from ...interfaces.vocabularisers import *
from ...util.iterables import fst
from ...util.strings import shash


class AblatedBPEArtifacts(BPEArtifacts):
    @abstractmethod
    def getAblations(self) -> set[str]:
        pass


class CacheableAblatedBPEArtifacts(CacheableBPEArtifacts, AblatedBPEArtifacts):
    def __init__(self, types: list[str], merges: list[tuple[str,...]], ablated_types: set[str]):
        super().__init__(types=types, merges=merges)
        self._disabled = ablated_types

    def getAblations(self) -> set[str]:
        return self._disabled

    def store(self, cache_path: Path):
        super().store(cache_path)
        with open(cache_path / "ablations.txt", "w", encoding="utf-8") as handle:
            for t in self._disabled:
                handle.write(f"{t}\n")

    @classmethod
    def load(cls, cache_path: Path) -> Self:
        bpe_artifacts = super().load(cache_path)
        with open(cache_path / "ablations.txt", "r", encoding="utf-8") as handle:
            ablations = [line.rstrip() for line in handle]
        return cls(
            types=bpe_artifacts._types,
            merges=bpe_artifacts._merges,
            ablated_types=set(ablations)
        )

    @classmethod
    def exists(cls, cache_path: Path) -> bool:
        return super().exists(cache_path) and (cache_path / "ablations.txt").exists()


class _FrequencyBasedRecursivelyDecomposingBPEVocabulariser(UnsupervisedVocabulariser[CacheableAblatedBPEArtifacts]):
    """
    Vocabulariser that finds the types to disable for a RecursivelyDecomposingBPE tokeniser,
    by tokenising a corpus and computing the unigram distribution on which some operation is applied.

    Note: this vocabulariser does NOT train the BPE tokeniser used to tokenise the corpus.
    """

    def __init__(self, preprocessor: Preprocessor, vocab: Vocab, merges: MergeList):
        super().__init__(preprocessor=preprocessor)
        self._tokeniser = ClassicBPE(preprocessor=preprocessor, vocab=vocab, merges=merges)

    def _identifierPartial(self) -> str:
        return shash(repr(self.preprocessor)) + "_" + shash(" ".join(sorted(self._tokeniser.vocab)))

    def _cacheType(self):
        return CacheableAblatedBPEArtifacts

    @abstractmethod
    def _selectTypesToTrim(self, type_distribution: Counter[str]) -> set[str]:
        pass

    def _getNonAlphabet(self) -> set[str]:
        return {t for t in self._tokeniser.vocab if not self._tokeniser.merge_graph.inAlphabet(t)}

    def _vocabulariseFromWords(self, word_iterable: NamedIterable[tuple[str,int]]) -> CacheableAblatedBPEArtifacts:
        # Get counts and find types
        type_counts = Counter()
        for word, count in word_iterable:
            for token in self._tokeniser.tokeniseWithPreprocessing(word):
                type_counts[token] += count
        disabled_types = self._selectTypesToTrim(type_counts) & self._getNonAlphabet()

        return CacheableAblatedBPEArtifacts(
            types=list(self._tokeniser.types()),
            merges=[tuple(m.split(" ")) for m in self._tokeniser.merge_graph.getRawMerges()],
            ablated_types=disabled_types
        )

    def _vocabulariseFromSentences(self, sentence_iterable: NamedIterable[str]) -> CacheableAblatedBPEArtifacts:
        return self._vocabulariseFromWords(self._preprocessSentencesToPretokenCounts(sentence_iterable))


class TrimmedBPEVocabulariser(_FrequencyBasedRecursivelyDecomposingBPEVocabulariser):
    """
    Disable all types that appear <= threshold times when tokenising the given corpus.
    This process is done in parallel (find all types, then disable them) rather than serially (find a type, disable
    it, find a type with the updated tokeniser, disable it, ...).

    I suspect that this process is idempotent, but I'm too lazy to prove it.
    """

    def __init__(self, preprocessor: Preprocessor,
                 vocab: Vocab, merges: MergeList,
                 keep_type_if_more_frequent_than: int):
        super().__init__(preprocessor=preprocessor, vocab=vocab, merges=merges)
        self._threshold = keep_type_if_more_frequent_than

    def _cacheSubfolder(self) -> str:
        return "trimmedbpe"

    def _selectTypesToTrim(self, type_distribution: Counter[str]) -> set[str]:
        return {t for t in self._tokeniser.vocab if type_distribution[t] <= self._threshold}


class RandomDropBPE(_FrequencyBasedRecursivelyDecomposingBPEVocabulariser):
    """
    Flags k types for decomposition randomly from the N most frequent types.
    https://aclanthology.org/2024.lrec-main.1469.pdf
    """

    def __init__(self, preprocessor: Preprocessor,
                 vocab: Vocab, merges: MergeList,
                 top_N_sampling_domain: int, random_k_sampling_size: int, seed: int=0):
        super().__init__(
            preprocessor=preprocessor,
            vocab=vocab, merges=merges
        )
        self._N = top_N_sampling_domain
        self._k = random_k_sampling_size
        self._rng = npr.default_rng(seed)
        assert 0 <= self._k <= self._N <= len(self._getNonAlphabet())  # This assertion can only happen when the BPE graph is constructed.

    def _cacheSubfolder(self) -> str:
        return "randomdropbpe"

    def _selectTypesToTrim(self, type_distribution: Counter[str]) -> list[str]:
        subcounter = Counter()  # Contains only the counts for non-alphabet types (even if not part of the given counter).
        for t in self._getNonAlphabet():
            subcounter[t] = type_distribution[t]

        # Get most common N types, then sample k of them.
        most_common_types = list(map(fst, subcounter.most_common(self._N)))
        return [most_common_types[i] for i in self._rng.choice(self._N, size=self._k, replace=False)]
