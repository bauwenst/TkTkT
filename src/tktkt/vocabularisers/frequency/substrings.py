from collections import Counter

from ...interfaces.vocabularisers import T_CacheableArtifact
from ...interfaces import Artifacts
from ...interfaces.vocabularisers import *
from ...util.strings import shash, substrings
from ._artifacts import CacheableStringFrequencies


class CountSubstrings(UnsupervisedVocabulariser[CacheableStringFrequencies]):
    """
    Count the frequency of a set of types as substrings in a corpus.

    Note: If you want to count specifically how many of each type a given TOKENISER produces as TOKENS, you need a
    UnigramDistribution observer.
    """

    def __init__(self, artifacts: Artifacts):
        super().__init__(preprocessor=artifacts.preprocessorEffective())
        self._vocabulary = artifacts.getVocabulary()

    def _cacheSubfolder(self) -> str:
        return "counts"

    def _identifierPartial(self) -> str:
        return shash(repr(self.preprocessor)) + "_" + self._vocabulary.fingerprint()

    def _cacheType(self):
        return CacheableStringFrequencies

    def _vocabulariseFromSentences(self, sentence_iterable: NamedIterable[str]) -> T_CacheableArtifact:
        return self._vocabulariseFromWords(sentence_iterable.map(lambda s: (s,1)))

    def _vocabulariseFromWords(self, word_iterable: NamedIterable[tuple[str,int]]) -> T_CacheableArtifact:
        counter = Counter()
        for typ in self._vocabulary:
            counter[typ] = 0

        for word, count in word_iterable:
            for pretoken in self.preprocessor.do(word):
                for substring in substrings(pretoken):  # More efficient than "for typ in vocab: if typ in word: ..."
                    if substring in self._vocabulary:
                        counter[substring] += count

        return CacheableStringFrequencies(( (t,counter[t]) for t in self._vocabulary ), word_iterable.name)
