from collections import Counter

from .substrings import CacheableStringFrequencies, UnsupervisedVocabulariser, NamedIterable, shash


class CountCharacters(UnsupervisedVocabulariser[CacheableStringFrequencies]):
    """
    Count the frequency of a set of types as substrings in a corpus.
    """

    def _cacheSubfolder(self) -> str:
        return "counts"

    def _identifierPartial(self) -> str:
        return shash(repr(self.preprocessor))

    def _cacheType(self):
        return CacheableStringFrequencies

    def _vocabulariseFromSentences(self, sentence_iterable: NamedIterable[str]):
        return self._vocabulariseFromWords(sentence_iterable.map(lambda s: (s,1)))

    def _vocabulariseFromWords(self, word_iterable: NamedIterable[tuple[str,int]]):
        counter = Counter()
        for c in self.preprocessor.getAlphabet():
            counter[c] += 0

        for word, count in word_iterable:
            for pretoken in self.preprocessor.do(word):
                for c in pretoken:
                    counter[c] += count

        alphabet = self.preprocessor.getAlphabet()
        alphabet_complement = sorted([c for c in counter if c not in alphabet])
        return CacheableStringFrequencies(strings_with_counts=((c,counter[c]) for c in alphabet + alphabet_complement), corpus_name=word_iterable.name)
