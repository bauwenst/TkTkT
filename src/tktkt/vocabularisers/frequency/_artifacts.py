from typing import Iterator, Iterable, Self
from pathlib import Path
from abc import abstractmethod

import shutil

from ...interfaces import Artefacts, CacheableArtefacts
from ...interfaces.vocabularisers import UnidentifiedVocab


_NAME_CORPUS = "name.txt"


class StringFrequencies(Artefacts):
    @abstractmethod
    def getFrequencies(self) -> Iterable[tuple[str,int]]:
        pass

    @abstractmethod
    def getCorpusName(self) -> str:
        pass


# Lightweight StringFrequencies artifacts: loaded in memory.
class CacheableStringFrequencies(CacheableArtefacts, StringFrequencies):

    _NAME_COUNTS = "strings.tsv"

    def __init__(self, strings_with_counts: Iterable[tuple[str,int]], corpus_name: str):
        super().__init__()
        self._strings_with_counts = list(strings_with_counts)
        self._corpus_name = corpus_name

    def _getVocabulary(self) -> UnidentifiedVocab:
        for word, _ in self._strings_with_counts:
            yield word

    def getFrequencies(self) -> Iterable[tuple[str,int]]:
        return self._strings_with_counts

    def getCorpusName(self) -> str:
        return self._corpus_name

    def store(self, cache_path: Path):
        CacheableWordFrequencyList._writeTsv(cache_path / self._NAME_COUNTS, self._strings_with_counts)
        with open(cache_path / _NAME_CORPUS, "w", encoding="utf-8") as handle:
            handle.write(self._corpus_name + "\n")

    @classmethod
    def load(cls, cache_path: Path) -> Self:
        counts = CacheableWordFrequencyList._readTsv(cache_path / cls._NAME_COUNTS)
        with open(cache_path / _NAME_CORPUS, "r", encoding="utf-8") as handle:
            name = handle.readline().rstrip()
        return CacheableStringFrequencies(counts, name)

    @classmethod
    def exists(cls, cache_path: Path) -> bool:
        return (cache_path / cls._NAME_COUNTS).exists()


# Heavyweight StringFrequencies artifacts: must stay on disk.
class CacheableWordFrequencyList(CacheableArtefacts, StringFrequencies):

    _NAME_COUNTS = "words.tsv"

    def __init__(self, final_tsv_path: Path, corpus_name: str):  # We save the corpus name only because the result is itself a kind of "corpus". We don't do this for tokenisers.
        super().__init__()
        self._path = final_tsv_path
        self._name = corpus_name

    def _getVocabulary(self) -> UnidentifiedVocab:
        for word, _ in self._readTsv(self._path):
            yield word

    def getFrequencies(self) -> Iterable[tuple[str,int]]:
        yield from self._readTsv(self._path)

    def getCorpusName(self) -> str:
        return self._name

    ####################################################################################################################

    def store(self, cache_path: Path):
        expected_path = cache_path / self._NAME_COUNTS
        if self._path != expected_path:
            shutil.copy(self._path, expected_path)  # Or something like _writeTsv(expected, _readTsv(path)) or just move (because the file can be quite big). Moving is allowed because this class is not supposed to be instantiated by a client script, and thus the only time when the path is specified is when it has just been filled by the Vocabulariser.
        with open(cache_path / _NAME_CORPUS, "w", encoding="utf-8") as handle:
            handle.write(self._name + "\n")

    @classmethod
    def load(cls, cache_path: Path) -> Self:
        with open(cache_path / _NAME_CORPUS, "r", encoding="utf-8") as handle:
            name = handle.readline().rstrip()
        return CacheableWordFrequencyList(cache_path / cls._NAME_COUNTS, name)

    @classmethod
    def exists(cls, cache_path: Path) -> bool:
        return (cache_path / cls._NAME_COUNTS).exists()

    ####################################################################################################################

    @classmethod
    def _writeTsv(cls, path: Path, items: Iterable[tuple[str, int]], sort: bool = False):
        NUL = chr(0)
        with open(path, "w", encoding="utf-8") as handle:
            for k, v in (items if not sort else sorted(items, key=lambda t: (-t[1], t[0]))):
                k = k.replace("\t", NUL).replace("\r", NUL).replace("\n", NUL)
                handle.write(f"{k}\t{v}\n")

    @classmethod
    def _readTsv(cls, path: Path) -> Iterator[tuple[str, int]]:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.rstrip("\r\n")
                word, count = line.split("\t")
                yield word, int(count)
