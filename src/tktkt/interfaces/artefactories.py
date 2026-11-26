from typing import TypeVar, Generic, Union, Optional, Callable, Iterable
from typing_extensions import Self
from abc import ABC, abstractmethod
from pathlib import Path

from .identifiers import WithSpecials, NoSpecials, UnidentifiedVocab, Vocab
from .preprocessors import Preprocessor
from .tokenisers import Tokeniser
from ..util.types import Comparable
from ..util.interfaces import Cacheable


T = TypeVar("T", bound=Tokeniser)

class TokeniserFactory(ABC, Generic[T]):
    """
    Object that knows how to read a specific Tokeniser's Artefacts so that the user doesn't have to, and knows about
    default parameter values.

    The constructor likely has three parameters: the past (Preprocessor), the present (Artefacts), and the future (UnkedSpecials).
    """

    @abstractmethod
    def buildTokeniser(self) -> T:
        pass


_DEFAULT_VOCAB_FILENAME = "vocab.txt"

class Artefacts(ABC):  # Spelling note: in basically every language, a human product of creation is an artEfact. Only in US English is it "artI                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              fact"
    """
    Loads a specific instance of vocabularisation results stored on disk somewhere (usually remotely).

      - Vocabularisers represent an algorithm, e.g. BPE.

      - Artefacts represent a file format, e.g. the Sennrich format, and the result of running an algorithm, e.g. the BPE vocab and merges.
        "Result" can mean two things:
            - Any result, even at runtime (CacheableArtefacts);
            - The result of ONE SPECIFIC run in the past, like applying BPE with |V| = 32k to SlimPajama's first 3M examples;
              For such Artefacts, part of the training code has to be re-declared since the specific training script
              is not accessible. Thus, caching is not available for these Artefacts.

      - TokeniserFactories, lastly, are objects that abstract over the constructor of a Tokeniser, often using Artefacts in the
        process, but with customisable parameters. A factory usually has three arguments: a Preprocessor (for what happens before
        tokenisation), Artefacts (for what happens during tokenisation), and Specials (for what happens after tokenisation).
    """

    # Implementational note:
    #
    # For a long time, Artefacts used to be a Generic[WithSpecials]. Although it was nice to deliver everything needed to
    # construct the preprocessor and the vocabulary as one object, it did not really make sense to wrap the Specials in
    # an Artefacts object (passed to it in the constructor) to then just have those Specials be wrapped in the Vocab
    # object that could be asked of it -- both because a "wrapper for Specials" already existed (Vocab) and because it
    # required all implementations of Artefacts to adhere to the standard that self._specials would be given to Vocab.
    #
    # At that time, the return value of running a Vocabulariser was a Path to its computational results on disk. This also
    # put Artefacts in a weird spot, because if the Vocabulariser knew how to store its computations, then it should also
    # have the knowledge to load them, and so it effectively became a computer AND a serialiser/deserialiser whereas the
    # Artefacts didn't even know how to load/store itself. When that return type changed to an Artefacts object rather
    # than Path, not only was load/store responsibility given to Artefacts instead, but it also became clear that Specials
    # couldn't possibly be counted as the result of a Vocabulariser's computations: both because conceptually it makes no
    # sense (the Vocabulariser has nothing to do with the choice of Specials), and also because it created a big mess of
    # generics in Vocabulariser (parent class Vocabulariser(Generic[T_Artefacts, WithSpecials]) with every single method
    # looking like method(self, ..., specials: WithSpecials) -> T_Artefacts, and then subclasses like
    # BPEVocabulariser(Vocabulariser[BPEArtefacts[WithSpecials]], WithSpecials) where the second WithSpecials would link the
    # WithSpecials in the method arguments to the WithSpecials in the method output).
    #
    # Hence, Artefacts lost its generic-ness, and the Specials just became a method argument on Artefacts itself for the
    # moment a Vocab to wrap those Specials is actually required. The only effect for users is that anywhere you would use
    # Artefacts (namely, in a Factory, since it constructs a Vocab without the user's control), you now also need the
    # Specials you would've given to their constructor originally (which didn't even work properly to induce the generic type).

    def __init__(self):
        self._vocab_cache: Vocab = None

    def getVocabulary(self,
        specials: WithSpecials=NoSpecials(),
        unk: Optional[int]=None,
        type_sorting_key: Callable[[str], Comparable]=None
    ) -> Vocab[WithSpecials]:
        """
        Combines the Vocabulariser-specific knowledge of ._getVocabulary() with the abilities to choose
            1. the order of the remaining types;
            2. which specials to add to them.
        """
        if self._vocab_cache is None or (self._vocab_cache.specials != specials or self._vocab_cache.UNK != unk):
            removed_types = self._bakedSpecials()
            iterator = filter(lambda t: t not in removed_types, self._getVocabulary())
            if type_sorting_key is not None:
                iterator = sorted(iterator, key=type_sorting_key)
            self._vocab_cache = Vocab(iterator, specials=specials, unk=unk)
        return self._vocab_cache

    @abstractmethod
    def _getVocabulary(self) -> UnidentifiedVocab:
        """Constructs the vocabulary. The result is cached in this object so that it can be quickly recalled if needed again."""
        pass

    @abstractmethod
    def _bakedSpecials(self) -> set[str]:
        """
        Declares the specials that were baked into this vocabulary by accident.
        Since specials should be given at construction, these types should be removed before assigning any IDs.
        """
        pass

    @abstractmethod
    def preprocessorEffective(self) -> Preprocessor:
        """
        The preprocessor that creates pretokens that can be tokenised into tokens of this vocabulary.

        If the vocabulariser had no built-in preprocessor, then this matches the preprocessor used during vocabularisation.
        This is e.g. not the case for packages like SentencePiece where spaces are converted into underscores after the
        TkTkT preprocessor has finished its work.
        """
        pass

    @abstractmethod
    def preprocessorNative(self) -> Preprocessor:
        """
        The preprocessor that creates pretokens usable by the software package that vocabularised this vocabulary and,
        if applicable, can be used for inference with (only) that software package.
        """
        pass


class CacheableArtefacts(Artefacts, Cacheable):
    """
    Artefacts constructed in the same runtime as they are loaded.

    The implication is that
        1. all the objects used to construct these Artefacts (e.g. Vocabulariser, Preprocessor, ...) all still exist
           in the runtime, and do not have to be defined by this object, nor serialised (the Python script is that
           serialised form, really). This is in contrast to a non-cacheable Artefacts object, which has to define its preprocessor by overriding.
        2. the artifact objects don't come from disk, which means subclasses of this class will implement persistence methods,
           and, as a consequence, their computation is cacheable.
    """
    def __init__(self):
        super().__init__()
        self._preprocessor_effective: Optional[Preprocessor] = None
        self._preprocessor_native:    Optional[Preprocessor] = None

    def _bakedSpecials(self) -> set[str]:  # TkTkT-native vocabularisers make sure to never bake specials into our vocabularies.
        return set()

    def setPreprocessors(self, effective: Preprocessor, native: Optional[Preprocessor]=None):
        self._preprocessor_effective = effective
        self._preprocessor_native    = native or effective

    def preprocessorNative(self) -> Preprocessor:
        assert self._preprocessor_native is not None
        return self._preprocessor_native

    def preprocessorEffective(self) -> Preprocessor:
        assert self._preprocessor_effective is not None
        return self._preprocessor_effective


class CacheableArtefactsWithVocabulary(CacheableArtefacts):
    """
    Cacheable artifacts with a simple vocabulary txt.
    """

    def __init__(self, types: Iterable[str]):
        super().__init__()
        self._types = list(types)

    def _getVocabulary(self) -> UnidentifiedVocab:
        return self._types

    def store(self, cache_path: Path):
        self._storeTypes(cache_path, self._types)

    @classmethod
    def load(cls, cache_path: Path) -> Self:
        return cls(types=cls._loadTypes(cache_path))

    @classmethod
    def exists(cls, cache_path: Path) -> bool:
        return cls._existsTypes(cache_path)

    # Auxiliary methods for saving vocabularies as a simple txt.

    @classmethod
    def _storeTypes(cls, cache_path: Path, types: Union[dict[str,int], Iterable[str]], stem: str=None):
        if isinstance(types, dict):
            types = sorted(types.keys(), key=types.get)

        # We use two obsolete ASCII control characters, namely byte 5 and byte 6, to encode \r\n, which are control characters that may actually be used below.
        LF = chr(5)
        CR = chr(6)
        with open(cache_path / (_DEFAULT_VOCAB_FILENAME if not stem else stem + ".txt"), "w", encoding="utf-8") as handle:
            for t in types:
                t = t.replace("\n", LF).replace("\r", CR)
                handle.write(f"{t}\n")

    @classmethod
    def _loadTypes(cls, cache_path: Path, stem: str=None) -> list[str]:
        LF = chr(5)
        CR = chr(6)
        with open(cache_path / (_DEFAULT_VOCAB_FILENAME if not stem else stem + ".txt"), "r", encoding="utf-8") as handle:
            return [line.rstrip("\r\n").replace(LF, "\n").replace(CR, "\r") for line in handle.readlines() if line.rstrip("\r\n")]

    @classmethod
    def _existsTypes(cls, cache_path: Path, stem: str=None) -> bool:
        return (cache_path / (_DEFAULT_VOCAB_FILENAME if not stem else stem + ".txt")).is_file()
