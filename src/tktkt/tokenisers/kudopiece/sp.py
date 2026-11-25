from pathlib import Path
from typing import Optional

from sentencepiece import SentencePieceProcessor

from ...interfaces.tokenisers import *
from ...util.iterables import fst
from ...vocabularisers.kudopiece.sp import CacheableKudoPieceArtifacts


class KudoPieceTokeniser(TokeniserWithVocabulary):

    def __init__(self, preprocessor: Preprocessor, model_file: Path, kbest: int=1, smoothing_power: float=1,
                 vocab: Optional[Vocab]=None):
        """
        :param kbest: KudoPiece finds the k segmentations s with the highest joint token probabilities P(s)...
        :param smoothing_power: ...and samples across those k proportionally to P(s)^smoothing_power.
        :param vocab: Predefined vocabulary you want to use. If not given, it will be loaded from the same folder as the model file.
                      (This is normally not optional in TkTkT, but we make an exception for KudoPiece since people want ultra-easy access for existing tokenisers.)
        :param specials_if_no_vocab: If a vocab is not given, the special tokens to add when we load the vocab automatically.
        """
        self._k = kbest
        self._alpha = smoothing_power
        self._is_stochastic = kbest > 1 or kbest == -1

        self.core = SentencePieceProcessor()
        self.core.Init(model_file.as_posix())

        # Might be removed in the future depending on how friendly we want to be to people who refuse to works with TkTkT's Vocab.
        if vocab is None:
            # SentencePiece can add <unk>, <s>, </s>, <pad>. We auto-check for <unk> and for all or none of the others.
            vocab_path = model_file.with_suffix(".vocab")
            if not vocab_path.exists():
                raise RuntimeError("Could not auto-create Vocab. Either put the .vocab file next to the .model file, or pass a Vocab to this constructor.")

            types = list(map(fst, CacheableKudoPieceArtifacts._loadLikelihoods(vocab_path)))

            # Find the UNK
            unk = types.index("<unk>") if "<unk>" in types else None

            # Find the Specials
            from ...factories.specials import NoSpecials, LLamaSpecials

            n_specials = ("<s>" in types) + ("</s>" in types) + ("<pad>" in types)
            if n_specials == 3:
                specials = LLamaSpecials(PAD=types.index("<pad>"), BOS=types.index("<s>"), EOS=types.index("</s>"))
            elif n_specials == 0:
                specials = NoSpecials()
            else:
                raise RuntimeError("Some specials were found in the vocabulary. Please declare them explicitly by passing a Vocab to this constructor.")

            # Take the specials out of the rest of the string types.
            if unk is not None:
                types.remove("<unk>")
            if n_specials == 3:
                types.remove("<s>")
                types.remove("</s>")
                types.remove("<pad>")

            vocab = Vocab(types, specials=specials, unk=unk)
        super().__init__(preprocessor=preprocessor, vocab=vocab)

    def tokenise(self, pretoken: str) -> Tokens:
        tokens = self.core.EncodeAsPieces(pretoken, enable_sampling=self._is_stochastic, nbest_size=self._k, alpha=self._alpha)
        return tokens

    def getName(self) -> str:
        return f"KudoPiece(ℓ={self._k},α={self._alpha})"
