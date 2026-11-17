from ...interfaces.tokenisers import *


class IdentityTokeniser(Tokeniser):
    """Returns pretokens as if they are tokens, without any further segmentation."""
    def tokenise(self, pretoken: str) -> Tokens:
        return [pretoken]

PreprocessorAsTokeniser = IdentityTokeniser
WordTokeniser           = IdentityTokeniser


class IdentityTokeniserWithVocab(TokeniserWithVocabulary[WithSpecials]):
    """Like the IdentityTokeniser, except if a pretoken is not in a given vocabulary, then it is mapped to UNK."""
    def __init__(self, preprocessor: Preprocessor, vocab: Vocab):
        super().__init__(preprocessor=preprocessor, vocab=vocab)
        self._has_unk = self.vocab.UNK is not None  # Acceleration

    def tokenise(self, pretoken: str) -> Tokens:
        return [pretoken] if self.hasType(pretoken) else [""] if self._has_unk is not None else []
