from ...interfaces.tokenisers import *


class LookupTokeniser(Tokeniser):
    """
    Stores a precomputed mapping from strings to tokens.
    """

    def __init__(self, preprocessor: Preprocessor, lookup: dict[str,Tokens], do_unk: bool=True):
        super().__init__(preprocessor=preprocessor)
        self._lookup = lookup
        self._do_unk = do_unk

    def tokenise(self, pretoken: str) -> Tokens:
        return self._lookup.get(pretoken, [""] if self._do_unk else [pretoken])
