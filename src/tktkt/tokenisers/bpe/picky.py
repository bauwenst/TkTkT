from pickybpe.segmentation import Token, PickyBPESegmenter as _PickyBPETokeniserBackend

from ...interfaces.tokenisers import *
from ...vocabularisers.bpe.picky import *
from ...util.iterables import sunion

__all__ = ["PickyBPEVocabulariser", "PickyBPE", "PickyBPEArtifacts"]


class PickyBPE(TokeniserWithVocabulary[WithSpecials]):

    def __init__(self, preprocessor: Preprocessor, present_vocab: Vocab[WithSpecials], events: list[Event]):
        super().__init__(preprocessor=preprocessor, vocab=present_vocab)

        # Convert to more complex internal data structures.
        # - Step 1: Construct token objects.
        # -- The PickyBPE tokeniser internally also needs some tokens that used to exist but no longer do, to participate
        #    in early events. Luckily, the fact that they are needed for events means we can deduce them from the events.
        all_types = set(present_vocab) | sunion(set(e.tokens) for e in events) | {"".join(e.tokens) for e in events}
        verbose_vocab = {t: Token(id=i, str=t, present=t in present_vocab) for i,t in enumerate(all_types)}  # All the other fields are not relevant for the segmenter; e.g., 'left' and 'right' are not needed for merging due to having the merge map, and for splitting we have the SplitResults.
        merge_map, split_map, splits = CacheablePickyBPEArtifacts._eventsToDataStructures(verbose_vocab, events)

        # - Step 2: To recover whether a token is present or not, it should have been split and not merged again.
        merge_map_concatenated = {verbose_vocab[left.str+right.str]: ids for (left,right), ids in merge_map.items()}
        for token in verbose_vocab.values():
            if token in split_map:
                if token not in merge_map_concatenated or max(split_map[token]) > max(merge_map_concatenated[token]):
                    token.present = False

        # Initialise internals
        self._backend = _PickyBPETokeniserBackend(
            str2token=verbose_vocab,
            id2token=None,
            id2int=None,
            int2id=None,

            merge_map=merge_map,
            split_map=split_map,
            splits=splits,

            events=None
        )

    def tokenise(self, pretoken: str) -> Tokens:
        token_objects = self._backend._encode_word_by_events(pretoken)
        return [obj.str for obj in token_objects]
