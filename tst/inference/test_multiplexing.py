
def test_sharedVocabulary():
    """
    Testing if the "diamond inheritance" done in the multiplexer hierarchy actually just works.
    """
    from transformers import AutoTokenizer

    from tktkt.factories.preprocessors import IdentityPreprocessor
    from tktkt.wrappers.multiplexing import StochasticTokeniserMultiplexer_SameDomains, MultiplexedPreprocessor
    from tktkt.tokenisers.huggingface.general import HuggingFaceTokeniser
    from tktkt.tokenisers.greedy.directional import L2R_Greedy

    core = AutoTokenizer.from_pretrained("roberta-base")

    tk_samedomain = StochasticTokeniserMultiplexer_SameDomains(preprocessor=MultiplexedPreprocessor(IdentityPreprocessor(), specific_preprocessors=False), subtokenisers=[
        HuggingFaceTokeniser(core),
        L2R_Greedy(preprocessor=IdentityPreprocessor(), vocab=core.get_vocab())
    ])

    for _ in range(20):
        tokens = tk_samedomain.tokeniseWithPreprocessing("expeditious")
        ids = [tk_samedomain.typeToId(t) for t in tokens]
        print(tokens)
        print(ids)
        print([tk_samedomain.idToType(i) for i in ids])
        print()


def test_differentVocabulary():
    """
    Toy example showing that two vocabularies, even when they have some overlapping types and many overlapping IDs,
    can be multiplexed by offsetting the IDs of the second, losslessly.
    """
    from tktkt.wrappers.multiplexing import StochasticTokeniserMultiplexer_DifferentDomains, MultiplexedPreprocessor
    from tktkt.tokenisers.trivial.identity import IdentityTokeniserWithVocab
    from tktkt.factories.preprocessors import TraditionalPreprocessor, IdentityPreprocessor
    from tktkt.interfaces.identifiers import Vocab, NoSpecials

    tk1 = IdentityTokeniserWithVocab(IdentityPreprocessor(), Vocab(
        ["a", "b", "c", "d"],
        specials=NoSpecials(),
        unk=4
    ))
    tk2 = IdentityTokeniserWithVocab(IdentityPreprocessor(), Vocab(
        ["a", "e", "f"],
        specials=NoSpecials(),
        unk=3
    ))
    tk = StochasticTokeniserMultiplexer_DifferentDomains(
        MultiplexedPreprocessor(
            TraditionalPreprocessor(),
            True
        ),
        [tk1, tk2]
    )

    for _ in range(10):
        tokens = tk.tokeniseWithPreprocessing("a b e &")
        ids = [tk.typeToId(t) for t in tokens]
        print(tokens)
        print(ids)
        print([tk.idToType(i) for i in ids])
        print()


if __name__ == "__main__":
    # test_sharedVocabulary()
    test_differentVocabulary()
