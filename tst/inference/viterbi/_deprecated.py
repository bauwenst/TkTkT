def compareDeprecatedUnguided():
    from transformers import RobertaTokenizer

    from tktkt.tokenisers.predictive.viterbi import UnguidedViterbi
    from tktkt.tokenisers.predictive.viterbi.instances import LeastTokenViterbi
    from tktkt.factories.preprocessors import RobertaSpaceMarker, RobertaPreprocessor

    baseline = RobertaTokenizer.from_pretrained("pdelobelle/robbert-v2-dutch-base")
    viterbi = UnguidedViterbi(baseline.get_vocab(), space_marker=RobertaSpaceMarker)
    viterbi2 = LeastTokenViterbi(RobertaPreprocessor, baseline.get_vocab(), max_step=None)
    examples = [" coronamaatregelen", " tyrannosaurus", " departementspolitiek", " acteursloopbaan",
                " gewichtheffen", " schoonheidsideaal", " softwarepakket", " gekkenwerk",
                " relatietherapie", " medialeugens", " pianosolo", " flatscreentelevisie", " boseend",
                " palmeiland", " aswoensdag", " operatiekwartier", " rekentijd"]
    for e in examples:
        print("RobBERT:", baseline.tokenize(e))
        print("Viterbi_dep:", viterbi.tokeniseWithPreprocessing(e))
        print("Viterbi_new:", viterbi2.tokeniseWithPreprocessing(e))
        print()


def compareDeprectatedProduct():
    from modest.languages.english import English_Celex

    from tktkt.tokenisers.predictive.viterbi.instances import ProductViterbi
    from tktkt.tokenisers.predictive.viterbi import RA_Product
    from tktkt.factories.preprocessors import RobertaPreprocessor

    from transformers import RobertaTokenizer
    robbert_tokenizer = RobertaTokenizer.from_pretrained("pdelobelle/robbert-v2-dutch-base")

    pre = RobertaPreprocessor
    vocab = robbert_tokenizer.get_vocab()

    tk1 = ProductViterbi(pre, vocab, max_step=None)
    tk2 = RA_Product(pre, vocab)

    for obj in English_Celex().generate():
        word = obj.word

        tokens1 = tk1.tokeniseWithPreprocessing(word)
        tokens2 = tk2.tokeniseWithPreprocessing(word)

        if tokens1 != tokens2:
            print(word)
            print("\t", tokens1)
            print("\t", tokens2)
