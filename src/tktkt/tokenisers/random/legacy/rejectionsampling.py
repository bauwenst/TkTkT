"""
Legacy regularisers based on generating a segmentation randomly and then rejecting it if it's invalid. Superseded by GRaMPa.
"""
from math import prod
import numpy.random as npr

from ....interfaces.tokenisers import *
from ....interfaces.identifiers import SubwordCollection
from ....util.strings import bitstringToTokens, indicesToTokens


class RandomVocabSegmentation_RejectionSampling_BiasedBernoulli(TokeniserWithVocabulary):
    """
    Splits the given string at random positions and checks if all resulting tokens are in the given vocab.
    Retries until the answer is yes.
    Biased towards not segmenting because otherwise you mostly get small-token segmentations.
    """

    def __init__(self, preprocessor: Preprocessor, vocab: Vocab):
        super().__init__(preprocessor=preprocessor, vocab=vocab)
        self.rng = npr.default_rng(0)

    def tokenise(self, pretoken: str) -> Tokens:
        return rejectionSamplingBiased(pretoken, self.vocab, self.rng)


def rejectionSampling(text: str, vocab: SubwordCollection, rng: npr.Generator):
    """
    Sample random segmentations until one is valid.

    This may require needle-in-a-haystack luck, and is subject to adversarial attacks (e.g. words with typos have fewer
    valid segmentations). A fully randomised string will take impossibly long to segment.
    """
    n_positions = len(text)-1
    n_segmentations = 2**n_positions
    while True:
        segmentation_index = rng.integers(n_segmentations)
        bitmap = bin(segmentation_index)[2:].zfill(n_positions)
        segmentation = bitstringToTokens(text, bitmap)
        if all(token in vocab for token in segmentation):
            return segmentation


def rejectionSamplingBiased(text: str, vocab: SubwordCollection, rng: npr.Generator,
                            backoff_probabilities: list[int]=[0.05, 0.1, 0.25], max_tries: int=5_000) -> list[str]:
    """
    Sample random segmentations until one is valid, where single-character tokens are disincentivised by having split
    positions be less likely than non-split positions.

    This may require even more needle-in-a-haystack luck.

    :param backoff_probabilities: Probabilities to use in order for max_tries each, until finding a segmentation that
                                  is admissible under the voabulary.
                                  Expect p = 0.005 to cost about 50k tries at most, and p = 0.01 about 10k.
                                  Every loop of 1000 tries is about 2 ms.
                                  We want to keep tokenisers to at least 200 tkz/s, which is 0.005 s/tkz = 5 ms/tkz.
    """
    n_positions = len(text)-1

    tries = 0
    for p in backoff_probabilities:
        tries += 1  # Technically adds too much, but you have to add 1 to get the while loop to be re-entered.
        while tries % max_tries != 0:
            indices = rng.binomial(n=1, p=p, size=n_positions).nonzero()[0].tolist()
            segmentation = indicesToTokens(text, [0] + indices)
            if all(token in vocab for token in segmentation):
                # print(tries)
                return segmentation
            tries += 1

    return list(text)


from ..graph import GraphTokeniser, ForwardSegmentationGraph, SegmentationGraph
class RandomVocabSegmentation_RejectionSampling_UniformGraph(GraphTokeniser):
    """
    Samples all segmentations with equal probability (i.e. uniformly) from the graph of all valid segmentations. Hence,
    the "needle-in-a-haystack" phenomenon does not happen here.

    First, a segmentation is sampled by sampling arcs from left to right in the graph, with each arc being equally likely.
    Then, depending on how likely that sample was, it is more or less likely to be rejected, in which case we retry. This
    way, the probability of emitting each segmentation is equal, even though the graph itself prefers some over others.

    This approach was described by Cognetta e.a. (2024) in https://aclanthology.org/2024.emnlp-main.600/.
    Its drawbacks were outlined by Bauwens e.a. (2025) in https://aclanthology.org/2025.acl-long.1180/.
    """

    def generateGraph(self, pretoken: str) -> SegmentationGraph:
        forepointers = [[] for _ in range(len(pretoken)+1)]
        for i in range(len(pretoken), 0, -1):  # Starts at index n, ends at index 1.
            for j in range(i-1, -1, -1):  # Last index is 0.
                token = pretoken[j:i]
                if self.hasType(token):  # To get from BEFORE character i to BEFORE character j, you do include j and don't include i.
                    forepointers[j].append(i)

        scores = [[1]*len(pointers) for pointers in forepointers]
        # out_degree = [len(b) for b in forepointers]
        # probabilities = [ [1/out_degree[node]]*out_degree[node] if out_degree[node] else []  # 1/d_o(n) for each backpointer.
        #                  for node in range(len(pretoken)) ]
        return ForwardSegmentationGraph(pointers=forepointers, scores=scores, precompute=True)  # Rejection sampling => precompute all probabilities.

    def tokenise(self, pretoken: str) -> Tokens:
        # Generate the graph first.
        graph = self.generateGraph(pretoken)

        # Rejection sampling:
        #   - Determine epsilon, i.e. the probability of the possibly non-existent path that does all possible samplings (it visits all nodes where probability could be added to the final product).
        eps = 1/prod(  len(ps) or 1  for ps in graph.pointers)  # TODO: You can get a better estimate with 1/graph.maximalDenominatorProduct() but it costs O(n²) instead of O(n). This is justifiable if you get more than O(n) rejections.

        #   - Generate valid paths and retry based on eps and its probability.
        # print(pretoken, eps)
        while True:
            indices, p = graph.samplePathAndProb(self.rng)
            if self.rng.random() < eps/p:  # Probability of being emitted is P(generate)*P(accept) = p*eps/p = eps. To verify the direction of "<", note that when P(accept) = eps/p = 1, you must always accept the path, and indeed, rand() is always lower than 1.
                return indicesToTokens(pretoken, starts_of_tokens=indices)
