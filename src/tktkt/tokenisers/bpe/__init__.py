# from .base import ClassicBPE
# from .vocabularisation import BPEVocabulariser, BpeTrainerImplementation, BPEArtefacts
# from .knockout import BPEKnockout, ReBPE, BPEKnockoutVocabulariser
# from .picky import PickyBPE, PickyBPEVocabulariser
# from .decomposing import TrimmedBPE, TrimmedBPEVocabulariser
# from .scaffold import ScaffoldBPE, ScaffoldBPEVocabulariser
#
# # Experimental
# from .dropout import BPEDropout, BPEBreakdown, BPEDropoutNonGeometric
# from .ensure import EnsuredBPE
# from .guided import GuidedBPEDropout
# from .shuffle import ShuffledBPE
# from .truncated import TruncatedBPE

###
# Although a nice way to gather tokeniser classes in one file, it is not wise to do the above if we expect people to
# use TkTkT in 3rd-party packages which will then get a submodule in TkTkT.
#
# For example, bpe_knockout.model.vocabulariser wants to import CacheableBPEArtefacts from tktkt.vocabularisers.bpe.vanilla
# which should work because the latter has nothing to do with bpe_knockout. Yet, we ALSO want to have a submodule
# tktkt.vocabularisers.bpe.knockout which imports from bpe_knockout.model.vocabulariser. With the above imports uncommented,
# you will break e.g. all imports from bpe_knockout, because importing from tktkt.vocabularisers.bpe.something first runs all
# the imports in tktkt.vocabularisers.bpe, which you did not ask for. This part of Python sucks.
# You expect:
#     bpe_knockout.model.vocabulariser -> tktkt.vocabularisers.bpe.vanilla
# but what happens is
#     bpe_knockout.model.vocabulariser -> tktkt.vocabularisers.bpe -> tktkt.vocabularisers.bpe.knockout -> bpe_knockout.model.vocabulariser
# which is a cycle.
#
# In other words, you cannot have an overarching __init__ when one of its parts imports from an external dependency that
# imports from one of its other parts. Here: .knockout imports from bpe_knockout, which imports from .vanilla.