from transformers import AutoTokenizer

from tktkt.tokenisers.linguistic.dele.training import DelTrainer
from tktkt.tokenisers.linguistic.dele.native import EnglishDerivator
from tktkt.tokenisers.huggingface.general import HuggingFaceTokeniser

bert_tkz = HuggingFaceTokeniser(AutoTokenizer.from_pretrained("bert-base-uncased"))

trainer = DelTrainer(EnglishDerivator, bert_tkz)
trainer.train_coarse(length_limit=4)
