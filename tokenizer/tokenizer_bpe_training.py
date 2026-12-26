from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=5000,
    min_frequency=2,
    special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
)


tokenizer.train(files=["cleaned_corpus.txt"], trainer=trainer)

tokenizer.save("subword_tokenizer.json")

sentence = "Agentic AI is a fascinating field that combines machine learning and decision-making."
encode = tokenizer.encode(sentence)

print("Encoded IDs:", encode.ids)
print("Encoded Tokens:", encode.tokens)
