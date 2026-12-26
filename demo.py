import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from transformer_blocks import Block


print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

corpus = [
    "hello friends how are you",
    "the tea is very hot",
    "my name is Aarohi",
    "the roads of Delhi are busy",
    "it is raining in Mumbai",
    "the train is late again",
    "i love eating samosas and drinking tea",
    "holi is my favorite festival",
    "diwali brings lights and sweets",
    "india won the cricket match"
]

corpus = [s + " <END>" for s in corpus] # adding a special token to indicate the end of each sentence
text = "  ".join(corpus)
print(text)

words = list(set(text.split()))  #convert everything into a set to get unique words and then convert it back to a list
print(words)

vocab_size =len(words)  #get the size of the vocabulary
print("Vocabulary size:", vocab_size)

word2idx = {w: i for i, w in enumerate(words)}  #create a dictionary mapping each word to its index
print(word2idx)

idx2word = {i: w for i, w in enumerate(words)}  #create a dictionary mapping each index to its word
print(idx2word)

data = torch.tensor([word2idx[w] for w in text.split()], dtype=torch.long)  #convert the text into a tensor of indices
print(data)
print(len(data))

block_size = 6  #number of words in each block (context window or length of the input sequence)
embedding_dim = 32  #dimension of the embedding vector for each word
n_heads = 2 #number of attention heads in the multi-head attention mechanism
n_layers = 2 #number of transformer blocks in the model
lr = 1e-3  #learning rate for the optimizer
epochs = 1500  #number of training epochs


def get_batch(batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))  # 62 - 6 = 56(0-55) 16 examples(sentence sequences)
    # 16 examples (sentences sequences) [4, 12,22,34,51,....]
    # 12 (12,13,14,15,16,17)  22 (22,23,24,25,26,27)  34 (34,35,36,37,38,39)  51 (51,52,53,54,55,56) this is 3 sequences of 6 words each or block size of 6 words each
    x = torch.stack([data[i:i+block_size] for i in ix]) # 16 examples (sentences sequences) [4, 12,22,34,51,....] input sequences of 6 words each (block size of 6 words each)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # 16 examples (sentences sequences) [4, 12,22,34,51,....] target sequences of 6 words each (block size of 6 words each)
    return x, y





class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim) # to convert every word token into a 32 dimension vector

        self.position_embedding = nn.Embedding(block_size, embedding_dim) # to convert every position in the input sequence into a 32 dimension vector
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)]) # 

        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size) # 32,42

    def forward(self, idx, targets=None):
        B, T = idx.shape  #B=16, T=6
        tok_emb = self.token_embedding(idx) #16 ->6 -> 32
        
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb  # cancatinate the token embedding and position embedding sending the token embedding with  their position embedding to the transformer block
        x = self.blocks(x) # 
        x = self.ln_f(x)
        logits = self.head(x) # RAW PREDICTIONS (logits) for the next token in the sequence
        loss = None
        if targets is not None:
            B, T, C = logits.shape #B=16, T=6, C=42
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T)) 
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens): # max_new_tokens limit the number of new tokens to be generated
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] # raw predictions for the last time step
            probs = F.softmax(logits, dim=-1) # activation function to convert the raw predictions into probabilities for each word in the vocabulary
            next_idx = torch.multinomial(probs, 1) # highest probability word is selected as the next word in the sequence
            idx = torch.cat((idx, next_idx), dim=1) # concatenate the generated token with the input sequence
        return idx



model = TinyGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr) # use optimizer to update the model parameters based on the computed gradients during training

for step in range(epochs):
    xb, yb = get_batch() # get a batch of input and target sequences
    logits, loss = model(xb, yb) # compute the logits and loss for the current batch
    optimizer.zero_grad() # zero out the gradients
    loss.backward() # compute the gradients
    optimizer.step()
    if step % 300 == 0:
        print(f"Step {step}, loss={loss.item():.4f}")



context = torch.tensor([[word2idx["hello"]]], dtype=torch.long)
out = model.generate(context, max_new_tokens=15)

print("\nGenerated text:\n")
print(" ".join(idx2word[int(i)] for i in out[0]))