import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)


block_size = 256
dropout = 0.2
num_embed = 384
n_head = 6
n_layer = 6
batch_size = 64

device = "cuda" if torch.cuda.is_available() else "cpu"
# read it in to inspect it
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()


def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(''.join(chars))
print("Vocab size",vocab_size)

# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

print(encode("hii there"))
print(decode(encode("hii there")))

data = torch.tensor(encode(text), dtype=torch.long, device=device)

# Let's now split up the data into train and validation sets
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

x = train_data[:block_size]
y = train_data[1:block_size+1]
for t in range(block_size):
    context = x[:t+1]
    target = y[t]


class Head(nn.Module):
    def __init__(self, head_size=16):
        super().__init__()
        
        self.query = nn.Linear(num_embed, head_size, bias=False)
        self.key = nn.Linear(num_embed, head_size, bias=False)
        self.value = nn.Linear(num_embed, head_size, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        Q = self.query(x) # (B, T, C)
        K = self.key(x) # (B, T, C)
        V = self.value(x) # (B, T, C)

        # attention score
        wei  = Q @ K.mT *C **-0.5 # .mt transpose the last two dimensions ## (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = self.dropout(F.softmax(wei, dim=-1)) @ V
        return wei
    
class MultiHeaded(nn.Module):
    def __init__(self, head_size, num_head):
        super().__init__()
        self.multiheaded = nn.ModuleList([Head(head_size) for _ in range(num_head)])
        self.proj = nn.Linear(num_embed, num_embed)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = torch.cat([head(x) for head in self.multiheaded], dim=-1)
        x = self.dropout(self.proj(x))

        return x
    

class FeedFoward(nn.Module):
    def __init__(self, n_embed):
        super().__init__()

        self.sequence = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout()
        )

    def forward(self, x):
        return self.sequence(x)
    

class Block(nn.Module):
    def __init__(self, n_embed, n_head):
        super().__init__()

        head_size = n_embed // n_head
        self.mla = MultiHeaded(n_head, head_size)
        self.ff = FeedFoward(n_embed)
        self.ln1 = nn.LayerNorm(num_embed)
        self.ln2 = nn.LayerNorm(num_embed)

    def forward(self, x):
        
        x = x + self.mla(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):

    def __init__(self, n_head):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding = nn.Embedding(vocab_size, num_embed)
        self.position_embedding = nn.Embedding(block_size, num_embed)


        self.blocks = nn.Sequential(*[Block(num_embed, n_head=n_head) for _ in range(n_layer)])

        # self.sa_heads = MultiHeaded(4, num_embed//4)
        # self.ff = FeedFoward(num_embed)
        self.linear = nn.Linear(num_embed, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B,T) tensor of integers
        B, T = idx.shape

        token_embd = self.token_embedding(idx)
        positional_embd = self.position_embedding(torch.arange(T))

        x = token_embd + positional_embd
        x = self.blocks(x)
        # x = self.ff(x)
        logits = self.linear(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
      
      for i in range(max_new_tokens):
        logits, loss = self(idx[:,-block_size:])
        logits = logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1) 
        idx = torch.cat((idx ,idx_next), dim=-1)

      return idx




m = BigramLanguageModel(n_head=n_head).to(device)

optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

print("Starting the training.....")
m.train()
for steps in range(3000): # increase number of steps for good results...

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print("Loss items",loss.item())

m.eval()
with torch.no_grad():
    xv , yv = get_batch("valid")
    logits, valid_loss = m(xv, yv)
print(f"Valid loss {valid_loss}")

# inference =
prompt = "What, art thou waking?"
idx = torch.tensor(encode(prompt)).unsqueeze(0).to(device)
print(idx)
with torch.no_grad():
    response = decode(m.generate(idx = idx, max_new_tokens=500)[0].tolist())
print("Prompt:", prompt)
print("idx:", idx)
print("Response:", response)
