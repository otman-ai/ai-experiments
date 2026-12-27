import torch
import torch.nn as nn
from torch.nn import functional as F
from config import Config


class Head(nn.Module):
    def __init__(self, config=Config, head_size=16):
        super().__init__()
        
        self.query = nn.Linear(config.num_embed, head_size, bias=False)
        self.key = nn.Linear(config.num_embed, head_size, bias=False)
        self.value = nn.Linear(config.num_embed, head_size, bias=False)

        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))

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
    def __init__(self, head_size, config=Config):
        super().__init__()
        self.multiheaded = nn.ModuleList([Head(config=config, head_size=head_size) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.num_embed, config.num_embed)
        self.dropout = nn.Dropout(config.dropout)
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
    def __init__(self, confg=Config):
        super().__init__()

        head_size = confg.num_embed // confg.n_head
        self.mla = MultiHeaded(config=confg, head_size=head_size)
        self.ff = FeedFoward(confg.num_embed )
        self.ln1 = nn.LayerNorm(confg.num_embed )
        self.ln2 = nn.LayerNorm(confg.num_embed )

    def forward(self, x):
        
        x = x + self.mla(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size, config = Config):
        super().__init__()
        self.config = config
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding = nn.Embedding(vocab_size, config.num_embed)
        self.position_embedding = nn.Embedding(config.block_size, config.num_embed)


        self.blocks = nn.Sequential(*[Block(confg=config) for _ in range(config.n_layer)])

        # self.sa_heads = MultiHeaded(4, num_embed//4)
        # self.ff = FeedFoward(num_embed)
        self.linear = nn.Linear(config.num_embed, vocab_size)

    def get_device(self):
        return next(self.parameters()).device
    
    def forward(self, idx, targets=None):
        # idx and targets are both (B,T) tensor of integers
        B, T = idx.shape

        token_embd = self.token_embedding(idx)
        positional_embd = self.position_embedding(torch.arange(T).to(self.get_device()))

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
        logits, loss = self(idx[:,-self.config.block_size:])
        logits = logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1) 
        idx = torch.cat((idx ,idx_next), dim=-1)

      return idx
