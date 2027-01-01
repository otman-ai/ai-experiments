import torch
import torch.nn as nn
from torch.nn import functional as F
from config import Config
import math



def sigmoid(x):
    """Sigmoid activation function"""
    return x / (1 + torch.exp(-x))

def swilu(x):
    """SiLu: Sigmoid Linear Unit"""
    return x * sigmoid(x)

def gelu(x):
    """
    GELU when approximate is tanh
    GELU(x)=0.5∗x∗(1+Tanh(2/π ∗(x+0.044715∗x 3)))"""
    return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2 / torch.pi)) *(x + 0.044715 * x.pow(3))))

class SwiGLUFeedForward(nn.Module):
    
    def __init__(self, num_embed: int, hidden_dim: int):
        super().__init__()
        ## hidden dim should be 4 x num_embed
        self.w_gate = nn.Linear(num_embed, hidden_dim, bias=False)
        self.w_up = nn.Linear(num_embed, hidden_dim, bias=False) 
        self.w_down = nn.Linear(hidden_dim, num_embed, bias=False)

    def forward(self, x):
        swilu_out  = swilu(self.w_gate(x))
        up_out = self.w_up(x)
        return self.w_down(swilu_out * up_out)
    

class RMSNorm(nn.Module):
    """Root Mean Square Normalization"""

    def __init__(self, num_embed, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scaler = nn.Parameter(torch.ones(num_embed))

    def forward(self, x):
        rms =  torch.sqrt(self.eps + (x.pow(2).mean(dim=-1, keepdim=True))) 
        x = (x / rms) * self.scaler
        return x


class Head(nn.Module):
    def __init__(self, config=Config, base=10000):
        super().__init__()

        self.config = config
        self.head_dim = self.config.num_embed // self.config.n_head
        assert self.head_dim % 2 == 0, "num_embed // n_head must be divisible by 2"
        self.query = nn.Linear(config.num_embed, self.head_dim, bias=False)
        self.key = nn.Linear(config.num_embed, self.head_dim, bias=False)
        self.value = nn.Linear(config.num_embed, self.head_dim, bias=False)

        self.dropout = nn.Dropout(config.dropout)

        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.register_buffer("inv_freq",  1.0 / (
            base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        ))

    def apply_rope(self, x):
        # x shape: [batch, num_heads, seq_len, head_dim]
        B, T, C = x.shape
        positions = torch.arange(T, device=x.device)

        angles = torch.outer(positions, self.inv_freq)  # [T, head_dim //2]

        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)

        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        rotated_x1 = x1 * cos - x2 * sin
        rotated_x2 = x1 * sin + x2 * cos

        return torch.stack((rotated_x1, rotated_x2), dim=-1).flatten(-2)
    
    def forward(self, x):
        B, T, C = x.shape
        Q = self.query(x) # (B, T, C) # C : num embeddings
        K = self.key(x) # (B, T, C)
        V = self.value(x) # (B, T, C)

        if self.config.rope:
            Q = self.apply_rope(Q)
            K = self.apply_rope(K)
        # attention score
        wei  = Q @ K.mT * Q.size(-1) **-0.5 # .mt transpose the last two dimensions ## (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = self.dropout(F.softmax(wei, dim=-1)) @ V
        return wei
    
class MultiHeaded(nn.Module):
    def __init__(self, config=Config):
        super().__init__()
        self.multiheaded = nn.ModuleList([Head(config=config) 
                                          for _ in range(config.n_head)])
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
    def __init__(self, config=Config):
        super().__init__()

        # if num_kv_heads == numq_heads it is auto MLH
        if config.num_kv_heads != config.num_q_heads:
            self.attention = GroupedQueryAttention(config=config) 
        else:
            self.attention = MultiHeaded(config=config)
        self.ff = FeedFoward(config.num_embed )
        self.ln1 = nn.LayerNorm(config.num_embed )
        self.ln2 = nn.LayerNorm(config.num_embed )

    def forward(self, x):
        
        x = x + self.attention(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class GroupedQueryAttention(nn.Module):
    
    def __init__(self, config=Config, base=10000):
        super().__init__()

        self.config = config

        self.head_dim = self.config.num_embed // self.config.num_q_heads
        
        assert self.head_dim % 2 == 0, "num_embed // n_head must be divisible by 2"
        assert self.config.num_q_heads % self.config.num_kv_heads== 0, "num_q_heads must be divisible by num_kv_headss"
        
        self.g = self.config.num_q_heads // self.config.num_kv_heads
        self.query = nn.Linear(config.num_embed, self.config.num_q_heads * self.head_dim, bias=False)
        self.key = nn.Linear(config.num_embed, self.config.num_kv_heads * self.head_dim, bias=False)
        self.value = nn.Linear(config.num_embed, self.config.num_kv_heads * self.head_dim, bias=False)

        self.dropout = nn.Dropout(config.dropout)

        self.register_buffer("tril", torch.tril(torch.ones(config.block_size, config.block_size)))
        self.register_buffer("inv_freq",  1.0 / (
            base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        ))

        self.out_proj = nn.Linear(self.config.num_embed, self.config.num_embed)
    
    
    def apply_rope(self, x):
        # x shape: (B, num_kv_heads,T, head_dim)
        B, C, T, head_dim = x.shape
        positions = torch.arange(T, device=x.device)

        angles = torch.outer(positions, self.inv_freq)  # [T, head_dim //2]

        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)

        x1 = x[..., 0::2] #x[..., 0::2]
        x2 = x[..., 1::2] #x[..., 1::2]
        rotated_x1 = x1 * cos - x2 * sin
        rotated_x2 = x1 * sin + x2 * cos

        return torch.stack((rotated_x1, rotated_x2), dim=-1).flatten(-2)
    
    def forward(self, x):
        B, T, C = x.shape
        Q = self.query(x).view(B, T, self.config.num_q_heads, self.head_dim).transpose(1, 2) # (B, T, C) # C : num_q_heads * head_dim -> (B,T,num_q_heads, head_dim) -> (B, num_q_heads, T, head_dim)
        K = self.key(x).view(B, T, self.config.num_kv_heads, self.head_dim).transpose(1, 2)  # (B, T, C) # C : num_kv_heads * head_dim -> (B,T,num_kv_heads, head_dim) -> (B, num_kv_heads, T,head_dim)
        V = self.value(x).view(B, T, self.config.num_kv_heads, self.head_dim).transpose(1, 2)  # (B, T, C) # C : num_kv_heads * head_dim -> (B,T,num_kv_heads, head_dim) -> (B, num_kv_heads,T, head_dim)
        
        # # to match the Q dims
        K_expanedd = K.repeat_interleave(self.g, dim=1)
        V_expanedd = V.repeat_interleave(self.g, dim=1)

        
        if self.config.rope:
            Q = self.apply_rope(Q)
            K = self.apply_rope(K_expanedd)
        # attention score
        # wei = F.scaled_dot_product_attention(
        #     Q, K, V,
        #     dropout_p=self.config.dropout if self.training else 0.0,
        #     is_causal=True,
        #     enable_gqa=True
        # )
        wei  = Q @ K_expanedd.mT * self.head_dim **-0.5 # .mt transpose the last two dimensions ## (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = self.dropout(F.softmax(wei, dim=-1)) @ V_expanedd
        wei = wei.transpose(1, 2).contiguous().view(B, T, self.config.num_embed)

        return self.out_proj(wei)

class LanguageModel(nn.Module):

    def __init__(self, vocab_size, config = Config):
        super().__init__()
        self.config = config
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding = nn.Embedding(vocab_size, config.num_embed)


        self.blocks = nn.Sequential(*[Block(config=config) for _ in range(config.n_layer)])

        # self.sa_heads = MultiHeaded(4, num_embed//4)
        # self.ff = FeedFoward(num_embed)
        self.linear = nn.Linear(config.num_embed, vocab_size)

    def get_device(self):
        return next(self.parameters()).device
    

    
    def forward(self, idx, targets=None):
        # idx and targets are both (B,T) tensor of integers
        B, T = idx.shape

        token_embd = self.token_embedding(idx)

        x = token_embd  #+ positional_embd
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
