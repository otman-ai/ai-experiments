from dataclasses import dataclass


@dataclass
class Config:
    is_modal: bool = True
    block_size: int = 256
    batch_size: int = 32         
    num_embed: int = 384
    name: str = ""
    n_head: int = 6
    num_q_heads: int = 1
    num_kv_heads: int = 1
    rope:bool = False
    n_layer: int = 6
    manual_seed:int = 1337
    dropout: float = 0.2
    IGNORE_INDEX :int= -100
    learning_rate: float = 1e-3
    model_name: str = "model.pt"
    dataset: str = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"