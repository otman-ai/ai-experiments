from dataclasses import dataclass


@dataclass(frozen=False)
class Config:
    block_size: int = 256
    batch_size: int = 32         
    num_embed: int = 384
    name: str = ""
    n_head: int = 6
    n_layer: int = 6
    manual_seed:int = 1337
    dropout: float = 0.2
    IGNORE_INDEX :int= -100
    learning_rate: float = 1e-3
    model_name: str = "model.pt"