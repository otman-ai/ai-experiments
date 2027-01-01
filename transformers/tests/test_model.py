import pytest
import os

import sys
from pathlib import Path

# Resolves the sibling 'utils' directory regardless of where you run the script from
target_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(target_dir))
import pytest
import os
from config import Config
from model import LanguageModel, GroupedQueryAttention
from train_modal import train


tests_model_params = {
     "1x64x2":107969,
     "2x128x4":808257,
     "4x256x6":4767297,
     "6x384x6":10689857,
}

dataset = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


@pytest.mark.parametrize("config", [
    Config(n_head=1, num_embed=64, n_layer=2, name="1x64x2"),
    Config(n_head=2, num_embed=128, n_layer=4, name="2x128x4"),
    Config(n_head=4, num_embed=256, n_layer=6, name="4x256x6"),
    Config(n_head=6, num_embed=384, n_layer=6, name="6x384x6")])

def test_model_architecture(config):
    print(config)
    m = LanguageModel(vocab_size=65, config=config)
    total_params = sum(p.numel() for p in  m.parameters())
    print(total_params) 
    
    assert total_params == tests_model_params.get(config.name)


@pytest.mark.parametrize("config", [Config(block_size=16, num_embed=512, num_kv_heads=4, num_q_heads=8, dropout=0.1)])
def test_grouped_query_attention(config):
    import torch
    dummy_input = torch.randn(2, config.block_size, config.num_embed)
    m = GroupedQueryAttention(config=config)
    total_params = sum(p.numel() for p in  m.parameters())
    
    assert total_params == 786944
    assert m(dummy_input).shape == torch.Size([2, 16, 512])


@pytest.mark.parametrize("config", [ 
        Config(num_embed=16, n_layer=1, name="gqa/gqa", dataset=dataset, rope=True, num_kv_heads=4, num_q_heads=8, is_modal=False),
        Config(num_embed=8, n_layer=1, name="gqa/mla", dataset=dataset, rope=True, n_head=4, is_modal=False),
    ])
def test_training(config):
    print(config)
    training_loss, valid_loss, loss = train("cpu",1, config)
    assert type(training_loss) == float 
    assert type(valid_loss) == float 
    assert type(loss) == dict 

if __name__ == "__main__":
    pytest.main()