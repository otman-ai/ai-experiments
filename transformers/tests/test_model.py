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
from model import LanguageModel


tests_model_params = {
     "1x64x2":107969,
     "2x128x4":808257,
     "4x256x6":4767297,
     "6x384x6":10689857,
}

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

if __name__ == "__main__":
    pytest.main()