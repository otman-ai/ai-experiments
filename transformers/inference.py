import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from train_modal import BigramLanguageModel
from config import Config


# read it in to inspect it
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
print("File text downloaded")

# tokenizer = tiktoken.get_encoding("o200k_base")

print("Tokenizing the text....")
# data = torch.tensor(tokenizer.encode(text), dtype=torch.long, device=device)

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

config = {

    "block_size": 256,

    "batch_size": 32,

    "num_embed": 64,

    "name": "1x64x2",

    "n_head": 1,

    "n_layer": 2,

    "manual_seed": 1337,

    "dropout": 0.2,

    "IGNORE_INDEX": -100,

    "learning_rate": 0.001,

    "model_name": "model.pt"

}
m = BigramLanguageModel(config=Config(block_size=config["block_size"], num_embed=config["num_embed"], n_head=config["n_head"], n_layer=config["n_layer"]), vocab_size=vocab_size)

m.load_state_dict(torch.load("model.pt", weights_only=True, map_location=torch.device('cpu')))

m.eval()
# inference =
prompt = "Do you not hear me speak?"
idx = torch.tensor(encode(prompt)).unsqueeze(0)
with torch.no_grad():
    response = decode(m.generate(idx = idx, max_new_tokens=250)[0].tolist())
print(f"Prompt:{prompt}")
print("Response:", response)