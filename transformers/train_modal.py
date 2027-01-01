
import modal
from torch.nn.utils.rnn import pad_sequence
from model import LanguageModel
from helpers import download_file, plot
from config import Config
import pandas as pd

app = modal.App("transformer")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch","requests","numpy", "pandas", "matplotlib"
).add_local_file("./model.py", remote_path="/root/model.py"
).add_local_file("./helpers.py", remote_path="/root/helpers.py"
).add_local_file("./config.py", remote_path="/root/config.py")

VOLUME = "modal-weights-scaling"

volume = modal.Volume.from_name(
   VOLUME,
    create_if_missing=True
)


def train(device, epochs, config=Config):
    if config.is_modal: #means we are in modal
        print("This is MODAL")
    import torch
    import gc
    import os
    import json
    from dataclasses import asdict
    
    torch.manual_seed(config.manual_seed)
    torch.set_num_threads(1)

    print("Training on", torch.cuda.get_device_name(0) if device == "cuda" else "CPU", device)

    download_file(config.dataset, "input.txt")
    # read it in to inspect it
    with open('input.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    startToken = "<|start|>"
    startIndex = text.find("")
    if startIndex >= 0:
        text = text[startIndex+len(startToken):]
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
    print(decode(encode("hii there")))

    data = torch.tensor(encode(text), dtype=torch.long).to(device=device)

    # Let's now split up the data into train and validation sets
    n = int(0.9*len(data)) # first 90% will be train, rest val
    train_data = data[:n]
    val_data = data[n:]

    def get_batches(split):
        # generate a small batch of data of inputs x and targets y

        inputs = split[:-1].split(config.block_size)
        n = len(inputs)
        order = list(range(n))

        targets = split[1:].split(config.block_size)
        for start in range(0, n, config.batch_size):
            ids = order[start:start + config.batch_size]
            # Right padding cannot affect earlier predictions in causal attention.
            xb = pad_sequence([inputs[i] for i in ids], batch_first=True, padding_value=0)
            yb = pad_sequence([targets[i] for i in ids], batch_first=True, padding_value=config.IGNORE_INDEX)
            yield xb, yb

    gc.collect()
    torch.cuda.empty_cache()

    
    m = LanguageModel(config=config, vocab_size=vocab_size).to(device)
    total_params = sum(p.numel() for p in m.parameters())
    print(f"Model parameters count {total_params}")
    optimizer = torch.optim.AdamW(m.parameters(), lr=config.learning_rate)

    print("Starting the training.....")
    losses = {"train":[], "valid":[]}
    for epoch in range(epochs): # increase number of steps for good results...
        i = 0
        total_train_loss = torch.zeros((), device=device)
        total_valid_loss = torch.zeros((), device=device)
        m.train()
        for xb, yb in get_batches(train_data):
            # sample a batch of data
            # xb, yb = get_batch('train')
            # evaluate the loss
            logits, loss = m(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            i += 1
            total_train_loss += loss.detach()
            
        losses["train"].append(total_train_loss.item() / i)

        m.eval()
        i = 0
        with torch.no_grad():
            for xv, yv in get_batches(val_data):
                logits, valid_loss = m(xv, yv)
                i += 1
                total_valid_loss += valid_loss.detach()
        losses["valid"].append(total_valid_loss.item() / i)


        
        print(f"Epoch {epoch}, Training Loss: {loss}, Valid loss {valid_loss}")


    train_loss = sum(losses["train"]) / len(losses["train"])
    valid_loss = sum(losses["valid"]) / len(losses["valid"])

    path = f"/weights/{config.name}/"
    os.makedirs(path, exist_ok=True)

    torch.save(m.state_dict(), F"{path}{config.model_name}")

    metrics =pd.DataFrame(losses)
    metrics.to_csv(f"{path}metrics.csv")
    
    plot(metrics, f"{path}training_curve")

    with open(f"{path}/config.json", "w") as f:
        json.dump(asdict(config), f, indent=4)

    if config.is_modal: #means we are in modal
        print("This is MODAL")
        volume.commit()
    return train_loss, valid_loss, losses

@app.function(image=image, timeout=3600)
def train_cpu(epochs: int, config=Config):
    return train("cpu", epochs, config=config)


@app.function(image=image, volumes={"/weights": volume}, gpu="H100", timeout=3600, max_containers=5)
def train_gpu(epochs: int, config=Config):
    return train("cuda", epochs, config=config)


@app.local_entrypoint() ### exp 1: smaller dataset
def exp1(epochs: int = 2):
    dataset = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    experiments = [
        Config(n_head=1, num_embed=64, n_layer=2, name="1x64x2", dataset=dataset),
        Config(n_head=2, num_embed=128, n_layer=4, name="2x128x4", dataset=dataset),
        Config(n_head=4, num_embed=256, n_layer=6, name="4x256x6", dataset=dataset),
        Config(n_head=6, num_embed=384, n_layer=6, name="6x384x6", dataset=dataset),
        Config(n_head=8, num_embed=512, n_layer=8, name="8x512x8", dataset=dataset),
    ]
    for exp in experiments:
        print("Sending experiement:", exp)
        job = train_gpu.spawn(epochs, config=exp)
        print("Job id", job)

    ## modal run --detach .\train_modal.py::exp1 --epochs 2

@app.local_entrypoint() ### exp 2 larger dataset
def exp2(epochs: int = 2):
    dataset = "https://huggingface.co/datasets/otmanheddouch/english-peoms/resolve/main/english_poems.txt?download=true"
    experiments = [
        Config(n_head=1, num_embed=64, n_layer=2, name="1x64x2", dataset=dataset),
        Config(n_head=2, num_embed=128, n_layer=4, name="2x128x4", dataset=dataset),
        Config(n_head=4, num_embed=256, n_layer=6, name="4x256x6", dataset=dataset),
        Config(n_head=6, num_embed=384, n_layer=6, name="6x384x6", dataset=dataset),
        Config(n_head=8, num_embed=512, n_layer=8, name="8x512x8", dataset=dataset),
    ]
    for exp in experiments:
        print("Sending experiement:", exp)
        job = train_gpu.spawn(epochs, config=exp)
        print("Job id", job)
    # To run  mmodal run --detach .\train_modal.py::exp2 --epochs 2
    # The ouputs experiments will be found on the storage in model-weights volume
    # once it is done run exp1/run.py to download the metrics and generate the plot of the training


@app.local_entrypoint() # exp 3 with rope
def exp3(epochs: int = 2):
    dataset = "https://huggingface.co/datasets/otmanheddouch/english-peoms/resolve/main/english_poems.txt?download=true"
    experiments = [
        Config(n_head=8, num_embed=512, n_layer=8, name="rope/rope_8x512x8", dataset=dataset, rope=True),
        Config(n_head=8, num_embed=512, n_layer=8, name="rope/nrope_8x512x8", dataset=dataset, rope=False),
    ]
    for exp in experiments:
        print("Sending experiement:", exp)
        job = train_gpu.spawn(epochs, config=exp)
        print("Job id", job)
    # To run  modal run --detach .\train_modal.py::exp3 --epochs 2
    # The ouputs experiments will be found on the storage in model-weights volume
    # once it is done run exp1/run.py to download the metrics and generate the plot of the training

@app.local_entrypoint() # exp 3 with rope
def exp4(epochs: int = 2):
    dataset = "https://huggingface.co/datasets/otmanheddouch/english-peoms/resolve/main/english_poems.txt?download=true"
    experiments = [
        Config(num_embed=128, n_layer=4, name="gqa/gqa", dataset=dataset, rope=False, num_kv_heads=8, num_q_heads=16, is_modal=True), # with grouped query attention
        Config(num_embed=128, n_layer=4, name="gqa/mla", dataset=dataset, rope=False, n_head=8, is_modal=True), # multi head attention
        Config(num_embed=128, n_layer=4, name="gqa/mqa", dataset=dataset, rope=False, num_kv_heads=1, num_q_heads=8, is_modal=True), # Multi query attention
    ]
    for exp in experiments:
        print("Sending experiement:", exp)
        job = train_gpu.spawn(epochs, config=exp)
        print("Job id", job)
    # To run  modal run --detach .\train_modal.py::exp4 --epochs 2
    # The ouputs experiments will be found on the storage in model-weights volume
    # once it is done run exp1/run.py to download the metrics and generate the plot of the training


