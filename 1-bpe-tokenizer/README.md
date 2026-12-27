# BPE Tokenizer
This is my implementation of BPE(Bytes pair encoding tokenizer) from scratch, inspired from [Andrej Kerpathy MinBPE](https://github.com/karpathy/minbpe).

Byte-Pair Encoding (BPE) is a subword tokenization algorithm used by Large Language Models (like GPT, RoBERTa, and LLaMA) to break text down into numerical units called tokens.

# Usage

```bash
pip install -r requirements.txt
```

Run tests:
```bash
pytest tests
```

How to use:
```python
from bpe import BPETokenizer

text = <text_to_train>
ocab_size =  512
tokenizer = BPETokenizer()

tokenizer.train(text, vocab_size=vocab_size,) # train

tokenizer.encode(<string_to_test>) # text to ids

tokenizer.decode(<list_ids>) # ids [258, 100, 258, 97, 99] to text

special_tokens = {
    '<|endoftext|>': 100257,
    '<|fim_prefix|>': 100258,
    '<|fim_middle|>': 100259,
    '<|fim_suffix|>': 100260,
    '<|endofprompt|>': 100276
}

tokenizer.registre_special_token(SPECIAL_TOKEN)

toknizer.save("tokenizer") # save the trained tokenizer

tokenizer.load("tokenizer.model") # load the trained toknizer
```

# Experiments:
Inside `experiments/` folder, there is `exp1` subfolder which test different vocab sizes and train different tokenizer on different vocab size and report the findings in `outputs.csv`. The following are the results of `22 000 Tamazight articles `collected from the internet, feel free to train on anything you want:

- ⴰ ⵏⴻⵔⵔⴻⵥ ⵡⴰⵍⴰ ⴰ ⵏⴻⴽⵏⵓ -> `[260, 267, 1085, 1375, 1085, 478, 334, 1310, 1435, 267, 1085, 1013, 271]`

- A nerreẓ wala a neknu -> `[65, 269, 940, 1229, 441, 374, 506, 327, 269, 101, 925, 117]`

| Training (in seconds)           | Encoding             | Ratio | Vocab size | Merged Tokens |
|-------------------:|---------------------:|------:|-----------:|--------------:|
| 55.53764770005364  | 0.00113320001401     | 1.0   | 256.0      | 0.0           |
| 4103.642637900077  | 0.0032291000243276   | 3.103 | 512.0      | 256.0         |
| 11915.028059400036 | 0.003012100001797    | 4.44  | 1024.0     | 768.0         |
| 19075.437382600037 | 0.006604900001548231 | 5.102 | 2048.0     | 1792.0        |
