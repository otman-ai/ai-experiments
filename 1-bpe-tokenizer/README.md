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
from bpe import RegexTokenizer

text = <text_to_train>
ocab_size =  512
tokenizer = RegexTokenizer()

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
Inside `experiments/` folder, there is `exp1.py` which test different vocab sizes and train different tokenizer on different vocab size and report the findings in `outputs.csv`. The following are the results of `22 000 Tamazight articles `collected from the internet, feel free to train on anything you want:

|   | Training    | Encoding | Ratio | Vocab size | Merged Tokens |
|--:|------------:|---------:|------:|-----------:|--------------:|
| 0 |   21.228515 | 0.000557 | 1.000 |        256 |             0 |
| 1 | 1261.885873 | 0.003143 | 4.735 |        512 |           256 |
| 2 | 3883.004819 | 0.003110 | 6.287 |       1024 |           768 |
| 3 | 7684.486114 | 0.005030 | 6.959 |       2048 |          1792 |