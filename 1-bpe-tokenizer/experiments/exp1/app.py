import sys
from pathlib import Path

# Resolves the sibling 'utils' directory regardless of where you run the script from
target_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(target_dir))
from bpe import BPETokenizer
from bpe.base import read_file
import time
import pandas as pd
import os
import requests

def download_file(url, path):
    response = requests.get(url)
    response.raise_for_status()  # Raises an error for bad status codes (like 404)

    with open(path, "wb") as file:
        file.write(response.content)


DIR = Path(__file__).resolve().parent
# DIR = 
VOCAB_SIZES = [256, 512, 1024, 2048]

cols = ["Training", "Encoding", "Ratio", "Vocab size", "Merged Tokens"]
string_to_test = "ⵜⴰⵣⴰⵔⵜ (ⵙ ⵜⵄⵕⴰⴱⵜ: تزارت), ⵉⴳⴰ ⵢⴰⵏ ⵓⵙⵓⵏ ⵉⵎⵓⵏⵏ, ⵢⵉⵍⵉ ⴳ ⵜⴳⵔⴰⵡⵜ ⵏ ⴰⴹⴰⵕ, ⵜⴰⵙⵓⵏⴹⵜ ⵏ ⵉⵖⵔⵎ, ⵜⴰⵙⴳⴰ ⵏ ⵜⵔⵓⴷⴰⵏⵜ, ⵜⴰⵎⵏⴰⴹⵜ ⵏ ⵙⵓⵙ ⵎⴰⵙⵙⵜ ⴳ ⵍⵎⵖⵔⵉⴱ. ⵉⴹⴼⴰⵕ ⵓⵙⵓⵏ ⴰⴷ ⵉ ⵜⵔⴼⵉⵇⵜ ⵏ ⴰⵢⵜ ⴳⵉⵣⵜ ⵏⵏⴰ ⴳ ⵍⵍⴰⵏ 6 ⵏ ⵉⵙⵓⵏⵏ. ⵢⵓⵡⴹ ⵓⵎⴹⴰⵏ ⵏ ⵉⵎⵣⴷⴰⵖⵏ ⵏⵏⵙ 223 ⵏ ⵓⵎⵣⴷⴰⵖ ⴳ ⵓⵙⵉⴹⵏ ⴰⵎⴰⴷⴷⵓⴷ ⵏ ⵓⵙⴳⴳⵯⴰⵙ 2004."

text_path = DIR / "tamazight_articles_corpus.txt"
url = "https://huggingface.co/datasets/otmanheddouch/tamazight-articles/resolve/main/tamazight_articles_corpus.txt?download=true"
output_df = DIR /"outputs.csv"
df = None
if not os.path.exists(text_path):
    print("Text corpus deos not exists, downloading....")
    download_file(url, text_path)

if os.path.exists(output_df):
    df = pd.read_csv(output_df, index_col=False)
    if len(df.values) > 1:
        VOCAB_SIZES = list(set(VOCAB_SIZES)- set(df["Vocab size"].unique()))
        print("Outputs exists and not empty, experiments from vocab sizes", VOCAB_SIZES, "instead")
else:
    df = pd.DataFrame(columns=cols, data=[])

text = read_file(text_path)
print("There is",len(text), "characters in text corpus.")

benchmarks = {c:[] for c in cols}
for vocab_size in VOCAB_SIZES:
    print("Training for vocab size", vocab_size)
    tokenizer = BPETokenizer()

    start = time.perf_counter()
    compression_ratio = tokenizer.train(text, 
                                        vocab_size=vocab_size, 
                                        verbose=False,
                                        show_compression_ratio=True)
    end = time.perf_counter()
    training_time = end - start
    print(f"Training elapsed time:{training_time}s")


    start = time.perf_counter()
    encoded = tokenizer.encode(string_to_test)
    end = time.perf_counter()
    encoding_time = end - start
    print(f"Encoding elapsed time:{encoding_time}s")
    df.loc[len(df)] = [training_time, encoding_time, compression_ratio, vocab_size, len(tokenizer.merges)]
    # benchmarks[cols[0]].append(training_time)
    # benchmarks[cols[1]].append(encoding_time)
    # benchmarks[cols[2]].append(compression_ratio)
    # benchmarks[cols[3]].append(vocab_size)
    # benchmarks[cols[4]].append(len(tokenizer.merges))
    decoded = tokenizer.decode(encoded)
    print(f"Is Encoding working:{decoded == string_to_test}")
    tokenizer.save(DIR / f"{vocab_size}_tamazight")
    print("---------------------\n\n")
    print(df)
    df.to_csv(output_df, index=False)


print("=====================")
print("Final results:")
print(df)