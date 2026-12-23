import sys
from pathlib import Path

# Resolves the sibling 'utils' directory regardless of where you run the script from
target_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(target_dir))
from bpe import RegexTokenizer
from bpe.base import read_file
import time
import pandas as pd

DIR = Path(__file__).resolve().parent
# DIR = 
VOCAB_SIZES = [256, 512, 1024, 2048]

cols = ["Training", "Encoding", "Ratio", "Vocab size", "Merged Tokens"]
string_to_test = "ⵜⴰⵣⴰⵔⵜ (ⵙ ⵜⵄⵕⴰⴱⵜ: تزارت), ⵉⴳⴰ ⵢⴰⵏ ⵓⵙⵓⵏ ⵉⵎⵓⵏⵏ, ⵢⵉⵍⵉ ⴳ ⵜⴳⵔⴰⵡⵜ ⵏ ⴰⴹⴰⵕ, ⵜⴰⵙⵓⵏⴹⵜ ⵏ ⵉⵖⵔⵎ, ⵜⴰⵙⴳⴰ ⵏ ⵜⵔⵓⴷⴰⵏⵜ, ⵜⴰⵎⵏⴰⴹⵜ ⵏ ⵙⵓⵙ ⵎⴰⵙⵙⵜ ⴳ ⵍⵎⵖⵔⵉⴱ. ⵉⴹⴼⴰⵕ ⵓⵙⵓⵏ ⴰⴷ ⵉ ⵜⵔⴼⵉⵇⵜ ⵏ ⴰⵢⵜ ⴳⵉⵣⵜ ⵏⵏⴰ ⴳ ⵍⵍⴰⵏ 6 ⵏ ⵉⵙⵓⵏⵏ. ⵢⵓⵡⴹ ⵓⵎⴹⴰⵏ ⵏ ⵉⵎⵣⴷⴰⵖⵏ ⵏⵏⵙ 223 ⵏ ⵓⵎⵣⴷⴰⵖ ⴳ ⵓⵙⵉⴹⵏ ⴰⵎⴰⴷⴷⵓⴷ ⵏ ⵓⵙⴳⴳⵯⴰⵙ 2004."
# text = "ⵜⴰⵣⴰⵔⵜ (ⵙ ⵜⵄⵕⴰⴱⵜ: تزارت), ⵉⴳⴰ ⵢⴰⵏ ⵓⵙⵓⵏ ⵉⵎⵓⵏⵏ, ⵢⵉⵍⵉ ⴳ ⵜⴳⵔⴰⵡⵜ ⵏ ⴰⴹⴰⵕ, ⵜⴰⵙⵓⵏⴹⵜ ⵏ ⵉⵖⵔⵎ, ⵜⴰⵙⴳⴰ ⵏ ⵜⵔⵓⴷⴰⵏⵜ, ⵜⴰⵎⵏⴰⴹⵜ ⵏ ⵙⵓⵙ ⵎⴰⵙⵙⵜ ⴳ ⵍⵎⵖⵔⵉⴱ. ⵉⴹⴼⴰⵕ ⵓⵙⵓⵏ ⴰⴷ ⵉ ⵜⵔⴼⵉⵇⵜ ⵏ ⴰⵢⵜ ⴳⵉⵣⵜ ⵏⵏⴰ ⴳ ⵍⵍⴰⵏ 6 ⵏ ⵉⵙⵓⵏⵏ. ⵢⵓⵡⴹ ⵓⵎⴹⴰⵏ ⵏ ⵉⵎⵣⴷⴰⵖⵏ ⵏⵏⵙ 223 ⵏ ⵓⵎⵣⴷⴰⵖ ⴳ ⵓⵙⵉⴹⵏ ⴰⵎⴰⴷⴷⵓⴷ ⵏ ⵓⵙⴳⴳⵯⴰⵙ 2004."
text = read_file("experiments/tamazight_articles_corpus.txt")[:10000000]
print("There is ",len(text), "characters")
benchmarks = {c:[] for c in cols}
for vocab_size in VOCAB_SIZES:
    print("Training for vab size", vocab_size)
    tokenizer = RegexTokenizer()

    start = time.perf_counter()
    compression_ratio = tokenizer.train(text, 
                                        vocab_size=vocab_size, 
                                        verbose=False,
                                        show_compression_ratio=True)
    end = time.perf_counter()
    training_time = end - start
    print("Training elapsed time:", training_time, "s")


    start = time.perf_counter()
    tokenizer.encode(string_to_test)
    end = time.perf_counter()
    encoding_time = end - start
    print("Encoding elapsed time:", encoding_time, "s")
    benchmarks[cols[0]].append(training_time)
    benchmarks[cols[1]].append(encoding_time)
    benchmarks[cols[2]].append(compression_ratio)
    benchmarks[cols[3]].append(vocab_size)
    benchmarks[cols[4]].append(len(tokenizer.merges))
    print("---------------------\n\n")

df = pd.DataFrame(benchmarks)
print(df)
df.to_csv(DIR /"outputs.csv")
