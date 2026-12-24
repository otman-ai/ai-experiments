import sys
from pathlib import Path

# Resolves the sibling 'utils' directory regardless of where you run the script from
target_dir = Path(__file__).resolve().parent.parent.parent
print(Path(__file__).resolve().parent)
sys.path.insert(0, str(target_dir))
from bpe import BPETokenizer

DIR = Path(__file__).resolve().parent

text =  "hi"
tokenizer = BPETokenizer()
tokenizer.load(DIR /"2048_tamazight.model")
encoded = tokenizer.encode(text)

print(encoded)
print(text == tokenizer.decode(encoded))