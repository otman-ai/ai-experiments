from .base import get_stats, merge, Tokenizer

class BasicTokenizer(Tokenizer):

    def __init__(self):
        super().__init__()

    def encode(self, text):
        # given a string, return list of integers (the tokens)
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = get_stats(tokens)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break # nothing else can be merged
            idx = self.merges[pair]
            tokens = merge(tokens, pair, idx)
        return tokens
    
    def decode(self, ids):
        # given ids (list of integers), return Python string
        tokens = b"".join(self.vocab[idx] for idx in ids)
        text = tokens.decode("utf-8", errors="replace")
        return text

    def train(self, text, vocab_size, verbose=False, hard_vocab_limit=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        merges = {}
        ids = list(text.encode("utf-8")) # copy so we don't destroy the original list
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for i in range(num_merges):
            stats = get_stats(ids)
            
            if not stats and hard_vocab_limit:
                raise RuntimeError(f"Vocabulary size too high ({vocab_size}).")
            
            if not hard_vocab_limit and  not stats:
                continue
            pair = max(stats, key=stats.get)
            idx = 256 + i
            if verbose:
                print(f"merging {pair} into a new token {idx}")
            ids = merge(ids, pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            
        self.merges = merges
        self.vocab = vocab