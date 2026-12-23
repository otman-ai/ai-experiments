from .base import get_stats, merge, Tokenizer
import regex as re

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

class RegexTokenizer(Tokenizer):

    def __init__(self, pattern=None):
        super().__init__()
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern 
        self.compiled_pattern = re.compile(self.pattern)
        self.special_tokens = {}
        self.inverted_special_tokens = {}

    def encode_chunk(self, text_bytes):
        ids = list(text_bytes)
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break # nothing else can be merged
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)

        return ids
    
    def encode_ordinary(self, text):
        # given a string, return list of integers (the tokens)
        text_chunks = re.findall(self.compiled_pattern, text)
        ids = []
        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8")
            encoded_chunks = self.encode_chunk(chunk_bytes)
            ids.extend(encoded_chunks)
        return ids
    
    def encode(self, text, allowed_special="all", show_compression_ratio=False):
        special = None
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            assert all(token not in text for token in self.special_tokens)
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"allowed_special={allowed_special} not understood")
        if not special:
            # shortcut: if no special tokens, just use the ordinary encoding
            return self.encode_ordinary(text)
        # otherwise, we have to be careful with potential special tokens in text
        # we handle special tokens by splitting the text
        # based on the occurrence of any exact match with any of the special tokens
        # we can use re.split for this. note that surrounding the pattern with ()
        # makes it into a capturing group, so the special tokens will be included
        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        special_chunks = re.split(special_pattern, text)
        ids = []
        for chunk in special_chunks:
            if chunk in list(special.keys()):
                ids.append(special.get(chunk))
            else:
                ids.extend(self.encode_ordinary(chunk))
        if show_compression_ratio:
            original_length = len(list(text.encode("utf-8")))
            compression_ratio = round(original_length / len(ids), 1)
            return ids, compression_ratio
        return ids
    
    def decode(self, ids):
        part_bytes = []
        for id in ids:
            if id in self.vocab:
                part_bytes.append(self.vocab[id])
            elif id in list(self.inverted_special_tokens.keys()):
                part_bytes.append(self.inverted_special_tokens[id].encode("utf-8"))
            # given ids (list of integers), return Python string
            
        text = b"".join(part_bytes)
        text = text.decode("utf-8", errors="replace")
        return text

    def train(self, text, vocab_size, verbose=False, show_compression_ratio=False, hard_vocab_limit=False):
        assert vocab_size >= 256
        text_chunks = re.findall(self.compiled_pattern, text)
        num_merges = vocab_size - 256
        merges = {}
        ids = [list(chunk.encode("utf-8")) for chunk in text_chunks ] # copy so we don't destroy the original list
        vocab = {idx: bytes([idx]) for idx in range(256)}

        for i in range(num_merges):
            stats = {}
            for chunk_ids in ids:
                stats = get_stats(chunk_ids, stats)
            
            if not stats and hard_vocab_limit:
                raise RuntimeError(f"Vocabulary size too high ({vocab_size}).")
            
            if not hard_vocab_limit and  not stats:
                continue
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]
            # save the merge
            if verbose:
                print(f"merging {pair} into a new token {idx}")
            merges[pair] = idx
    
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]

        self.merges = merges
        self.vocab = vocab
        if show_compression_ratio:
            token_count = len(self.encode(text))
            byte_count = len(list(text.encode("utf-8")))
            return round(byte_count / token_count, 3)


    def register_special_tokens(self, special_tokens):
        self.special_tokens = special_tokens
        self.inverted_special_tokens = {v:k for k,v in special_tokens.items()}
        