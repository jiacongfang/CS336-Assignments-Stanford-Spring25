import regex as re
from typing import Optional, Iterable

import os
import multiprocessing
from tqdm import tqdm
import json
import logging


from .train_bpe import PAT


class Tokenizer:
    """A GPT-2 style BPE tokenizer. """
    def __init__(self, vocab:dict[int, bytes],
                  merges:list[tuple[bytes, bytes]], 
                  special_tokens:Optional[list[str]] = None):
        """Construct a BPE tokenizer based on the given parameters (trained by the `train_bpe.py`)

        Args:
            vocab (dict[int, bytes]): Given vocabulary. 
            merges (list[tuple[bytes, bytes]]): merges file 
            special_tokens: (list[str] | None = None): User-provided special tokens, and 
            appending them to the vocabulary if they **are not** already there.
        """
        self.decode_vocab = vocab                               # dict[int, bytes]                          
        self.encode_vocab = {v : k for k, v in vocab.items()}   # dict[bytes, int]
        self.merges = merges
        self.special_tokens = special_tokens
        
        if special_tokens is not None:
            for special_token in special_tokens:
                byte_special = special_token.encode("utf-8")
                if byte_special not in self.encode_vocab:
                    self.decode_vocab[len(self.decode_vocab)] = byte_special
                    self.encode_vocab[byte_special] = len(self.encode_vocab)
        

    @classmethod
    def from_files(cls, vocab_filepath:str, merges_filepath:str,
                   special_tokens:Optional[list[str]] = None):
        """ Class method that constructs and return a Tokenizer from a serialized vocabulary and list of merges 
        (in the same format that your BPE training code output) and (optionally) a list of special tokens. 
        
        Args:
            vocab_filepath (str):  `json` file, an example as following:
                {"Ā": 0, "ā": 1, "Ă": 2, "ă": 3, "Ą": 4, "ą": 5, ... }
            merges_filepath (str): `txt` file, each line is seperated by emptyspace.
            special_tokens (list[str] | None): a list of special tokens.
        """
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            raw_vocab = json.load(f)        # dict[str,int]
        
        vocab = {int(v): k.encode('utf-8') for k, v in raw_vocab.items()}
            
        merges = []
        with open(merges_filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) == 2:
                        merges.append((parts[0].encode('utf-8'), parts[1].encode('utf-8')))

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)
    
    def encode(self, text:str) -> list[int]:
        """ Encode an input text into a sequence of token IDs"""
        # Pre-tokenize
        result = []
        special_pattern = None
        if self.special_tokens is not None:
            specials = sorted(self.special_tokens, key=len, reverse=True)
            special_pattern = "|".join(re.escape(t) for t in specials)
        split_pat = f"({special_pattern})" if special_pattern else None         # use (...) to keep the delimiters
        parts = re.split(split_pat, text) if split_pat else [text]

        for part in parts:
            if self.special_tokens is not None and part in self.special_tokens:             # Keep special token to IDs
                result.append(self.encode_vocab[part.encode("utf-8")])
                continue

            for pretoken in re.finditer(PAT, part):
                token_bytes_seq = pretoken.group(0).encode("utf-8")
                tokens = [bytes([b]) for b in token_bytes_seq]

                for (a, b) in self.merges:
                    i = 0
                    new = []
                    merged = False
                    while i < len(tokens):
                        if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                            new.append(a + b)
                            i += 2
                            merged = True
                        else:
                            new.append(tokens[i])
                            i += 1
                    if merged:
                        tokens = new
                result.extend(self.encode_vocab[t] for t in tokens)
        
        return result


    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        """Given an iterable of strings (e.g., a Python file handle), return a generator that lazily yields token IDs. 
        
        This is required for memory-eﬀicient tokenization of large files that we cannot directly load into memory.
        """
        special_pattern = None
        if self.special_tokens is not None:
            specials = sorted(self.special_tokens, key=len, reverse=True)
            special_pattern = "|".join(re.escape(t) for t in specials)
        split_pat = f"({special_pattern})" if special_pattern else None

        for chunk in iterable:
            parts = re.split(split_pat, chunk) if split_pat else [chunk]

            for part in parts:
                if self.special_tokens is not None and part in self.special_tokens:             # Keep special token to IDs
                    yield self.encode_vocab[part.encode("utf-8")]
                    continue

                for pretoken in re.finditer(PAT, part):
                    token_bytes_seq = pretoken.group(0).encode("utf-8")
                    tokens = [bytes([b]) for b in token_bytes_seq]

                    for (a, b) in self.merges:
                        i = 0
                        new = []
                        merged = False
                        while i < len(tokens):
                            if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                                new.append(a + b)
                                i += 2
                                merged = True
                            else:
                                new.append(tokens[i])
                                i += 1
                        if merged:
                            tokens = new

                    for t in tokens:
                        yield self.encode_vocab[t]            

    def decode(self, ids: list[int]) -> str:
        """ Decode a sequence of token IDs into text.

        **Note:** In the case that the input token IDs do not produce a valid Unicode string, 
        replace the malformed bytes with the official Unicode replacement character `U+FFFD`
        """
        # for unicode, we need to concatenate bytes first and then decode
        byte_seq = b"".join(self.decode_vocab[id] for id in ids)            
        return byte_seq.decode(encoding="utf-8", errors="replace")

