import regex as re
import heapq
from typing import Optional, Iterable
import json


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
        # build rank table for fast lookup
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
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
    
    def _bpe(self, token_bytes: bytes) -> list[bytes]:
        """ Efficient BPE implementation using priority queue and linked list. 
        Time complexity: O(M log N) where N is the number of initial tokens and M is the number of merges performed.
        
        `heap`: minimum priority queue to store pairs (rank, index)
        `prev, nxt`: linked list to store the indices of previous and next tokens
        `alive`: boolean list to indicate whether a token is still alive (not merged)

        **Steps:**
        1. Initialize the heap with all adjacent pairs and their ranks.
        2. While the heap is not empty:
            a. Pop the pair with the smallest rank and check if it's still alive.
            b. If alive, merge the pair, update the linked list and alive list.
            c. Most importantly, update the new token and its neighbors in the heap.
                i.e., push the new pairs (rank, index) into the heap.
        3. Collect all alive tokens and return them.
        """
        tokens = [bytes([b]) for b in token_bytes]
        if len(tokens) < 2:
            return tokens

        # build initial pair ranks
        heap = []
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            rank = self.bpe_ranks.get(pair, None)
            if rank is not None:
                heapq.heappush(heap, (rank, i))

        # linked list via indices
        prev = list(range(-1, len(tokens) - 1))
        nxt = list(range(1, len(tokens) + 1))
        nxt[-1] = -1

        alive = [True] * len(tokens)

        while heap:
            rank, i = heapq.heappop(heap)
            j = nxt[i]
            if j == -1 or not alive[i] or not alive[j]:
                continue
            pair = (tokens[i], tokens[j])
            if self.bpe_ranks.get(pair, None) != rank:
                continue

            # merge i and j
            tokens[i] = tokens[i] + tokens[j]
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] != -1:    # update next's prev if not the end (-1)
                prev[nxt[j]] = i

            # update neighbors and push new rank into heap
            pi = prev[i]
            if pi != -1:
                p = (tokens[pi], tokens[i])
                r = self.bpe_ranks.get(p, None)
                if r is not None:
                    heapq.heappush(heap, (r, pi))
            nj = nxt[i]
            if nj != -1:
                p = (tokens[i], tokens[nj])
                r = self.bpe_ranks.get(p, None)
                if r is not None:
                    heapq.heappush(heap, (r, i))

        # collect alive tokens
        out = []
        i = 0
        while i != -1:
            if alive[i]:
                out.append(tokens[i])
            i = nxt[i]
        return out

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
                tokens = self._bpe(token_bytes_seq)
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
                # Keep special token to IDs
                if self.special_tokens is not None and part in self.special_tokens:             
                    yield self.encode_vocab[part.encode("utf-8")]
                    continue

                for pretoken in re.finditer(PAT, part):
                    token_bytes_seq = pretoken.group(0).encode("utf-8")
                    tokens = self._bpe(token_bytes_seq)
                    for t in tokens:
                        yield self.encode_vocab[t]          # yield one by one to save memory     

    def decode(self, ids: list[int]) -> str:
        """ Decode a sequence of token IDs into text.

        **Note:** In the case that the input token IDs do not produce a valid Unicode string, 
        replace the malformed bytes with the official Unicode replacement character `U+FFFD`
        """
        # For unicode, we need to concatenate bytes first and then decode
        byte_seq = b"".join(self.decode_vocab[id] for id in ids)            
        return byte_seq.decode(encoding="utf-8", errors="replace")

