import regex as re
from typing import Dict, List, Tuple, BinaryIO

import os
import multiprocessing
from collections import Counter, defaultdict
from tqdm import tqdm
import json
import logging

import time

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

logger = logging.getLogger(__name__)

def find_chunk_boundaries(file: BinaryIO, desired_num_chunks: int, split_special_token: bytes,) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def process_chunk(input_path: str, start: int, end: int, special_tokens: list[str]):
    counts = Counter()
    special_pattern = "|".join(re.escape(t) for t in special_tokens)
    
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        
        parts = re.split(special_pattern, chunk) if special_pattern else [chunk]

        for part in parts:
            if not part: continue
            for match in re.finditer(PAT, part):
                token_text = match.group(0)
                token_bytes = token_text.encode("utf-8")
                word_tuple = tuple(bytes([b]) for b in token_bytes)
                counts[word_tuple] += 1    

    return dict(counts)


def get_stats(vocab_splits: Dict[tuple, int]) -> Tuple[Counter, defaultdict]:
    """
    Helper to calculate initial pair frequencies and build the inverted index.
    
    Returns:
        stats: Counter of (byte, byte) -> frequency
        indices: defaultdict of (byte, byte) -> set of words containing the pair
    """
    stats = Counter()
    indices = defaultdict(set)
    
    for word, freq in vocab_splits.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i+1])
            stats[pair] += freq
            indices[pair].add(word)
    return stats, indices


def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """Given a path to an input text file, trains a (byte-level) BPE tokenizer.

    Args:
        input_path (str): Path to a text file with BPE tokenizer training data.
        vocab_size (int): A positive integer that defines the maximum final vocabulary size 
            (including the initial byte vocabulary, items produced from merging, and special tokens).
        special_tokens (list[str]): A list of strings to add to the vocabulary. 
            These tokens do not otherwise affect BPE training.

    Returns:
        tuple: A tuple containing:
            - vocab (Dict[int, bytes]): The tokenizer vocabulary, a mapping from 
              int (token ID) to bytes (token bytes).
            - merges (List[Tuple[bytes, bytes]]): A list of BPE merges produced from training, 
              ordered by creation. Each item is a tuple of bytes (token1, token2).
    """
    # 1. Init vocabulary
    total_start = time.perf_counter()
    phase1_start = time.perf_counter()

    vocab = {i: bytes([i]) for i in range(256)}  
    current_index = 256
    for special_token in special_tokens:
        vocab[current_index] = special_token.encode("utf-8")
        current_index += 1
    phase1_end = time.perf_counter()
    logger.info("[Phase 1] Vocab Init took: %.4f seconds", phase1_end - phase1_start)
    
    # 2. Parallelizing pre-tokenization
    phase2_start = time.perf_counter()
    with open(input_path, "rb") as f:
        num_processes = 32
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    tasks = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]

    ctx = multiprocessing.get_context('spawn')              # avoid fork issues on some platforms
    with ctx.Pool(processes=num_processes) as pool:
        result_counters = pool.starmap(process_chunk, tasks)
    logger.info("Completed parallel pre-tokenization.")

    word_counts = Counter()        # Counter({dict[tuple[bytes], int]})
    for c in result_counters:
        word_counts.update(c)
    phase2_end = time.perf_counter()
    logger.info("[Phase 2] Pre-tokenization took: %.4f seconds", phase2_end - phase2_start)

    # 3. Merge
    phase3_start = time.perf_counter()
    splits = {word: list(word) for word in word_counts}     # Counter({dict[list[bytes], int]})

    # freq_stats:  pair: (bytes, bytes) -> freq: int
    # indices: pair: (bytes, bytes) -> words contain such pair: set
    freq_stats, indices = get_stats(word_counts)

    merges = []
    num_iterations = vocab_size - current_index
    for i in tqdm(range(num_iterations)):
        if not freq_stats:
            break

        # get most freq pair and the lexicographically greater pair
        best_pair = max(freq_stats, key=lambda p: (freq_stats[p], p))
        
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[current_index] = new_token
        current_index += 1

        # update splits, freq_stats, and indices
        words_to_update = indices[best_pair]

        for word in words_to_update:
            freq = word_counts[word]
            old_tokens = splits[word]       # word set
            
            new_tokens = []
            i = 0
            has_match = False
            while i < len(old_tokens):
                if i < len(old_tokens) - 1 and old_tokens[i] == best_pair[0] and old_tokens[i+1] == best_pair[1]:
                    new_tokens.append(new_token)
                    i += 2
                    has_match = True
                else:
                    new_tokens.append(old_tokens[i])
                    i += 1
            
            if not has_match:
                continue
                
            splits[word] = new_tokens       
            
            for j in range(len(old_tokens) - 1):
                p = (old_tokens[j], old_tokens[j+1])
                freq_stats[p] -= freq
            
            for j in range(len(new_tokens) - 1):
                p = (new_tokens[j], new_tokens[j+1])
                freq_stats[p] += freq
                indices[p].add(word)
                
        del freq_stats[best_pair]

    phase3_end = time.perf_counter()
    logger.info("[Phase 3] BPE Merging took: %.4f seconds", phase3_end - phase3_start)
    total_end = time.perf_counter()
    logger.info("[Total] BPE Training took: %.4f seconds", total_end - total_start)

    return vocab, merges


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))

def encode_bytes_gpt2(b: bytes, byte_encoder: dict[int, str]) -> str:
    return "".join(byte_encoder[x] for x in b)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--input_path", type=str, help="Path to the input text file for training.")
    parser.add_argument("--vocab_size", type=int, help="Desired vocabulary size (including special tokens).")
    parser.add_argument(
        "--special_tokens",
        type=str,
        nargs="*",
        default=["<|endoftext|>"],
        help="List of special tokens to add to the vocabulary.",
    )
    parser.add_argument("--tag", type=str, default="default", help="Tag for the profiling output file.")
    parser.add_argument("--output_dir", type=str, help="Output directory to save the trained tokenizer files.")

    args = parser.parse_args()

    # Set up logging
    handlers = [logging.StreamHandler()]
    os.makedirs(args.output_dir, exist_ok=True)
    handlers.append(logging.FileHandler(os.path.join(args.output_dir, f"log_{args.tag}.log"), encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )

    vocab, merges = train_bpe(args.input_path, args.vocab_size, args.special_tokens)
    longest_token = max(vocab.values(), key=len)
    logger.info("Longest token bytes: %s", longest_token)
    logger.info("Longest token length: %d", len(longest_token))
    
    # Save vocab and merges
    byte_encoder = bytes_to_unicode()
    special_bytes = {s.encode("utf-8") for s in args.special_tokens}

    merges_path = os.path.join(args.output_dir, f"merges_{args.tag}.txt")
    with open(merges_path, "w", encoding="utf-8") as f:
        # f.write("# BPE Merge Rules\n")
        for p1, p2 in merges:
            f.write(f"{encode_bytes_gpt2(p1, byte_encoder)} {encode_bytes_gpt2(p2, byte_encoder)}\n")

    vocab_path = os.path.join(args.output_dir, f"vocab_{args.tag}.json")
    vocab_export = {}
    for idx, token_bytes in vocab.items():
        if token_bytes in special_bytes:
            token_str = token_bytes.decode("utf-8")
        else:
            token_str = encode_bytes_gpt2(token_bytes, byte_encoder)
        vocab_export[token_str] = idx

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_export, f, indent=2, ensure_ascii=False)