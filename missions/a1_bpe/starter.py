from collections import Counter


def most_frequent_pair(ids):
    """Most common pair of neighbours, or None if there is no pair."""
    # TODO 1
    raise NotImplementedError


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair`, left to right, without overlaps."""
    # TODO 2: [1, 1, 1] with pair (1, 1) becomes [new_id, 1]
    raise NotImplementedError


def train_bpe(text, vocab_size):
    """Returns {(id_a, id_b): new_id} in the order learned. Ids 0-255 are the raw bytes."""
    ids = list(text.encode("utf-8"))
    merges = {}
    # TODO 3: for each new id from 256 up, find the best pair, merge it, remember it
    return merges


def encode(text, merges):
    ids = list(text.encode("utf-8"))
    # TODO 4: which merge goes first when several are possible?
    return ids


def decode(ids, merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
