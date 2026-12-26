from collections import Counter


def most_frequent_pair(ids):
    """Most common adjacent pair (a, b) in `ids`, or None if len(ids) < 2.
    Ties break by first occurrence (standard Counter.most_common(1) behaviour).
    """
    # TODO 1: count adjacent pairs with Counter(zip(ids, ids[1:]))
    raise NotImplementedError


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair`, left to right, without overlaps.
    Example: [1, 1, 1] with pair (1, 1) becomes [new_id, 1], not [new_id, new_id].
    """
    # TODO 2: walk with a while-loop and advance i by 2 on a match, 1 otherwise
    raise NotImplementedError


def train_bpe(text, vocab_size):
    """Learn up to (vocab_size - 256) merges on UTF-8 bytes.
    Returns {(id_a, id_b): new_id} in insertion order. IDs 0..255 are raw bytes.
    Stop early if most_frequent_pair(ids) returns None (fewer than 2 tokens left).
    """
    ids = list(text.encode("utf-8"))
    merges = {}
    # TODO 3: for new_id in range(256, vocab_size): find best pair, merge it, record merges[pair] = new_id
    return merges


def encode(text, merges):
    """Encode `text` into token IDs by repeatedly applying the earliest-learned
    (lowest merge-ID) rule present in `ids`, until no adjacent pair is in `merges`.
    """
    ids = list(text.encode("utf-8"))
    # TODO 4: while len(ids) >= 2, pick pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, inf))
    #         stop if pair not in merges; otherwise ids = merge(ids, pair, merges[pair])
    return ids


def decode(ids, merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
