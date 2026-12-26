def test_pair(m):
    """Finds the most frequent pair"""
    assert tuple(m.most_frequent_pair([1, 2, 3, 1, 2, 4])) == (1, 2), "(1, 2) appears twice, everything else once"
    assert m.most_frequent_pair([7]) is None, "a single token has no pair: return None"


def test_merge(m):
    """Merges left to right without overlaps"""
    assert m.merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9], "check the last two tokens: the loop may stop too early"
    r = m.merge([1, 1, 1], (1, 1), 9)
    assert r == [9, 1], f"[1, 1, 1] with (1, 1) gave {r}. A token can belong to one merge only."


def test_train(m):
    """Learns merges in order, on top of earlier merges"""
    mg = m.train_bpe("aaabdaaabac", 259)
    a, b = 97, 98
    assert list(mg.values()) == [256, 257, 258], f"new ids should be 256, 257, 258, got {list(mg.values())}"
    assert list(mg)[0] == (a, a), "the first merge of 'aaabdaaabac' is (a, a)"
    assert any(x >= 256 for p in list(mg)[1:] for x in p), "later merges should build on merged tokens. Are you still counting the original ids?"


def test_priority(m):
    """encode applies the earliest-learned merge first"""
    mg = {(98, 99): 256, (97, 98): 257}  # bc was learned before ab
    r = m.encode("abc", mg)
    assert r == [97, 256], f"'abc' with merges bc then ab gave {r}, expected [97, 256]. Scanning left to right and taking any known pair gives ab + c."


def test_roundtrip(m):
    """decode(encode(x)) == x, also for text and symbols never seen in training"""
    mg = m.train_bpe("the cat sat on the mat and the hat " * 5, 280)
    for s in ("the cat", "zürich → 東京", "", "a"):
        assert m.decode(m.encode(s, mg), mg) == s, f"{s!r} did not survive the round trip"
    n = len(m.encode("the cat sat on the mat", mg))
    assert n < 16, f"22 bytes became {n} tokens. encode does not seem to use the merges."
