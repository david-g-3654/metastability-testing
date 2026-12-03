import pytest

from trapdoor.sim.cache import PrefixCache


def test_hit_after_store_and_miss_before():
    cache = PrefixCache(100)
    assert cache.lookup('a') == 0
    assert cache.store('a', 40) == 40
    assert cache.lookup('a') == 40


def test_shared_prefix_is_resident_and_reduces_private_room():
    cache = PrefixCache(100, shared_prefix_tokens=30)
    assert cache.used_tokens == 30 and cache.private_used_tokens == 0
    assert cache.private_capacity == 70
    cache.store('a', 50)
    cache.store('b', 50)  # needs 30 more than fits: a loses its tail, not all of it
    assert cache.peek('a') == 20 and cache.peek('b') == 50
    assert cache.used_tokens == 100


def test_eviction_is_tail_first_and_partial():
    cache = PrefixCache(100)
    cache.store('a', 60)
    cache.store('b', 30)
    cache.store('c', 30)  # 20 over: a keeps the first 40 of its 60
    assert cache.peek('a') == 40
    assert cache.peek('b') == 30 and cache.peek('c') == 30


def test_eviction_moves_to_next_lru_session_when_one_is_empty():
    cache = PrefixCache(100)
    cache.store('a', 30)
    cache.store('b', 40)
    cache.store('c', 30)
    cache.store('d', 50)  # removes all of a (30) then 20 of b
    assert 'a' not in cache
    assert cache.peek('b') == 20
    assert cache.private_used_tokens == 100


def test_block_granularity():
    cache = PrefixCache(1000, block_tokens=64)
    assert cache.store('a', 200) == 192  # whole blocks only
    assert cache.private_capacity == 960  # 15 blocks of the 1000 tokens
    assert cache.store('b', 700) == 640
    cache.store('c', 200)  # 192 + 640 + 192 is 64 over: one block cut from a
    assert cache.peek('a') == 128
    assert all(cache.peek(k) % 64 == 0 for k in 'abc')


def test_lookup_refreshes_recency_and_peek_does_not():
    cache = PrefixCache(100)
    cache.store('a', 40)
    cache.store('b', 40)
    assert cache.lookup('a') == 40  # a is now most recent
    cache.store('c', 40)  # trims b, not a
    assert cache.peek('a') == 40 and cache.peek('b') == 20
    cache.peek('b')
    cache.store('d', 40)  # b is still least recent despite the peek
    assert 'b' not in cache


def test_prefix_longer_than_cache_is_truncated():
    cache = PrefixCache(100, shared_prefix_tokens=20)
    cache.store('a', 10)
    assert cache.store('b', 500) == 80
    assert 'a' not in cache and cache.private_used_tokens == 80


def test_store_replaces_existing_entry_and_release_frees_it():
    cache = PrefixCache(100)
    cache.store('a', 40)
    cache.store('a', 60)
    assert cache.lookup('a') == 60 and len(cache) == 1
    cache.release('a')
    cache.release('missing')  # no error
    assert cache.private_used_tokens == 0 and 'a' not in cache


def test_used_tokens_never_exceed_capacity():
    cache = PrefixCache(1000, shared_prefix_tokens=100, block_tokens=16)
    for i in range(300):
        cache.store(i % 37, (i * 53) % 400 + 1)
        assert cache.used_tokens <= 1000
        assert cache.private_used_tokens == sum(cache.peek(k) for k in range(37))


@pytest.mark.parametrize('args', [(0,), (-5,), (100, 100), (100, -1), (100, 0, 0)])
def test_invalid_construction_raises(args):
    with pytest.raises(ValueError):
        PrefixCache(*args)


def test_negative_store_raises():
    with pytest.raises(ValueError):
        PrefixCache(100).store('a', -1)
