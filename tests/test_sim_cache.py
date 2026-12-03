import pytest

from trapdoor.sim.cache import PrefixCache


def test_hit_after_store_and_miss_before():
    cache = PrefixCache(100)
    assert cache.lookup('a') == 0
    assert cache.store('a', 40)
    assert cache.lookup('a') == 40


def test_lru_eviction_order():
    cache = PrefixCache(100)
    cache.store('a', 40)
    cache.store('b', 40)
    cache.store('c', 40)  # evicts a, the least recently used
    assert 'a' not in cache
    assert cache.lookup('b') == 40 and cache.lookup('c') == 40
    cache.store('d', 70)  # needs two evictions: b then c
    assert 'b' not in cache and 'c' not in cache
    assert cache.used_tokens == 70


def test_used_tokens_never_exceed_capacity():
    cache = PrefixCache(1000)
    for i in range(200):
        cache.store(i % 37, (i * 53) % 400 + 1)
        assert cache.used_tokens <= 1000
        assert cache.used_tokens == sum(cache.peek(k) for k in range(37))


def test_lookup_refreshes_recency():
    cache = PrefixCache(100)
    cache.store('a', 40)
    cache.store('b', 40)
    assert cache.lookup('a') == 40  # a is now most recent
    cache.store('c', 40)  # evicts b, not a
    assert 'a' in cache and 'b' not in cache


def test_peek_does_not_refresh_recency():
    cache = PrefixCache(100)
    cache.store('a', 40)
    cache.store('b', 40)
    assert cache.peek('a') == 40
    cache.store('c', 40)
    assert 'a' not in cache


def test_store_replaces_existing_entry():
    cache = PrefixCache(100)
    cache.store('a', 40)
    cache.store('a', 60)
    assert cache.lookup('a') == 60
    assert cache.used_tokens == 60
    assert len(cache) == 1


def test_release_frees_space():
    cache = PrefixCache(100)
    cache.store('a', 60)
    cache.release('a')
    assert cache.used_tokens == 0
    assert cache.lookup('a') == 0
    cache.release('a')  # releasing a missing key is a no-op
    cache.store('b', 30)
    cache.store('c', 60)
    cache.release('b')
    cache.store('d', 40)  # fits in the freed space, so c survives
    assert 'c' in cache and 'd' in cache


def test_oversize_entry_is_not_stored_and_evicts_nothing():
    cache = PrefixCache(100)
    cache.store('a', 50)
    assert cache.store('big', 101) is False
    assert 'big' not in cache
    assert cache.lookup('a') == 50
    cache.store('a', 150)  # growing past capacity drops the old entry too
    assert 'a' not in cache and cache.used_tokens == 0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        PrefixCache(0)
    with pytest.raises(ValueError):
        PrefixCache(10).store('a', -1)
