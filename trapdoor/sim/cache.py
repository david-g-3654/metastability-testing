# Shared prefix cache: one entry per session (its cached context prefix),
# whole-entry LRU eviction, capacity measured in tokens.
from collections import OrderedDict
from typing import Dict, Hashable


class PrefixCache:
    def __init__(self, capacity_tokens: float) -> None:
        if not capacity_tokens > 0:
            raise ValueError('capacity_tokens must be positive')
        self.capacity_tokens = float(capacity_tokens)
        self._entries = OrderedDict()  # type: Dict[Hashable, int]  # LRU first
        self._used = 0

    @property
    def used_tokens(self) -> int:
        return self._used

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    def peek(self, key: Hashable) -> int:
        """Cached prefix length for key without touching recency (0 if absent)."""
        return self._entries.get(key, 0)

    def lookup(self, key: Hashable) -> int:
        """Cached prefix length for key (0 if absent); a hit refreshes recency."""
        size = self._entries.get(key)
        if size is None:
            return 0
        self._entries.move_to_end(key)
        return size

    def store(self, key: Hashable, tokens: int) -> bool:
        """Make key's entry `tokens` long and most recent, evicting LRU entries.

        Returns False (and drops any old entry for key) if the entry is larger
        than the whole cache.
        """
        if tokens < 0:
            raise ValueError('tokens must be non-negative')
        self.release(key)
        if tokens > self.capacity_tokens:
            return False
        entries = self._entries
        while entries and self._used + tokens > self.capacity_tokens:
            _, size = entries.popitem(last=False)
            self._used -= size
        entries[key] = tokens
        self._used += tokens
        return True

    def release(self, key: Hashable) -> None:
        size = self._entries.pop(key, None)
        if size is not None:
            self._used -= size
