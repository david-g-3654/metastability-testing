# Partial-prefix cache. A shared prefix (system prompt, tool definitions) is
# pinned and always hot. Each session owns a private suffix that continues it;
# private suffixes are evicted least-recently-used session first and, within a
# session, tail-first one block at a time, so a call can find part of its
# private prefix still cached. Capacity is in tokens and includes the shared prefix.
from collections import OrderedDict
from typing import Dict, Hashable


class PrefixCache:
    def __init__(self, capacity_tokens: float, shared_prefix_tokens: int = 0,
                 block_tokens: int = 1) -> None:
        if not capacity_tokens > 0:
            raise ValueError('capacity_tokens must be positive')
        if not 0 <= shared_prefix_tokens < capacity_tokens:
            raise ValueError('shared_prefix_tokens must be in [0, capacity_tokens)')
        if not (isinstance(block_tokens, int) and block_tokens >= 1):
            raise ValueError('block_tokens must be an int >= 1')
        self.capacity_tokens = float(capacity_tokens)
        self.shared_prefix_tokens = int(shared_prefix_tokens)
        self.block_tokens = block_tokens
        # Room for private suffixes, in whole blocks.
        self.private_capacity = int((capacity_tokens - shared_prefix_tokens)
                                    // block_tokens) * block_tokens
        self._entries = OrderedDict()  # type: Dict[Hashable, int]  # LRU first
        self._used = 0  # private tokens held

    @property
    def used_tokens(self) -> int:
        """Tokens resident, shared prefix included."""
        return self._used + self.shared_prefix_tokens

    @property
    def private_used_tokens(self) -> int:
        return self._used

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    def peek(self, key: Hashable) -> int:
        """Cached private prefix length for key, without touching recency (0 if absent)."""
        return self._entries.get(key, 0)

    def lookup(self, key: Hashable) -> int:
        """Cached private prefix length for key (0 if absent); a hit refreshes recency."""
        size = self._entries.get(key)
        if size is None:
            return 0
        self._entries.move_to_end(key)
        return size

    def whole_blocks(self, tokens: int) -> int:
        """`tokens` rounded down to whole blocks: what store() would keep, capacity permitting."""
        return (int(tokens) // self.block_tokens) * self.block_tokens

    def store(self, key: Hashable, tokens: int) -> int:
        """Make key's private prefix the first `tokens` tokens, most recent.

        Only whole blocks are kept. Room is made by trimming other sessions
        tail-first, least recently used first. A prefix longer than the private
        capacity is truncated to it. Returns the number of tokens now cached for key.
        """
        if tokens < 0:
            raise ValueError('tokens must be non-negative')
        self.release(key)
        block = self.block_tokens
        size = min(self.whole_blocks(tokens), self.private_capacity)
        if size == 0:
            return 0
        entries = self._entries
        excess = self._used + size - self.private_capacity
        while excess > 0:
            victim, held = next(iter(entries.items()))
            cut = min(held, -(-excess // block) * block)
            if cut == held:
                del entries[victim]
            else:
                entries[victim] = held - cut  # keeps its LRU position
            self._used -= cut
            excess -= cut
        entries[key] = size
        self._used += size
        return size

    def release(self, key: Hashable) -> None:
        size = self._entries.pop(key, None)
        if size is not None:
            self._used -= size
