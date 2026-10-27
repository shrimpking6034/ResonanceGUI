"""List-compatible rolling storage without moving the retained prefix per batch."""
from collections.abc import MutableSequence
from itertools import islice, chain
import operator
from threading import Lock

import numpy as np


class RollingBuffer(MutableSequence):
    """Logical head with occasional compaction; indexing remains O(1).

    Expired objects are released immediately. Storage is compacted only after
    at least half has expired, amortizing the copying across many batches.
    """
    def __init__(self, values=()):
        self._data = list(values)
        self._head = 0

    def __len__(self):
        return len(self._data)-self._head

    def _index(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError('buffer index out of range')
        return self._head+index

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step > 0:
                return self._data[self._head+start:self._head+stop:step]
            return [self._data[self._head+i] for i in range(start, stop, step)]
        return self._data[self._index(key)]

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            data = self[:]
            data[key] = value
            self._data, self._head = data, 0
        else:
            self._data[self._index(key)] = value

    def __delitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if start == 0 and step == 1:
                self.discard_prefix(max(0, stop))
                return
            data = self[:]
            del data[key]
            self._data, self._head = data, 0
        else:
            del self._data[self._index(key)]

    def discard_prefix(self, count):
        count = min(max(0, operator.index(count)), len(self))
        if not count:
            return
        end = self._head+count
        self._data[self._head:end] = [None]*count
        self._head = end
        if self._head == len(self._data):
            self.clear()
        elif self._head >= 4096 and self._head*2 >= len(self._data):
            self._data = self._data[self._head:]
            self._head = 0

    def insert(self, index, value):
        if index < 0:
            index = max(0, len(self)+index)
        self._data.insert(self._head+min(index, len(self)), value)

    def append(self, value):
        self._data.append(value)

    def extend(self, values):
        self._data.extend(values)

    def clear(self):
        self._data.clear()
        self._head = 0

    def __iter__(self):
        return islice(self._data, self._head, None)

    def __array__(self, dtype=None, copy=None):
        # Always a detached snapshot: a detector worker must not share mutable
        # backing storage with the GUI writer.
        return np.asarray(self[:], dtype=dtype)

    def __eq__(self, other):
        if isinstance(other, RollingBuffer):
            other = other[:]
        return self[:] == other


class PendingBatches:
    """Lossless bounded mailbox with at most one outstanding GUI wakeup."""
    def __init__(self, max_samples):
        self._lock = Lock()
        self._chunks = []
        self._count = 0
        self._notified = False
        self.max_samples = max_samples

    def push(self, batch):
        with self._lock:
            if self._count+len(batch) > self.max_samples:
                raise BufferError('Plotter GUI backlog exceeded the sample limit; acquisition stopped to avoid silent data loss.')
            if not batch:
                return False
            self._chunks.append(batch)
            self._count += len(batch)
            notify = not self._notified
            self._notified = True
            return notify

    def take(self):
        with self._lock:
            chunks, self._chunks = self._chunks, []
            self._count = 0
            self._notified = False
        return list(chain.from_iterable(chunks))
