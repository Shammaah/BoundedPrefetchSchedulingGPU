"""Space bookkeeping for the GPU weight ring (no torch here, so it is unit-tested on CPU).

The executor streams groups into one preallocated GPU buffer of `size` bytes. Groups are loaded and released in
FIFO order (the traced call order), so a ring buffer is enough: allocate at the head, release at the tail.
A released segment keeps the event recorded on the compute stream after its last use; an allocation that reuses
that space returns those events, and the copy stream waits on them before writing. Memory is therefore reused
only after compute has finished with it, without record_stream, and the streamed weights never take more than
`size` bytes of GPU memory.

A segment that does not fit before the end of the buffer starts again at 0 (the end is skipped)."""

ALIGN = 256


def align(n, a=ALIGN):
    return (n + a - 1) // a * a


class Ring:
    def __init__(self, size):
        self.size = size
        self.live = []          # [start, end, key] in allocation order (oldest first)
        self.freed = []         # [start, end, event] released, not yet overwritten
        self.head = 0           # next free byte

    def _span(self, n):
        """Where an n-byte segment would go: (start, end) or None if it does not fit now."""
        if n > self.size:
            return None
        if not self.live:
            return (0, n)
        tail = self.live[0][0]
        h = self.head
        wrapped = self.live[-1][0] < tail   # newest segment sits before the oldest one
        if not wrapped:                     # free space: [h, size) and [0, tail)
            if h + n <= self.size:
                return (h, h + n)
            if n <= tail:
                return (0, n)
            return None
        if h + n <= tail:                   # wrapped: free space is [h, tail)
            return (h, h + n)
        return None

    def fits(self, n):
        return self._span(n) is not None

    def alloc(self, n, key):
        """Reserve n bytes for `key`. Returns (start, events to wait on) or None if it does not fit."""
        sp = self._span(n)
        if sp is None:
            return None
        s, e = sp
        waits, keep = [], []
        for fs, fe, ev in self.freed:
            if fs < e and s < fe:
                if ev is not None:
                    waits.append(ev)
            else:
                keep.append([fs, fe, ev])
        self.freed = keep
        self.live.append([s, e, key])
        self.head = e
        return s, waits

    def release(self, key, event):
        """Mark `key`'s segment free once `event` (compute done) has completed."""
        for i, (s, e, k) in enumerate(self.live):
            if k == key:
                del self.live[i]
                self.freed.append([s, e, event])
                break
        if not self.live:                   # empty: start again at 0, keeping the events of what is there
            self.head = 0

    def used(self):
        return sum(e - s for s, e, _ in self.live)
