"""Advisory exact-cycle detection. No sampling, cancellation or scoring side effects.

Use one CycleGuard per generation. Feed newly generated token IDs only, before the
answer channel begins. The caller must establish channel boundaries. For an existing
nonstreamed call, inspect the result after completion and keep the first draw.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class WarningAt:
    period: int
    start: int  # zero-based, inclusive
    end: int    # zero-based, exclusive

class CycleGuard:
    """Recognize exact tandem repeats with periods 1..64 and at least 8 copies and 256 tokens."""
    def __init__(self):
        self._ring=[None]*64
        self._matches=[0]*64
        self.seen=0
        self.first=None

    def feed(self, ids):
        """Process a new block. Return the first warning seen so far, if any."""
        if self.first is not None:
            return self.first
        for token in ids:
            i=self.seen
            self.seen+=1
            for j in range(min(64,i)):
                p=j+1
                if self._ring[(i-p)%64]!=token:
                    self._matches[j]=0
                    continue
                self._matches[j]+=1
                span=self._matches[j]+p
                if span>=256 and span>=8*p:
                    self.first=WarningAt(p, self.seen-span, self.seen)
                    return self.first
            self._ring[i%64]=token
        return None
