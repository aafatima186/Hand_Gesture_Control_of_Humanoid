from collections import Counter, deque


class GestureSmoother:
    """Turns noisy per-frame predictions into one stable gesture per hand.

    - A frame whose confidence is below `min_confidence` votes for "nothing" (None).
    - A new gesture is accepted only when it wins at least `min_votes` of the last `window` frames.
    - The current gesture is kept while it still has at least `hold_votes` of the last `window` frames,
      so one bad frame does not make the label flicker.
    """

    def __init__(self, window=7, min_votes=5, hold_votes=3, min_confidence=0.8):
        self.window = window
        self.min_votes = min_votes
        self.hold_votes = hold_votes
        self.min_confidence = min_confidence
        self.history = deque(maxlen=window)
        self.current = None

    def update(self, label, confidence):
        self.history.append(label if confidence >= self.min_confidence else None)
        counts = Counter(self.history)
        best, votes = counts.most_common(1)[0]
        if best is not None and votes >= self.min_votes:
            self.current = best
        elif self.current is not None and counts[self.current] < self.hold_votes:
            self.current = None
        return self.current

    def reset(self):
        self.history.clear()
        self.current = None
