"""Adjust Ping-Pong pressure and reversal timing from paired measurements."""

from math import isfinite
from statistics import median


class ReversalDelayBalance:
    MAX_DELAY_S = 60.
    PAIRS_PER_UPDATE = 3

    def __init__(self, max_correction_s):
        self.max_correction_s = max_correction_s
        self.correction_s = 0.
        self.clear_observations()

    def clear_observations(self):
        self._last_event = None
        self._first_interval = None
        self._pairs = []
        self.comparison = None

    def delay(self, forward, base_s):
        adjustment = self.correction_s if forward else -self.correction_s
        return max(0., min(self.MAX_DELAY_S, base_s + adjustment))

    def record(self, forward, time_s):
        """Attribute each detection interval to the direction that started it."""
        previous = self._last_event
        if (not isfinite(time_s) or previous is None or
                forward == previous[0] or time_s <= previous[1]):
            self.clear_observations()
            if isfinite(time_s):
                self._last_event = (forward, time_s)
            return None

        self._last_event = (forward, time_s)
        interval_s = time_s - previous[1]
        if self._first_interval is None:
            self._first_interval = interval_s
            return interval_s

        pair = (self._first_interval, interval_s) if forward else (interval_s, self._first_interval)
        self._first_interval = None
        self._pairs.append(pair)
        if len(self._pairs) == self.PAIRS_PER_UPDATE:
            self.comparison = tuple(median(values) for values in zip(*self._pairs))
            error_s = median(ab - ba for ab, ba in self._pairs)
            self._pairs.clear()
            if abs(error_s) > .10:
                # Reduce the wait after the longer interval's starting detection.
                step_s = max(-.25, min(.25, -.10 * error_s))
                limit_s = self.max_correction_s
                self.correction_s = max(-limit_s, min(limit_s, self.correction_s + step_s))
        return interval_s


class TransitBalance:
    def __init__(self, a, b, min_v, max_v, initial_bias_v=0.):
        self.base_v = (a + b) / 2
        self.delta_v = abs(a - b)
        headroom_v = 2 * min(self.base_v - min_v, max_v - self.base_v)
        self.bias_limit_v = max(0., min(.40 * self.delta_v, headroom_v - self.delta_v))
        self.bias_v = self._limit_bias(initial_bias_v)
        self.clear_observations()

    def _limit_bias(self, bias_v):
        return max(-self.bias_limit_v, min(self.bias_limit_v, bias_v)) if isfinite(bias_v) else 0.

    def clear_observations(self):
        self._first = None
        self._pairs = []
        self.comparison = None

    def next_pair(self, forward, duration_s):
        """Use three opposite-direction pairs at the same bias for each update."""
        if not isfinite(duration_s) or duration_s <= 0:
            self.clear_observations()
        elif self._first is None or self._first[0] == forward:
            self._first = (forward, duration_s)
        else:
            previous = self._first[1]
            self._pairs.append((duration_s, previous) if forward else (previous, duration_s))
            self._first = None
            if len(self._pairs) == 3:
                ab, ba = (median(values) for values in zip(*self._pairs))
                self._pairs.clear()
                self.comparison = (ab, ba)
                error = (ab - ba) / (ab + ba)
                if abs(error) > .025:
                    step_limit = min(.002, .05 * self.delta_v)
                    step = max(-step_limit, min(step_limit, .2 * self.delta_v * error))
                    self.bias_v = self._limit_bias(self.bias_v + step)

        return self.output_pair(not forward)

    def output_pair(self, forward):
        # A positive bias strengthens A→B and weakens B→A at the same mean voltage.
        delta = (self.delta_v if forward else -self.delta_v) + self.bias_v
        return self.base_v + delta / 2, self.base_v - delta / 2
