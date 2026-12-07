"""Owned time indexes for bounded acoustic comparison queries."""

from bisect import bisect_left
from dataclasses import dataclass

from scribe.models.transcript import Transcript


@dataclass(frozen=True)
class TimedTextIndex:
    midpoints: tuple[float, ...]
    entries: tuple[tuple[int, float, float, float, str], ...]
    starts: tuple[float, ...]
    ends: tuple[float, ...]

    @classmethod
    def build(cls, transcript: Transcript) -> "TimedTextIndex":
        """Read each source segment once; preserve its original text order."""
        timed: list[tuple[float, int, float, float, str]] = []
        intervals: list[tuple[float, float]] = []
        for segment in transcript.segments:
            fragments = (
                [(word.start, word.end, word.text) for word in segment.words]
                if segment.words
                else [(segment.start, segment.end, segment.text)]
            )
            for start, end, text in fragments:
                midpoint = (start + end) / 2
                timed.append((midpoint, len(timed), start, end, text))
                if text.strip():
                    intervals.append((start, end))
        timed.sort()
        merged: list[tuple[float, float]] = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                previous = merged.pop()
                merged.append((previous[0], max(previous[1], end)))
            else:
                merged.append((start, end))
        return cls(
            tuple(midpoint for midpoint, _, _, _, _ in timed),
            tuple(
                (ordinal, start, end, midpoint, text)
                for midpoint, ordinal, start, end, text in timed
            ),
            tuple(start for start, _ in merged),
            tuple(end for _, end in merged),
        )

    def items_at(self, start: float, end: float) -> list[tuple[float, float, float, str]]:
        """Return (start, end, midpoint, text) fragments with midpoints in [start, end)."""
        first = bisect_left(self.midpoints, start)
        last = bisect_left(self.midpoints, end)
        return [
            (item_start, item_end, midpoint, text)
            for _, item_start, item_end, midpoint, text in sorted(self.entries[first:last])
        ]

    def text_at(self, start: float, end: float) -> str:
        first = bisect_left(self.midpoints, start)
        last = bisect_left(self.midpoints, end)
        return " ".join(text for _, _, _, _, text in sorted(self.entries[first:last])).strip()

    def has_text(self, start: float, end: float) -> bool:
        last = bisect_left(self.starts, end) - 1
        return last >= 0 and self.ends[last] > start
