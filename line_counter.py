"""Line-crossing logic, kept free of YOLO/OpenCV so it can be unit tested."""

from collections import defaultdict
from dataclasses import dataclass, field

Point = tuple[float, float]


def side_of_line(p: Point, a: Point, b: Point) -> float:
    """>0 on one side of line a->b, <0 on the other, 0 on the line."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


@dataclass
class LineCounter:
    a: Point
    b: Point
    counts: dict = field(default_factory=lambda: {"in": defaultdict(int), "out": defaultdict(int)})
    _last_side: dict = field(default_factory=dict)
    _counted: set = field(default_factory=set)
    events: list = field(default_factory=list)

    def update(self, track_id: int, label: str, center: Point, frame_no: int = 0) -> str | None:
        """Feed one tracked object's centre. Returns 'in'/'out' when it crosses."""
        side = side_of_line(center, self.a, self.b)
        prev = self._last_side.get(track_id)
        if side != 0:
            self._last_side[track_id] = side
        if prev is None or side == 0 or track_id in self._counted:
            return None
        if (prev < 0) == (side < 0):
            return None

        direction = "in" if prev < 0 < side else "out"
        self.counts[direction][label] += 1
        self._counted.add(track_id)
        self.events.append({"frame": frame_no, "track_id": track_id, "label": label, "direction": direction})
        return direction

    def total(self, direction: str | None = None) -> int:
        dirs = [direction] if direction else ["in", "out"]
        return sum(sum(self.counts[d].values()) for d in dirs)

    def summary(self) -> dict:
        labels = sorted(set(self.counts["in"]) | set(self.counts["out"]))
        return {
            lbl: {"in": self.counts["in"][lbl], "out": self.counts["out"][lbl],
                  "total": self.counts["in"][lbl] + self.counts["out"][lbl]}
            for lbl in labels
        }
