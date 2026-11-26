import unittest

from line_counter import LineCounter

# horizontal line at y=100; moving down = "in", moving up = "out"
A, B = (0, 100), (200, 100)


class TestLineCounter(unittest.TestCase):
    def test_counts_crossing_down_and_up(self):
        c = LineCounter(A, B)
        c.update(1, "car", (50, 80))
        d1 = c.update(1, "car", (50, 120))
        c.update(2, "bus", (60, 130))
        d2 = c.update(2, "bus", (60, 70))
        self.assertIn(d1, ("in", "out"))
        self.assertIn(d2, ("in", "out"))
        self.assertNotEqual(d1, d2)
        self.assertEqual(c.total(), 2)
        self.assertEqual(c.summary()["car"]["total"], 1)
        self.assertEqual(c.summary()["bus"]["total"], 1)

    def test_no_double_count(self):
        c = LineCounter(A, B)
        for y in (80, 120, 80, 120):  # jitters back and forth
            c.update(7, "car", (50, y))
        self.assertEqual(c.total(), 1)

    def test_no_count_without_crossing(self):
        c = LineCounter(A, B)
        for y in (10, 40, 90):
            c.update(3, "truck", (50, y))
        self.assertEqual(c.total(), 0)

    def test_touching_line_then_crossing(self):
        c = LineCounter(A, B)
        c.update(4, "motorcycle", (50, 90))
        self.assertIsNone(c.update(4, "motorcycle", (50, 100)))  # exactly on the line
        self.assertIsNotNone(c.update(4, "motorcycle", (50, 110)))
        self.assertEqual(len(c.events), 1)


if __name__ == "__main__":
    unittest.main()
