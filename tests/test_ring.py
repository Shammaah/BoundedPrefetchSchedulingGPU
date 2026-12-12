"""CPU tests for the GPU weight ring bookkeeping (src/ring.py).  python -m unittest discover -s tests -v"""
import os, random, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ring import Ring  # noqa: E402


class RingTests(unittest.TestCase):
    def test_full_after_wrap_is_not_empty(self):
        r = Ring(10)
        a, _ = r.alloc(5, "A"); b, _ = r.alloc(5, "B")
        self.assertEqual((a, b), (0, 5))
        r.release("A", "evA")
        c, waits = r.alloc(5, "C")
        self.assertEqual(c, 0); self.assertEqual(waits, ["evA"])   # reuses A's space after A's compute is done
        self.assertFalse(r.fits(1))                                # B and C fill the ring

    def test_never_overlaps_live_segments_and_waits_on_reused_space(self):
        rng = random.Random(0)
        for size in (64, 100, 257):
            r, live, order, released = Ring(size), {}, [], {}
            for step in range(3000):
                if order and (rng.random() < 0.45 or not r.fits(1)):
                    k = order.pop(0)                               # release oldest (FIFO, like the executor)
                    r.release(k, f"ev{k}"); released[k] = live.pop(k)
                    continue
                n = rng.randint(1, size // 2)
                got = r.alloc(n, step)
                if got is None:
                    continue
                s, waits = got
                e = s + n
                self.assertLessEqual(e, size)
                for k, (ls, le) in live.items():
                    self.assertFalse(ls < e and s < le, f"overlap with live {k}")
                for k, (fs, fe) in list(released.items()):        # reused freed space must be waited on
                    if fs < e and s < fe:
                        self.assertIn(f"ev{k}", waits)
                        del released[k]
                live[step] = (s, e); order.append(step)
                self.assertLessEqual(sum(b - a for a, b in live.values()), size)

    def test_too_big_never_fits(self):
        self.assertIsNone(Ring(10).alloc(11, "x"))

    def test_out_of_order_release_is_safe(self):
        r = Ring(30)
        for k in "ABC":
            r.alloc(10, k)
        r.release("B", "evB")          # hole in the middle: not reused until A is released (conservative)
        self.assertFalse(r.fits(10))
        r.release("A", "evA")
        s, waits = r.alloc(10, "D")
        self.assertEqual(s, 0)
        self.assertEqual(waits, ["evA"])


if __name__ == "__main__":
    unittest.main()
