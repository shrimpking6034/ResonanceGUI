import unittest

from pingpong_balance import TransitBalance


class TransitBalanceTests(unittest.TestCase):
    def test_restored_bias_respects_voltage_headroom_and_direction(self):
        balance = TransitBalance(.018, .002, 0., 10., initial_bias_v=.02)
        self.assertAlmostEqual(balance.bias_v, .004)
        self.assertAlmostEqual(balance.output_pair(True)[1], 0.)
        self.assertGreater(balance.output_pair(False)[1], balance.output_pair(False)[0])

    def test_converges_for_simulated_asymmetry_from_recorded_durations(self):
        balance = TransitBalance(.11, .09, 0., 10.)
        # Use one assumed plant response, with initial durations from the PS400 recording.
        speed_ab, speed_ba = 1 / .715, 1 / .420
        sensitivity = (speed_ab + speed_ba) / (.11 - .09) / 2
        forward = True
        for _ in range(120):
            speed = speed_ab if forward else speed_ba
            speed += sensitivity * balance.bias_v * (1 if forward else -1)
            a, b = balance.next_pair(forward, 1 / speed)
            self.assertAlmostEqual((a + b) / 2, .10)
            self.assertEqual(a > b, not forward)
            forward = not forward
        t_ab, t_ba = balance.comparison
        self.assertLess(abs(t_ab - t_ba) / ((t_ab + t_ba) / 2), .05)

    def test_uses_medians_and_bounds_output_even_at_headroom_limit(self):
        balance = TransitBalance(.018, .002, 0., 10.)
        for ai, bi in [(.5, .5), (5., .2), (.5, .5)]:
            balance.next_pair(True, ai)
            balance.next_pair(False, bi)
        self.assertEqual(balance.bias_v, 0.)
        for _ in range(60):
            a, b = balance.next_pair(True, 5.)
            self.assertGreaterEqual(min(a, b), 0.)
            a, b = balance.next_pair(False, .1)
            self.assertGreaterEqual(min(a, b), 0.)
        self.assertAlmostEqual(balance.bias_v, .004)
        self.assertAlmostEqual(b, 0.)
