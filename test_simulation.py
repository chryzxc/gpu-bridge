import unittest
from importlib import util


class FakeDevice(unittest.TestCase):
    def test_simulated_admission(self):
        self.assertIsNotNone(util.find_spec('simulation'), 'missing simulated dispatch policy')
        from simulation import Simulator

        for field, value in [('age', None), ('age', 3), ('age', -1), ('known', False),
                             ('free', 7), ('limit', None), ('temperature', 80),
                             ('temperature', float('nan')), ('free', None)]:
            state = dict(age=0, known=True, free=8, temperature=40, limit=80)
            state[field] = value
            sim = Simulator(clock=lambda: 1)
            self.assertEqual(sim.begin(state, size=8, deadline=5)[0], 'cpu')
            self.assertEqual(sim.reserved, 0)
