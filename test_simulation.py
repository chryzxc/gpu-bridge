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

    def test_lifecycle(self):
        from simulation import Simulator

        state = dict(age=0, known=True, free=8, temperature=40, limit=80)
        now = 1
        sim = Simulator(clock=lambda: now)
        self.assertEqual(sim.begin(state, 8, 1)[0], 'stop')
        route, ticket = sim.begin(state, 8, 5)
        self.assertEqual((route, sim.reserved), ('simulate', 8))
        self.assertEqual(sim.begin(state, 1, 5)[0], 'cpu')
        self.assertTrue(hasattr(sim, 'finish'), 'missing completion handling')
        self.assertEqual(sim.finish(ticket, 'cancel'), 'discard')
        self.assertEqual(sim.reserved, 0)
        _, newer = sim.begin(state, 8, 5)
        self.assertEqual(sim.finish(ticket, 'ok'), 'discard')
        self.assertEqual(sim.reserved, 8)
        self.assertEqual(sim.finish(newer, 'ok'), 'accept')
        _, failed = sim.begin(state, 8, 5)
        self.assertEqual(sim.finish(failed, 'lost'), 'retry_cpu')
        self.assertEqual(sim.finish(failed, 'lost'), 'discard')
        self.assertEqual(sim.reserved, 0)
        self.assertEqual(sim.begin(state, 8, 5)[0], 'cpu')
        for outcome in ('ok', 'lost'):
            now = 1
            sim = Simulator(clock=lambda: now)
            _, ticket = sim.begin(state, 8, 5)
            now = 5
            self.assertEqual(sim.finish(ticket, outcome), 'stop')
            self.assertTrue(sim.quarantined)
            self.assertEqual(sim.reserved, 0)
