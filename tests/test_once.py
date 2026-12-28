import unittest
from unittest.mock import patch


class OneShot(unittest.TestCase):
    def test_refuse_and_fallback(self):
        from gpu_bridge.bench import once
        with patch('gpu_bridge.devices.lab_linux.run') as gpu:
            with self.assertRaises(PermissionError):
                once.check(b'ababa', (b'aba',), slot='0000:01:00.0')
            gpu.assert_not_called()
            for outcome in ('native', 'retry'):
                gpu.return_value = ([2], outcome)
                with self.assertRaises(RuntimeError):
                    once.check(b'ababa', (b'aba',), slot='0000:01:00.0', approved=True)
            self.assertEqual(gpu.call_count, 2)

    def test_single_guarded_call(self):
        from gpu_bridge.bench import once
        with patch('gpu_bridge.devices.lab_linux.run', return_value=([2], 'verified')) as gpu:
            result = once.check(b'ababa', (b'aba',), slot='0000:01:00.0', approved=True)
            gpu.assert_called_once()
            p = gpu.call_args.kwargs['limits']
            self.assertEqual((p.ceiling, p.budget, p.reserve, p.duration, p.max_age),
                             (65, 32768, 2 << 30, 3.8, .5))
            self.assertEqual(result['backend'], 'physical-gpu')
            self.assertEqual(result['counts'], [2])

    def test_rehearse(self):
        from gpu_bridge.bench import once
        with patch('gpu_bridge.devices.lab_linux.run') as gpu:
            result = once.check(b'ababa', (b'aba', b'ba'))
            gpu.assert_not_called()
            self.assertEqual(result['backend'], 'pocl-cpu')
            self.assertEqual(result['counts'], [2, 2])
