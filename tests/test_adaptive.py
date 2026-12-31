import io
import json
import unittest
from unittest.mock import patch

from gpu_bridge.routing.adaptive import Adaptive
from gpu_bridge.routing.warm import Job


class AdaptiveTests(unittest.TestCase):
    job = Job('sum', b'\x01' * 65536)

    def runtime(self, **kwargs):
        self.stream = io.StringIO()
        run = Adaptive(events=self.stream, **kwargs)
        self.addCleanup(run.close)
        return run

    def rows(self):
        return list(map(json.loads, self.stream.getvalue().splitlines()))

    def test_shadow_and_privacy(self):
        run = self.runtime()
        self.assertEqual(run.apply(self.job), 65536)
        run.apply(Job('search', b'x' * 65536, keys=(b'PRIVATE',)))
        run.apply(Job('sum', b'x'))
        run.apply(Job('compress', b'x'))
        self.assertEqual([r['reason'] for r in self.rows()],
                         ['candidate', 'candidate', 'small', 'unsupported'])
        self.assertNotIn('PRIVATE', self.stream.getvalue())
        self.assertTrue(all(r['route'] == 'cpu' for r in self.rows()))

    def test_scoped_capture(self):
        run = self.runtime()
        scope = {}
        with run.capture(scope):
            self.assertEqual(scope['sum'](self.job.data, start=4), 65540)
            self.assertEqual(scope['sum']([1, 2]), 3)
            self.assertEqual(len(self.rows()), 1)
        self.assertNotIn('sum', scope)
        with self.assertRaises(ValueError):
            with run.capture({'sum': None}):
                pass

    def test_adaptive_logs(self):
        from gpu_bridge.api.stream_jobs import logs
        run = self.runtime()
        result = logs(io.BytesIO(b'x' * 98305), ['xx'], None, runtime=run)
        self.assertEqual(result['counts'], [98304])
        self.assertEqual(result['routes'], {'cpu': 2})
        self.assertEqual([row['reason'] for row in self.rows()], ['candidate', 'small'])

    def test_stream_and_summary(self):
        from gpu_bridge.api.live import stream, report
        run = self.runtime()
        out = io.StringIO()
        stream(run, io.BytesIO(b'{"data":"0102"}\n{"data":"ff","keys":["ff"]}\n'), out)
        self.assertEqual(list(map(json.loads, out.getvalue().splitlines())),
                         [{'result': 3}, {'result': [1]}])
        self.stream.seek(0)
        result = report(self.stream)
        self.assertEqual(result['operations'], {'sum': 1, 'search': 1})
        self.assertEqual(result['routes'], {'cpu': 2})
        self.assertEqual(result['reasons'], {'small': 2})

    def test_requires_approval(self):
        with self.assertRaises(PermissionError):
            Adaptive(backend='pocl')
        with self.assertRaises(ValueError):
            Adaptive(backend='gpu', approved=True)

    def test_promote_then_rollback(self):
        run = self.runtime(backend='pocl', approved=True, promote=True)
        with patch.object(run.worker, 'start'), patch.object(run.worker, 'check'), \
                patch.object(run.worker, 'run', return_value=[65536]) as dispatch, \
                patch('gpu_bridge.routing.adaptive.native', return_value=65536) as cpu, \
                patch('gpu_bridge.routing.adaptive.perf_counter_ns', side_effect=range(10000)):
            with patch.object(run, '_reference', return_value=(65536, 100)) as reference:
                for _ in range(4):
                    self.assertEqual(run.apply(self.job), 65536)
                self.assertEqual(reference.call_count, 4)
                self.assertEqual(run.apply(self.job), 65536)
                self.assertEqual(reference.call_count, 4)
                self.assertEqual(self.rows()[-1]['route'], 'pocl')
                dispatch.side_effect = TimeoutError()
                self.assertEqual(run.apply(self.job), 65536)
                self.assertEqual(self.rows()[-1]['reason'], 'fallback')
                self.assertEqual(run.apply(self.job), 65536)
                self.assertEqual(self.rows()[-1]['reason'], 'disabled')
                self.assertEqual(dispatch.call_count, 6)
            cpu.assert_not_called()

    def test_mismatch_is_sticky(self):
        run = self.runtime(backend='pocl', approved=True)
        with patch.object(run.worker, 'start'), patch.object(run.worker, 'check'), \
                patch.object(run.worker, 'run', return_value=[42]) as dispatch:
            for _ in range(2):
                self.assertEqual(run.apply(self.job), 65536)
            self.assertEqual(dispatch.call_count, 1)
            self.assertEqual([r['reason'] for r in self.rows()], ['fallback', 'disabled'])

    def test_session_events_exclude_payload(self):
        from gpu_bridge.sessions.shared import Session
        out = io.StringIO()
        with Session(events=out) as session:
            self.assertEqual(session.submit(self.job, source='PRIVATE').result(timeout=2), 65536)
        self.assertNotIn('PRIVATE', out.getvalue())
        event = json.loads(out.getvalue())
        self.assertEqual((event['route'], event['reason']), ('cpu', 'native-only'))
        self.assertFalse(event['checked'])

    def test_periodic_recheck(self):
        run = self.runtime(backend='pocl', approved=True, promote=True)
        with patch.object(run.worker, 'start'), patch.object(run.worker, 'check'), \
                patch.object(run.worker, 'run', return_value=[65536]), \
                patch('gpu_bridge.routing.adaptive.perf_counter_ns', side_effect=range(10000)), \
                patch.object(run, '_reference', return_value=(65536, 100)):
            for _ in range(8):
                run.apply(self.job)
        self.assertEqual([r['reason'] for r in self.rows()],
                         ['calibration'] * 4 + ['qualified'] * 3 + ['recheck'])

    def test_hosted_kernel(self):
        import os
        if os.environ.get('OCL_ICD_VENDORS') != '/etc/OpenCL/vendors/pocl.icd':
            self.skipTest('requires isolated PoCL workflow')
        run = self.runtime(backend='pocl', approved=True)
        self.assertEqual(run.apply(self.job), 65536)
        self.assertTrue(self.rows()[0]['checked'])
        self.assertEqual(self.rows()[0]['route'], 'cpu')

    def test_closed_and_broken_output(self):
        run = self.runtime()
        self.stream.close()
        self.assertEqual(run.apply(self.job), 65536)
        self.assertEqual(run.dropped, 1)
        run.close()
        with self.assertRaises(RuntimeError):
            run.apply(self.job)
