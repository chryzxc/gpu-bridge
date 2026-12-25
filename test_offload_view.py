import unittest,subprocess,tempfile,pathlib,sys,json
class Monitor(unittest.TestCase):
 def runlog(self,rows):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'report.html'
   result=subprocess.run([sys.executable,str(pathlib.Path(__file__).with_name('offload_view.py')),str(p)],input=rows,text=True,capture_output=True)
   self.assertEqual(result.returncode,0,result.stderr)
   return p.read_text()
 def test_routes(self):
  s=self.runlog(''.join(json.dumps(dict(status=x,seconds=0.2,peak=33,private='secret'))+'\n' for x in ['verified','native','retry','unknown']))
  for x in ['1 GPU verified','1 CPU fallback','2 unverified','0.200 s','33 °C']: self.assertIn(x,s)
  self.assertNotIn('secret',s)
 def test_invalid(self):
  self.assertIn('0 GPU verified',self.runlog('bad\n{"status":"verified","seconds":-1}\n'))
 def test_sample(self):
  s=self.runlog('{"sample":true,"cpu":15,"busy":42,"used":123,"temp":33}\n')
  for x in ['CPU 15%', 'GPU 42%', 'VRAM 123 MiB', '33 °C','0 GPU verified','0 unverified']: self.assertIn(x,s)
 def test_suspend(self):
  self.assertIn('GPU suspended',self.runlog('{"sample":true,"suspended":true}\n'))
 def test_no_overwrite(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'report.html'
   p.write_text('original')
   result=subprocess.run([sys.executable,str(pathlib.Path(__file__).with_name('offload_view.py')),str(p)],input='',text=True,capture_output=True)
   self.assertNotEqual(result.returncode,0)
   self.assertEqual(p.read_text(),'original')
 def test_history_and_eof(self):
  s=self.runlog('{"status":"native","seconds":1}\n'*51)
  self.assertIn('51 CPU fallback',s)
  self.assertEqual(s.count('<tr><td>'),50)
  self.assertNotIn('http-equiv="refresh"',s)
 def test_session_peaks_survive_suspend(self):
  samples = [dict(sample=True,cpu=21,busy=75,used=18,temp=42),
             dict(sample=True,cpu=12,busy=0,used=30,temp=39),
             dict(sample=True,suspended=True,cpu=3)]
  s=self.runlog(''.join(json.dumps(x)+'\n' for x in samples))
  for text in ['3 host samples','GPU suspended','Peak CPU 21%', 'Peak GPU 75%',
               'Peak VRAM 30 MiB','Peak temperature 42 °C','0 GPU verified']:
   self.assertIn(text,s)
 def test_missing_is_not_zero(self):
  s=self.runlog('{"sample":true,"cpu":0,"busy":101,"used":-1,"temp":NaN}\n')
  for text in ['Peak CPU 0%', 'Peak GPU —','Peak VRAM —','Peak temperature —']:
   self.assertIn(text,s)
  self.assertNotIn('101%',s)
 def test_failures_survive_history_limit(self):
  s=self.runlog('{"status":"timeout","seconds":5}\n{"status":"retry","seconds":1}\nbad\n'+
                '{"status":"verified","seconds":0.1}\n'*51)
  for text in ['51 GPU verified','3 unverified','Timeouts: 1','Failed trials: 1','Invalid or unknown: 1']:
   self.assertIn(text,s)
 def test_idle(self):
  self.assertIn('No results',self.runlog(''))
if __name__=='__main__':unittest.main()