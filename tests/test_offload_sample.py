import unittest,tempfile,pathlib
class Test(unittest.TestCase):
 def test_gate(self):
  import subprocess,sys
  for args in [[],['--slot','invalid'],['--approved-lab','--slot','../invalid']]:
   self.assertEqual(subprocess.run([sys.executable,'-m', 'gpu_bridge.tools.offload_sample',*args],capture_output=True).returncode,2)
 def test_partial_readings(self):
  from gpu_bridge.tools import offload_sample as m
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   (root/'power').mkdir()
   (root/'power/runtime_status').write_text('active')
   (root/'gpu_busy_percent').write_text('43')
   (root/'mem_info_vram_used').write_text('1048576')
   self.assertEqual(m.gpu(root),dict(busy=43,used=1))
   sensors=root/'hwmon/hwmon0'
   sensors.mkdir(parents=True)
   (sensors/'temp1_input').write_text('invalid')
   (sensors/'temp2_input').write_text('33000')
   (root/'gpu_busy_percent').unlink()
   self.assertEqual(m.gpu(root),dict(used=1,temp=33))
   (root/'gpu_busy_percent').write_text('0')
   (root/'mem_info_vram_used').write_text('invalid')
   self.assertEqual(m.gpu(root),dict(busy=0,temp=33))
 def test_sample(self):
  from gpu_bridge.tools import offload_sample as m
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d)
   for name,value in [('power/runtime_status','active'),('gpu_busy_percent','43'),('mem_info_vram_used','1048576'),('hwmon/hwmon0/temp1_input','33000')]:
    p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value)
   self.assertEqual(m.gpu(root),dict(busy=43,used=1,temp=33))
   (root/'power/runtime_status').write_text('suspended')
   self.assertEqual(m.gpu(root),dict(suspended=True))
if __name__=='__main__':unittest.main()