import unittest,importlib.util,tempfile
from pathlib import Path
class RequiredTest(unittest.TestCase):
 def test_missing(self):
  spec=importlib.util.spec_from_file_location('runner',Path(__file__).resolve().parents[1]/'tools/run_jobs.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  with self.assertRaises(FileNotFoundError):m.required_files(['this-file-must-not-exist.zzzz'])
