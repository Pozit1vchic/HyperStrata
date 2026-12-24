import json
from pathlib import Path
import tempfile
import unittest
from nemo200_make_config import make_config

class ConfigTest(unittest.TestCase):
    def test_isolation_and_reject_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/'candidate.exe'; exe.write_bytes(b'fake')
            src=root/'experts.txt'; src.write_text('1 2 3')
            base=root/'live.json'
            args=['--no-draft','--lookup','0','--expert-profile',str(src)]
            original={'model_name':'nemochonk-X','exe':'old.exe','args':args,'args_written':args,
                      'user_args':args,'cwd':d,'env':{'STRATA_NEMO_VNNI_INT8':'1'},'port':8080}
            base.write_text(json.dumps(original)); before=base.read_bytes()
            out=root/'new.json'
            new=make_config(base,exe,out,['STRATA_POLY_PIN_WORKERS=auto'])
            self.assertEqual(base.read_bytes(),before)
            self.assertEqual(src.read_text(),'1 2 3')
            self.assertEqual(out.with_suffix('.experts.txt').read_text(),'1 2 3')
            self.assertEqual(new['args'][-1],str(out.with_suffix('.experts.txt')))
            self.assertEqual(new['args_written'],new['args'])
            self.assertEqual(new['user_args'],new['args'])
            self.assertEqual(new['env']['STRATA_POLY_PIN_WORKERS'],'auto')
            self.assertEqual(new['env']['STRATA_NEMO_VNNI_INT8'],'1')
            self.assertEqual(new['exe'],str(exe))
            with self.assertRaises(ValueError): make_config(base,exe,base,[])
            with self.assertRaises(ValueError): make_config(base,exe,out,[])
            with self.assertRaises(ValueError): make_config(base,exe,root/'bad.json',['PATH=bad'])
            with self.assertRaises(ValueError): make_config(base,exe,root/'bad.json',['STRATA_NEMO_PROFILE=1'])

if __name__=='__main__':
    unittest.main()
