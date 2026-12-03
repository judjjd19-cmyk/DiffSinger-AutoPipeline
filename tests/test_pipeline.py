import tempfile
import unittest
from pathlib import Path
from dsauto.pipeline import original_id, freeze_split, target_config
from dsauto.readiness import evaluate, prepared_readiness

class PipelineTests(unittest.TestCase):
    def test_original_group_split(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/"wavs").mkdir()
            ids=["a"*64,"b"*64,"c"*64,"d"*64]
            for ident in ids:
                for i in (1,2):
                    (root/"wavs"/(ident+"-12345678-"+str(i).zfill(3)+".wav")).touch()
            result={"spec":{"datasets":[{"raw_data_dir":str(root)}]}}
            out=freeze_split(result)
            names=out["datasets"][0]["test_prefixes"]
            self.assertEqual(len(names),2)
            self.assertEqual(len({original_id(n) for n in names}),1)
    def test_no_phonemes_not_enough(self):
        r=prepared_readiness({"languages":["en"]},{"speakers":[],"phonemes":{}})
        self.assertEqual(r["status"],"needs_data")
    def test_no_data_gate(self):
        cfg={"languages":["en"],"selection":{"target_speaker":"s"}}
        sel={"roles":{"joint":{"selected":[],"coverage":[{"group":"g","language":"en","description":"rap","target_seconds":100,"selected_seconds":0}],"measured_coverage":{}}}}
        out=evaluate(cfg,sel,{"records":[]},("joint",))
        self.assertEqual(out["status"],"needs_data")
        self.assertTrue(any(x["code"]=="style_duration" for x in out["roles"]["joint"]["needs"]))
    def test_target_speaker_filter(self):
        cfg={"sources":[{"speaker":"s"}]}
        c,target=target_config(cfg)
        self.assertEqual(target,"s")
        self.assertTrue(c["selection"]["require_clean_vocal"])
        self.assertEqual(c["selection"]["target_speaker"],"s")

if __name__=="__main__":
    unittest.main()
