import unittest
from dsauto.searchspace import propose, apply, final_spec
from dsauto.optimizer import rank, recovery_spec, failure
from dsauto.evaluation import style_distance

class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.overlay={"optimizer_args":{"lr":0.0006},"lr_scheduler_args":{"gamma":0.8,"step_size":5000},
                      "max_batch_frames":40000,"max_batch_size":24}
        self.spec={"kind":"diffsinger_acoustic","config":{"preset":{"goal":"check"},"overrides":{}}}
    def test_native_search(self):
        points=propose(self.overlay,2000,10)
        self.assertEqual(len(points),10)
        self.assertEqual(points,propose(self.overlay,2000,10))
        self.assertGreater(len({p["optimizer_args.lr"] for p in points}),1)
        self.assertGreater(len({p["lr_scheduler_args.gamma"] for p in points}),1)
        trial=apply(self.spec,points[0],2000,"trial","trial")
        self.assertEqual(trial["config"]["overrides"]["optimizer_args"]["lr"],0.0006)
        final=final_spec(self.spec,points[0],"final")
        self.assertEqual(final["config"]["preset"]["goal"],"full")
        self.assertNotIn("max_updates",final["config"]["overrides"])
    def test_rank_requires_comparable_metrics(self):
        with self.assertRaises(ValueError):
            rank([{"index":0,"metrics":{"val_loss":1}},{"index":1,"metrics":{"val_loss":1,"pitch":2}}])
    def test_rank_uses_measured_errors(self):
        rows=[{"index":0,"metrics":{"val_loss":1.1,"pitch":4}},{"index":1,"metrics":{"val_loss":0.9,"pitch":3}}]
        self.assertEqual(rank(rows)[0]["index"],1)
    def test_recovery_changes_settings(self):
        spec=final_spec(self.spec,propose(self.overlay,2000,1)[0],"final")
        smaller=recovery_spec(spec,"oom",1,"retry")
        self.assertEqual(smaller["config"]["overrides"]["max_batch_frames"],20000)
        self.assertEqual(spec["config"]["overrides"]["max_batch_frames"],40000)
        safe=recovery_spec(spec,"nonfinite",1,"retry")
        self.assertEqual(safe["config"]["overrides"]["optimizer_args"]["lr"],0.0003)
        self.assertEqual(safe["config"]["overrides"]["pl_trainer_precision"],"32")
        self.assertEqual(failure({"error":"No space left on device"}),"disk")
    def test_style_never_invents_unobserved_feature(self):
        self.assertIsNone(style_distance({}, {})["distance"])
        self.assertEqual(style_distance({"voiced_fraction":0.5},{"voiced_fraction":0.5})["distance"],0)

if __name__=="__main__":
    unittest.main()
