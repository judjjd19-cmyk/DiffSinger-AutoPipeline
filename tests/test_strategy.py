import unittest
from dsauto.coverage import adapt_targets, gain
from dsauto.strategy import recommend
from dsauto.experiments import choose, candidates

class StrategyTests(unittest.TestCase):
    def test_hardware_precision(self):
        hw={"device":"cuda:0","free_bytes":12*2**30,"precision":"16-mixed"}
        coverage={"selected":[{"seconds":2000}],"coverage":[{"missing_seconds":12}]}
        result=recommend({}, "joint",hw,coverage)
        self.assertEqual(result["settings"]["overrides"]["pl_trainer_precision"],"16-mixed")
        self.assertEqual(result["settings"]["preset"]["gpu_gb"],12)
        self.assertTrue(result["settings"]["resources"]["auto_batch"])
    def test_gain_diminishes(self):
        r={"language":"en","coverage_features":{"en:phone:a":3}}
        self.assertGreater(gain(r,{},{"en:phone:a":3}),gain(r,{"en:phone:a":3},{"en:phone:a":3}))
    def test_quota_capacity(self):
        groups=[{"id":"a","language":"en","audio_description":"a"},{"id":"b","language":"en","audio_description":"b"}]
        pool=[{"language":"en","seconds":40,"scores":{"a":0.9,"b":0.1}},{"language":"en","seconds":100,"scores":{"a":0.1,"b":0.9}}]
        out=adapt_targets(pool,groups,{"a":60,"b":60},{},{})
        self.assertAlmostEqual(out["a"],40)
        self.assertAlmostEqual(out["b"],80)
    def test_no_fake_acoustic_scores(self):
        rows=[{"index":0,"status":"done","val_loss":1.0}]
        self.assertEqual(choose(rows,"diffsinger_acoustic")["action"],"collect_evaluation")
        self.assertEqual(choose(rows,"diffsinger_variance")["index"],0)
    def test_candidates_require_holdout(self):
        with self.assertRaises(ValueError):
            candidates({"kind":"diffsinger_variance","config":{"datasets":[{}]}},0.001,[1.0])
    def test_candidates_change_lr_only(self):
        spec={"kind":"diffsinger_variance","config":{"datasets":[{"test_prefixes":["fixed"]}]}}
        out=candidates(spec,0.001,[0.5,2.0])
        self.assertEqual(out[0]["config"]["overrides"]["optimizer_args"]["lr"],0.0005)
        self.assertEqual(out[1]["config"]["overrides"]["optimizer_args"]["lr"],0.002)
        self.assertNotIn("overrides",spec["config"])

if __name__=="__main__":
    unittest.main()
