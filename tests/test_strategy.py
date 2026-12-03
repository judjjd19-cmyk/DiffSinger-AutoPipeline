import unittest
from dsauto.coverage import adapt_targets, gain

class CoverageTests(unittest.TestCase):
    def test_gain_diminishes(self):
        r={"language":"en","coverage_features":{"en:phone:a":3}}
        self.assertGreater(gain(r,{},{"en:phone:a":3}),gain(r,{"en:phone:a":3},{"en:phone:a":3}))
    def test_quota_capacity(self):
        groups=[{"id":"a","language":"en","audio_description":"a"},{"id":"b","language":"en","audio_description":"b"}]
        pool=[{"language":"en","seconds":40,"scores":{"a":0.9,"b":0.1}},{"language":"en","seconds":100,"scores":{"a":0.1,"b":0.9}}]
        out=adapt_targets(pool,groups,{"a":60,"b":60},{},{})
        self.assertAlmostEqual(out["a"],40)
        self.assertAlmostEqual(out["b"],80)

if __name__=="__main__":
    unittest.main()
