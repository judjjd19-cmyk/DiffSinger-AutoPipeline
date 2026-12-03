import unittest
from dsauto.agent import validate
from dsauto.select import allocate

class SelectionTests(unittest.TestCase):
    def test_plan_requires_all_languages(self):
        cfg={"languages":["en","ko"],"budget_hours":1}
        obj={"groups":[{"id":"a","language":"en","audio_description":"singing","weight":1}],"search_queries":[],"exclusions":[]}
        with self.assertRaises(ValueError):
            validate(obj,cfg)

    def test_allocate_unique_and_role_specific(self):
        def row(id,lang,roles):
            return {"id":id,"language":lang,"roles":roles,"seconds":10,"rms":0.1,
                    "near_clip_fraction":0,"scores":{"rap":0.8,"sing":0.3},"clean_vocal":True}
        recs=[row("a","en",["acoustic","variance"]),row("b","en",["variance"]),row("c","ko",["acoustic","variance"])]
        groups=[{"id":"r","language":"en","audio_description":"rap","target_seconds":20},
                {"id":"s","language":"ko","audio_description":"sing","target_seconds":10}]
        picked,coverage=allocate(recs,groups,[],"joint",{})
        self.assertEqual({p["id"] for p in picked},{"a","c"})
        self.assertEqual(coverage[0]["missing_seconds"],10)
        picked,_=allocate(recs,groups,[],"variance",{})
        self.assertEqual({p["id"] for p in picked},{"a","b","c"})

if __name__=="__main__":
    unittest.main()
