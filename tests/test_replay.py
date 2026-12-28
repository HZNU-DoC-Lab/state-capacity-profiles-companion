import sys,unittest,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ["pandas","scipy","statsmodels","sklearn"]),"Install statistical dependencies")
class Replay(unittest.TestCase):
    def test_families(self):
        from scripts.check_seeds import check
        from scripts.check_sources import check as sources
        check()
        sources()

    def test_schedule(self):
        import numpy as np
        from state_profiles.human.ha_prediction import splits
        g=np.repeat(np.arange(7),3)
        folds=list(splits(g))
        self.assertEqual(len(folds),5)
        self.assertEqual(sorted(i for _,b in folds for i in b),list(range(len(g))))
        for a,b in folds:self.assertFalse(set(g[a])&set(g[b]))

    def test_permutation_blocks(self):
        import pandas as pd
        from state_profiles.human.physiology import layout
        d=pd.DataFrame(dict(dataset="A",subject=[i//4 for i in range(24)],task="t",
                            session=[0,0,1,1]*5+[0,0,2,2],x=range(24),y=range(24)))
        _,blocks,_=layout(d,"x","y")
        self.assertEqual(list(map(len,blocks)),[5])
        self.assertEqual(list(blocks[0][1]),[4,5,6,7])

    def test_bootstrap(self):
        from state_profiles.human.external import inference
        import numpy as np
        r=inference(1.,np.array([0.,1.,2.,np.nan]),3)
        self.assertEqual(r["draws"],3)
        self.assertEqual(r["p"],.75)
