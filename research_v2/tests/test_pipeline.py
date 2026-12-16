import unittest
import numpy as np
import pandas as pd
from benchmark import simulate,features,snapshot,fit_aft,residual_moments,maturity_masks,block_diagnostic
class TestPipeline(unittest.TestCase):
    def setUp(self): self.d,self.ops=simulate(220,42,'single')
    def test_future_invariance(self):
        d=self.d['A']; cutoff=181; changed=d.copy(); mask=changed.gate_out>cutoff
        changed.loc[mask,'gate_out']+=10;changed.loc[mask,'ttt']+=600
        f,_,_=features(d,self.ops,'A',220); g,_,_=features(changed,self.ops,'A',220)
        for name in f:
            if name!='oracle': np.testing.assert_allclose(f[name][:cutoff],g[name][:cutoff],equal_nan=True)
        self.assertFalse(np.array_equal(f['oracle'][cutoff-1],g['oracle'][cutoff-1]))
    def test_snapshot_censor(self):
        d=self.d['A']; v=snapshot(d,160);self.assertTrue((v.gate_in<160).all());self.assertTrue((v.obs<=(160-v.gate_in)*60+1e-10).all());self.assertNotIn('gate_out',v.columns)
    def test_residual_support(self):
        e=np.array([5,20,100,600]);mean,var=residual_moments(np.log(80),.5,e);self.assertTrue((mean>=e).all());self.assertTrue((var>=0).all())
    def test_label_availability(self):
        t=np.arange(220); m=t+2.;m[170]=250;tr,te=maturity_masks(t,m,200,220);self.assertFalse(tr[170]);self.assertFalse(tr[199]);self.assertTrue(te[200]);self.assertFalse(te[-1])
    def test_cohort_identity(self):
        f,_,_=features(self.d['A'],self.ops,'A',220);t=180; l=1;d=self.d['A'];x=d[d.cohort==t-l];e=(t+1-x.gate_in)*60;np.testing.assert_allclose(f['cohort'][t,l,0],np.minimum(e,x.ttt).mean())
    def test_no_forced_lag(self):
        d=np.zeros((60,4));g=np.zeros(60);*_,s,n=block_diagnostic(d,g,1);self.assertEqual(n,0);self.assertEqual(s,'')
if __name__=='__main__': unittest.main()
