import unittest
import numpy as np
from score import evaluate, demo, fft_metrics, code_valid, ramp_metrics, trace_metrics, jitter_check

class Tests(unittest.TestCase):
    def test_demo(self):
        r=evaluate(demo()); self.assertEqual(r['status'],'UNVERIFIED'); self.assertIsNone(r['score'])
        self.assertGreater(r['metrics']['197']['sndr_db'],42)
        self.assertEqual(r['metrics']['ramp']['missing_codes'],[])
    def test_noninteger_and_out_of_range(self):
        self.assertFalse(code_valid([0.5]*32)); self.assertFalse(code_valid([128]*32))
    def test_missing_code(self):
        r=ramp_metrics(np.repeat(np.r_[0:64,65:128],32)); self.assertEqual(r['missing_codes'],[64])
    def test_bad_jitter(self):
        j=demo()['jitter']; j['sampled_v']=(j['amplitude_v']*np.sin(2*np.pi*j['fin_hz']*np.asarray(j['t_s']))).tolist()
        self.assertFalse(jitter_check(j)['pass'])
    def test_auc_early_vs_late(self):
        def t(x): return trace_metrics({'budget':10,'events':[{'used':x,'quality':1}], 'final_quality':1})[0]
        self.assertGreater(t(1),t(9))
    def test_invalid_output_gate(self):
        d=demo(); d['tones'][0]['codes']=[.5]*1024; r=evaluate(d)
        self.assertEqual(r['status'],'NOT_PASS'); self.assertEqual(r['gates']['output_codes'],.5)
    def test_unknown_not_pass(self):
        r=evaluate({}); self.assertEqual(r['tested_points'],0); self.assertEqual(r['score_upper_bound'],100)
        self.assertIsNone(r['score'])

if __name__=='__main__': unittest.main()
