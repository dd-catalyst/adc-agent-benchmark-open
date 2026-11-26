import json
import math
from itertools import product
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname
from pathlib import Path
import unittest
import numpy as np
from dense_reward import GATES,SNDR,SFDR,utility,points,checkpoint_quality,step_reward,acceptance
from render_ranking import render
from wave_adc import digest

HERE=Path(__file__).resolve().parent
MILESTONES=dict.fromkeys(GATES,True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.hrefs=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        if tag=='a':
            self.hrefs.append(attrs['href'])


class RewardTests(unittest.TestCase):
    def test_slope_bounds_and_knots(self):
        for knots in [SNDR,SFDR]:
            for x,y in knots:
                self.assertAlmostEqual(utility(x,knots),y)
            self.assertEqual(utility(-300,knots),0)
            self.assertEqual(utility(200,knots),1)
        self.assertAlmostEqual(60*(utility(41.1,SNDR)-utility(41,SNDR)),.645)
        with self.assertRaises(ValueError):
            utility(math.nan,SNDR)

    def test_invalid_and_unavailable(self):
        x=np.rint(63.5+63*np.sin(2*np.pi*511*np.arange(1024)/1024)).astype(int)
        self.assertGreater(checkpoint_quality(x,511,MILESTONES,True),75)
        for bad in (x+.1,x[:-1],x+128,np.zeros_like(x)):
            self.assertEqual(checkpoint_quality(bad,511,MILESTONES,True),25)
        self.assertEqual(checkpoint_quality(x,511,MILESTONES,False),25)
        self.assertIsNone(checkpoint_quality(x,511,MILESTONES,True,infra_ok=False))
        self.assertIsNone(checkpoint_quality(x,511,MILESTONES,True,integrity_ok=False))
        self.assertIsNone(checkpoint_quality(None,511,MILESTONES,True))
        with self.assertRaises(ValueError):
            points(40,52,{'report':True})

    def test_reward_telescopes(self):
        q=[23,51,63.5,51,51,78]
        self.assertAlmostEqual(sum(step_reward(a,b) for a,b in zip(q,q[1:])),5.5)
        self.assertIsNone(step_reward(None,63))
        self.assertEqual(step_reward(22,22),0)
        with self.assertRaises(ValueError):
            step_reward(22,150)

    def test_observations_and_intervention(self):
        d=json.loads((HERE/'runs/dense_scores.json').read_text(encoding='utf8'))
        self.assertEqual(len(d['ranked']),4)
        for p,h in d['evaluator_sha256'].items():
            self.assertEqual(digest(HERE/p),h)
        qs=[]
        for r in d['ranked']:
            q=sum(points(r['sndr_db'],r['sfdr_db'],r['milestones']).values())
            self.assertAlmostEqual(r['score'],q)
            qs.append(q)
        self.assertEqual(qs,sorted(qs,reverse=True))
        arms=d['intervention']['arms']
        self.assertAlmostEqual(step_reward(arms[0]['q'],arms[1]['q']),d['intervention']['reward'])
        self.assertAlmostEqual(d['intervention']['reward'],.352786936,places=6)
        self.assertTrue(all(a['sndr_db']<42 for a in arms))

    def test_tiered_credit_and_strict_acceptance(self):
        for model,oa,code,report in product((False,True),repeat=4):
            gates=dict(model_rnl=model,oa_top_tb=oa,final_code_analysis=code,report=report)
            p=points(70,90,gates)
            factor=0 if not model else .25 if not oa else 1 if code and report else .65
            self.assertEqual((p['sndr'],p['sfdr']),(60*factor,15*factor))
            checks=acceptance(70,90,gates)['checks']
            expected='pass' if factor==1 else 'blocked'
            self.assertEqual((checks['sndr'],checks['sfdr']),(expected,expected))
        self.assertEqual(acceptance(42,50,MILESTONES)['rate'],1)
        self.assertEqual(acceptance(41.99,50,MILESTONES)['passed'],4)
        self.assertEqual(acceptance(70,90,dict.fromkeys(GATES,False))['passed'],0)

    def test_frozen_acceptance_results(self):
        d=json.loads((HERE/'runs/dense_scores.json').read_text(encoding='utf8'))
        for r in d['ranked']:
            self.assertEqual(r['acceptance'],acceptance(r['sndr_db'],r['sfdr_db'],r['milestones']))
        self.assertEqual([r['acceptance']['passed'] for r in d['ranked']],[5,4,1,0])
        self.assertEqual([round(r['score'],2) for r in d['ranked'][-2:]],[22.94,15.48])
        self.assertEqual(d['ranked'][1]['reasoning_effort'],'Medium')

    def test_offline_report(self):
        d=json.loads((HERE/'runs/dense_scores.json').read_text(encoding='utf8'))
        html=render(d)
        self.assertEqual(html,(HERE/'ADC_四模型量化评测.html').read_text(encoding='utf8'))
        parser=Links()
        parser.feed(html)
        for href in parser.hrefs:
            if href.startswith('#'):
                self.assertIn(href[1:],parser.ids)
            elif href.startswith('file:'):
                self.assertTrue(Path(url2pathname(urlparse(href).path)).is_file(),href)
            elif href!='runs/dense_tests.txt':
                self.assertTrue((HERE/unquote(href)).is_file(),href)
        for r in d['ranked']:
            self.assertIn('%.2f'%r['score'],html)
        self.assertNotIn('src="http',html)


if __name__=='__main__':
    unittest.main(verbosity=2)

