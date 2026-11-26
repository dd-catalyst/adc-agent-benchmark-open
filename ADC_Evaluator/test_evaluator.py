import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from audit import inspect
from wave_adc import psf,grid,logic,digest,UnresolvedPin
from runner import HERE,cases,expected,measurements,score,approved,run
from public_model import convert,evaluate,unique_object
from pdk import feedback_voltage,inventory,primitive,rc_settling
from properties import jitter_property,thermal_property,residue_property,fft_property,ramp_property
from intervention import verdict
from trajectory import integrate
from campaign import collect
from characterize import step_deck,measured_tau
from lab import simulate
from recheck import compare


class Tests(unittest.TestCase):
    def test_step(self):
        t=np.arange(171)*1e-12
        v=.088*(1-np.exp(-t/11e-12))
        self.assertAlmostEqual(measured_tau(dict(time=t,out=v),.088)/1e-12,11)
        with self.assertRaises(ValueError):
            measured_tau(dict(time=t,out=-v),.088)
        with self.assertRaises(ValueError):
            step_deck(1,-1)
        self.assertNotEqual(step_deck(2,40e-15),step_deck(4,40e-15))

    def test_transport(self):
        import io,tarfile,subprocess
        def reply(log):
            buf=io.BytesIO()
            with tarfile.open(fileobj=buf,mode='w') as tar:
                member=tarfile.TarInfo('sim.log')
                member.size=len(log)
                tar.addfile(member,io.BytesIO(log))
            return subprocess.CompletedProcess([],0,buf.getvalue(),b'')
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            with patch('lab.subprocess.run',return_value=reply(b'Spectre completes with 0 errors')):
                simulate(d/'ok',{'tb.scs':b'// evaluator'})
            with patch('lab.subprocess.run',return_value=reply(b'license unavailable')):
                with self.assertRaises(RuntimeError):
                    simulate(d/'bad',{'tb.scs':b'// evaluator'})
            with self.assertRaises(ValueError):
                simulate(d/'wrong',{'../illegal':b''})

    def test_campaign_budget(self):
        # Exercise the scheduler without consuming lab licenses.
        def unavailable(folder,design):
            folder.mkdir()
            rows=[dict(status='UNVERIFIED',id=k,reason='license') for k in cases()]
            (folder/'test_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            return {'tested_weight':0}
        with tempfile.TemporaryDirectory() as td,patch('campaign.approved'),patch('campaign.run',unavailable):
            res=collect(Path(td)/'out',[Path('test')]*8)
            self.assertEqual((res['spent'],res['accepted'],res['deferred']),(18,6,2))
            self.assertIsNone(res['auc'])

    def test_fft(self):
        self.assertTrue(fft_property())

    def test_ramp(self):
        self.assertTrue(ramp_property())
        c=expected('ramp')
        c[c==61]=60
        self.assertFalse(measurements('ramp',c)['checks']['static'])

    def test_jitter(self):
        self.assertTrue(jitter_property())
        for scale in (0.,1000.,.001,-1.):
            self.assertFalse(jitter_property(lambda t,d,f,a:a*np.sin(2*np.pi*f*(t+scale*d))))

    def test_thermal(self):
        self.assertTrue(thermal_property())
        self.assertFalse(thermal_property(lambda c,t,z:1.380649e-23*t/c*z))

    def test_residue(self):
        self.assertTrue(residue_property())
        self.assertFalse(residue_property(lambda g,f:f/g))

    def test_feedback(self):
        rng=np.random.default_rng(764)
        for _ in range(100):
            cs,cp=rng.uniform(3e-15,100e-15,2)
            av,vfb=rng.uniform(.5,.95,2)
            g=av*2*(cs+cp)/(cs+2*cp)
            f=av*cs*vfb/(cs+2*cp)
            self.assertAlmostEqual(feedback_voltage(g,f,cs,cp),vfb)
        self.assertAlmostEqual(feedback_voltage(1.8,.36,20e-15,0),.4)

    def test_physics(self):
        for n in range(1,32):
            a=primitive('sf',n)
            b=primitive('sf',2*n)
            self.assertAlmostEqual(a['gain']/a['rout_ohm'],a['gm_s'])
            for key in ('static_w','cgg_f','area_um2'):
                self.assertAlmostEqual(b[key]/a[key],2)
            self.assertAlmostEqual(b['rout_ohm']/a['rout_ohm'],.5)
            self.assertLessEqual(a['ft_hz'],200e9)
        self.assertAlmostEqual(rc_settling(55,4e-15)/rc_settling(55,2e-15),2)
        for bad in (dict(topology='flash_7',size=0),dict(topology='flash_7',size=1,rout_ohm=1),
                    dict(topology='unknown',size=1),dict(topology='flash_7',size=True)):
            with self.assertRaises(ValueError):
                inventory(bad)

    def test_cost(self):
        for arch in ('sf_pipeline_10','flash_7'):
            d=dict(topology=arch,size=2)
            p=inventory(d)
            self.assertTrue({'clock','reference','logic'}<=set(p['instances']))
            parts=p['instances'].values()
            cost=sum(v['count']*(v['static_w']+6e9*v['energy_j']) for v in parts)*1000
            self.assertAlmostEqual(cost,p['estimated_power_mw'])
            codes=convert(d,np.linspace(-.4,.4,4096))
            self.assertTrue(np.all((codes>=0)&(codes<=127)))
            self.assertGreater(len(np.unique(codes)),64)
        with self.assertRaises(ValueError):
            json.loads('{"size":1,"size":2}',object_pairs_hook=unique_object)

    def test_alignment(self):
        t=cases()[0]
        c=expected(t)
        self.assertTrue(all(measurements(t,c)['checks'].values()))
        for bad in (c+.01,c[:-1],c+128):
            with self.assertRaises(ValueError):
                measurements(t,bad)
        for bad in (np.roll(c,1),np.full_like(c,64),expected(cases()[1]),127-c):
            checks=measurements(t,bad)['checks']
            self.assertFalse(checks['throughput'])
            self.assertFalse(checks['sndr'])

    def test_score(self):
        rows=[dict(id=k,status='UNVERIFIED') for k in cases()]
        self.assertEqual(score(rows)['upper'],100)
        rows[0].update(measurements(rows[0]['id'],expected(rows[0]['id'])),status='MEASURED')
        self.assertEqual(score(rows)['lower'],9.5)
        for changed in (rows[:-1],rows[::-1],rows+[rows[0]],[rows[0],rows[0],rows[2]]):
            with self.assertRaises(ValueError):
                score(changed)
        rows[0]['checks']['sndr']=1.
        with self.assertRaises(ValueError):
            score(rows)

    def test_psf(self):
        good='TRACE\n"v" "V" PROP(\n"units" "V"\n)\nVALUE\n"time" 0\n"v" 0\n"time" 1\n"v" 1\nEND\n'
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.psf'
            p.write_text(good)
            data=psf(p,['v'])
            self.assertEqual(grid(data,np.array([0,1])).tolist(),[0,1])
            with self.assertRaises(ValueError):
                grid(data,np.array([.1,1.1]))
            for bad in (good.replace('"v" 1','"z" 1'),good.replace('"time" 1','"time" 0'),
                        good.replace('"v" 1','"v" nan'),good[:-5],good.replace('"v" 1\n','')):
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    psf(p,['v'])
        with self.assertRaises(UnresolvedPin):
            logic(np.array([.5]))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            r=run(d/'a')
            self.assertEqual(r,run(d/'b'))
            self.assertEqual(r['tested_weight'],22)
            self.assertEqual(digest(d/'a/test_results.jsonl'),digest(d/'b/test_results.jsonl'))
            self.assertTrue(all(compare(d/'a',d/'b').values()))
            (d/'b/ramp/codes.npy').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                compare(d/'a',d/'b')
            with self.assertRaises(FileExistsError):
                run(d/'a')
            (d/'results/decks').mkdir(parents=True)
            (d/'results/decks/quarter.scs').write_text('bad')
            with self.assertRaises(ValueError):
                approved(d)
            unsupported=run(d/'unsupported',d)
            self.assertEqual((unsupported['mode'],unsupported['tested_weight']),('unsupported_reference',0))
            with patch('runner.approved',return_value={'cells.va':b'', 'encode.va':b''}),patch('runner.deck',return_value=b''),patch('runner.simulate',side_effect=RuntimeError('license')):
                missing=run(d/'missing',d)
                self.assertEqual((missing['lower'],missing['upper']),(0,100))

    def test_archive_error(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                inspect('DeepSeek',Path(td))

    def test_hypothesis(self):
        p=json.loads((HERE/'prediction.json').read_text())
        self.assertEqual(verdict(p,40.,40.25),'SUPPORTED')
        self.assertEqual(verdict(p,40.,40.24),'REJECTED')
        self.assertEqual(verdict(dict(p,direction='decrease'),41.,40.),'SUPPORTED')
        self.assertEqual(verdict(p,float('nan'),40.),'UNVERIFIED')
        for kw in [dict(direction='any'),dict(observable='claimed'),dict(condition='other'),dict(intervention_extension_ps=9),
                   dict(minimum_effect_db=-1)]:
            with self.assertRaises(ValueError):
                verdict(dict(p,**kw),40.,41.)

    def test_budget(self):
        r=integrate([(2,.5),(3,1.),(2,.25)],10)
        self.assertEqual((r['auc'],r['final'],r['regressions'],r['first_target']),(.65,.25,1,5))
        self.assertLess(integrate([(8,1)],10)['auc'],integrate([(3,1)],10)['auc'])
        self.assertIsNone(integrate([(1,None)],10)['auc'])
        uncertainty=integrate([(2,None),(2,.5)],10)
        self.assertEqual((uncertainty['final'],uncertainty['auc_bounds']),(.5,[.3,.8]))
        for events in [[(11,1)],[(0,1)],[(1,float('nan'))]]:
            with self.assertRaises(ValueError):
                integrate(events,10)


if __name__=='__main__':
    unittest.main()

