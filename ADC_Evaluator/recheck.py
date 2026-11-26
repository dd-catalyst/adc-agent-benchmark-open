"""Check a pair of private runner ledgers and compare exact final code vectors."""
import argparse
import json
from pathlib import Path
import numpy as np
from runner import cases,measurements
from wave_adc import digest


def compare(first,second):
    vectors=[]
    for root in [first,second]:
        rows=[json.loads(s) for s in (root/'test_results.jsonl').read_text().splitlines()]
        if [r['id'] for r in rows]!=cases():
            raise ValueError('different case manifest')
        output={}
        for r in rows:
            case=r['id']
            if r['status']!='MEASURED':
                raise ValueError('incomplete replay')
            for name,expected in r['files'].items():
                if Path(name).name!=name or digest(root/case/name)!=expected:
                    raise ValueError('bad artifact digest '+case)
            codes=np.load(str(root/case/'codes.npy'),allow_pickle=False)
            m=measurements(case,codes)
            if m['metrics']!=r['metrics'] or m['checks']!=r['checks']:
                raise ValueError('changed score ledger')
            output[case]=codes
        vectors.append(output)
    return {k:bool(np.array_equal(vectors[0][k],vectors[1][k])) for k in cases()}


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('first',type=Path)
    a.add_argument('second',type=Path)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    args.out.write_text(json.dumps(compare(args.first,args.second),indent=2))

