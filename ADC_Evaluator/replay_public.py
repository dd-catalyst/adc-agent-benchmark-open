"""Recompute the four published scores from the released final 7-bit codes."""
import json
from pathlib import Path
import numpy as np
from baseline.score import fft_metrics
from dense_reward import points

HERE = Path(__file__).resolve().parent


def replay():
    ranked = json.loads((HERE / 'runs/dense_scores.json').read_text(encoding='utf8'))['ranked']
    for row in ranked:
        model = row['model']
        codes = np.loadtxt(str(HERE.parent / 'agents' / model / 'final_codes.csv'), skiprows=1)
        if codes.shape != (1024,):
            raise ValueError('Expected 1024 samples for ' + model)
        measurements = fft_metrics(codes, row['bin'])
        sn, sf = measurements['sndr_db'], measurements['sfdr_db']
        total = sum(points(sn, sf, row['milestones']).values())
        if not np.allclose([sn, sf, total], [row['sndr_db'], row['sfdr_db'], row['score']], rtol=0, atol=1e-7):
            raise ValueError('Published values differ for ' + model)
        print(f'{model:8s}  SNDR {sn:5.2f} dB  SFDR {sf:5.2f} dB  score {total:5.2f}/100')


if __name__ == '__main__':
    replay()
