"""Strict reader for the scalar, ordered PSF ASCII transient subset used in this lab."""
from array import array
from pathlib import Path
import hashlib
import re
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def psf(path, wanted):
    names = []
    columns = {name: array('d') for name in ['time'] + list(wanted)}
    with Path(path).open('rb') as f:
        if not any(line.strip() == b'TRACE' for line in f):
            raise ValueError('missing TRACE')
        for line in f:
            if line.strip() == b'VALUE':
                break
            m = re.fullmatch(rb'"([^"]+)"\s+"[^"]+"( PROP\()?', line.strip())
            if not m:
                raise ValueError('unsupported TRACE')
            names.append(m[1].decode())
            if m[2]:
                for prop in f:
                    if prop.strip() == b')':
                        break
                    if not re.fullmatch(rb'"[^"]+"\s+"[^"]+"', prop.strip()):
                        raise ValueError('unsupported TRACE property')
        if len(set(names)) != len(names) or 'time' in names or set(wanted) - set(names):
            raise ValueError('ambiguous or absent signals')
        layout = [(('"'+s+'"').encode(), columns.get(s)) for s in ['time'] + names]
        pos = 0
        for line in f:
            if line.strip() == b'END':
                break
            key, val = line.split()
            expected, col = layout[pos]
            if key != expected:
                raise ValueError('signal order or sample length')
            if col is not None:
                col.append(float(val))
            pos = (pos + 1) % len(layout)
        else:
            raise ValueError('truncated PSF')
        if pos or f.read().strip():
            raise ValueError('incomplete sample or trailing records')
    data = {name: np.asarray(col) for name, col in columns.items()}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError('nonfinite samples')
    if len(data['time']) < 2 or not np.all(np.diff(data['time']) > 0):
        raise ValueError('invalid time axis')
    return data


def grid(data, times, tol=1e-13):
    t = data['time']
    i = np.searchsorted(t, times)
    right = np.minimum(i, len(t)-1)
    left = np.maximum(i-1, 0)
    ix = np.where(abs(t[left]-times) < abs(t[right]-times), left, right)
    if np.max(abs(t[ix]-times)) > tol or np.any(np.diff(ix) != 1):
        raise ValueError('missing or off-grid strobe')
    return ix


class UnresolvedPin(ValueError):
    """Trusted output pin did not reach either permitted logic level."""


def logic(v):
    if not np.all(((v >= -.1) & (v <= .1)) | ((v >= .9) & (v <= 1.1))):
        raise UnresolvedPin('unresolved logic level')
    return (v > .5).astype(int)

