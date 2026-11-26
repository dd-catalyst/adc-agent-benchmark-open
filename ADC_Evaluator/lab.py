"""Lab transport. Only the evaluator's generated inputs enter this private workdir."""
import io
import subprocess
import tarfile
from pathlib import Path

import os

REMOTE = os.environ.get('ADC_EVAL_SSH_HOST', 'adc-lab.invalid')
SCRIPT = """set -eu
umask 077
dir=$(mktemp -d "$HOME/adc_eval_XXXXXXXX")
cd "$dir"
tar xf -
csh -f run.csh > console.txt 2>&1 || :
if test -f raw/tran1.tran.tran; then
    tar cf - console.txt sim.log raw/tran1.tran.tran
elif test -f sim.log; then
    tar cf - console.txt sim.log
else
    tar cf - console.txt
fi
"""
CSH = """set here = "$cwd"
if ( $?ADC_EVAL_CSHRC ) source "$ADC_EVAL_CSHRC"
cd "$here"
$MMSIM_HOME/tools/bin/spectre -64 -format psfascii -raw raw tb.scs +log sim.log +lqtimeout 30
exit $status
"""


def simulate(directory, files):
    directory.mkdir(parents=True, exist_ok=False)
    archive = io.BytesIO()
    files = dict(files, **{'run.csh': CSH.encode()})
    with tarfile.open(fileobj=archive, mode='w') as tar:
        for name, data in files.items():
            if name not in {'run.csh','tb.scs','cells.va','encode.va','sw_ideal.va','sf_ideal.va','cmp_latch.va'}:
                raise ValueError('unsupported lab input')
            (directory/name).write_bytes(data)
            item = tarfile.TarInfo(name)
            item.size = len(data)
            tar.addfile(item,io.BytesIO(data))
    import base64
    # The lab login shell is csh; a multiline quoted sh command is not portable.
    # Decode our fixed script inside sh, leaving stdin available for the tar.
    shell = "sh -c 'eval \"$(printf %s " + base64.b64encode(SCRIPT.encode()).decode() + " | base64 -d)\"'"
    p = subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10',
                        '-o','UpdateHostKeys=no',REMOTE,shell],
                       input=archive.getvalue(),capture_output=True,timeout=360)
    if p.returncode:
        raise RuntimeError('SSH run failed: '+p.stderr.decode(errors='replace')[-500:])
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tar:
        for item in tar:
            if item.name not in {'console.txt','sim.log','raw/tran1.tran.tran'} or not item.isfile():
                raise ValueError('unexpected lab output')
            (directory/Path(item.name).name).write_bytes(tar.extractfile(item).read())
    log = directory/'sim.log'
    if not log.exists() or 'spectre completes with 0 errors' not in log.read_text(errors='replace').lower():
        raise RuntimeError('inspect retained Spectre log')

