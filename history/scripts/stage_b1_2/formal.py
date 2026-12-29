"""Filesystem-only amendment before confirmation. Windows ignores case in paths."""
from . import learn,register
from .learn import *
def filekey(j):
    return '_'.join(map(str,('DownstreamGap',*j[1:]) if j[0]=='Gap' else j))
learn.key=register.key=filekey
if __name__=='__main__':
    assert len(set(filekey(j).casefold() for j in jobs()))==len(list(jobs()))
    lock(O/'audit/amendment.json',dict(reason='Windows case collision between Gap (fixed encoder) and gap (independent encoder). Checkpoint job assertion halted phase 6. Resume under DownstreamGap filename; no change in data, matrix, losses, steps, criteria or job identities. Power seal named power_fit to distinguish from parameter JSON. Use locations() in visual.encoder for all weight paths, not the unused base.network helper.',source=sha(SRC/'formal.py')))
    for f in CP.glob('*.pt'):
        cp=torch.load(f,weights_only=True)
        target=CP/(filekey(cp['cfg']['job'])+'.pt')
        if f!=target:
            assert not target.exists() and cp['cfg']['job'][0]=='Gap'
            f.rename(target)
    register.run()
    seal('paths',[O/'audit/amendment.json',SRC/'formal.py',D/'freeze.json'])
