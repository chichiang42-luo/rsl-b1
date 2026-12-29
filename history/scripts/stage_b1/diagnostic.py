"""Pre-test sensitivity study. Isolated process, identical loop and disjoint keys."""
from . import train as t
from .protocol import *
import sys,traceback
class Centered(t.Model):
    def __init__(self,mode,h):
        super().__init__(mode,'mlp')
        with t.torch.no_grad():
            self.G.bias.zero_()
            self.G.weight.div_(128**.5)
def register():
    assert not (B/'audit/pixels.json').exists()
    p=B/'configs/diagnostic.json'
    lock(p,dict(time=datetime.datetime.now().astimezone().isoformat(),reason="seed42 ID diff validation 0.888 CNN / 1.025 ViT at 400; normalized z has unit total train variance but default 1->128 decoder offset has expected energy 128/3",
        change="zero G bias and divide initial G weight by sqrt(128); same samples, optimizer and steps; no substitution for primary, no change in gates",
        modes=["diff","local","Wdiff","Wtransfer","preserve","explicit","Wexplicit"],h="mlp",seeds=[42,43,44],datasets=[ID,OOD],sha=sha(__file__)))
def main():
    if sys.argv[1]=='register':return register()
    reg=read(B/'configs/diagnostic.json')
    assert sha(__file__)==reg['sha']
    t.Model=Centered
    t.specs=lambda: [(m,'centered') for m in reg['modes']]
    t.name=lambda m,h:m+'_centered'
    def freeze(p,obj):lock(p.with_name('diagnostic_'+p.name),obj)
    t.lock=freeze
    for seed in sys.argv[1:]:
        for ds in (ID,OOD):t.run(ds,int(seed))
if __name__=='__main__':
    try:main()
    except BaseException:
        with (B/'logs/failures.log').open('a',encoding='utf8') as f:traceback.print_exc(file=f)
        raise
