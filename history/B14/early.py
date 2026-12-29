"""Prepare fixed controls and independently frozen pilot runs. No decisions or model selection."""
from score import *
if not (Q/'fixed.json').exists():fixed()
for a in ARCH:
    for n in ['Init','F0','F1','F2','F3','F4']:
        if n=='Init' or (W/f'pilot_{a}_42_{n}.512.pt').exists():neural((a,42,n))
