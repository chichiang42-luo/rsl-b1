"""Generate and independently accept stage-two circle datasets (CPU, seed 42)."""
import argparse
import csv
import hashlib
import io
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from scripts.circle_render import CircleRenderer, SPLITS
from scripts.validate_dataset import read_png

V2 = "circles_v2_position"
V3 = "circles_v3_position_radius"
HOLD = "circles_radius_holdout"
NAMES = (V2, V3, HOLD)
FIELDS = ("cx", "cy", "radius")
COUNTS = dict(train=10000, val=1000, test=1000)
S = 64
CENTERS = np.arange(64) + 0.5
SUB = (np.arange(S) + 0.5) / S
YY, XX = np.indices((64, 64))


def render_circle(cx: float, cy: float, radius: float) -> np.ndarray:
    """Count covered subpixel centers in each edge pixel using horizontal spans."""
    if radius <= 0 or not (radius <= cx <= 64-radius and radius <= cy <= 64-radius):
        raise ValueError("Circle extends beyond 64x64")
    dx = np.abs(XX + .5 - cx)
    dy = np.abs(YY + .5 - cy)
    full = (dx+.5)**2 + (dy+.5)**2 <= radius**2
    touches = np.maximum(dx-.5, 0)**2 + np.maximum(dy-.5, 0)**2 <= radius**2
    y, x = np.nonzero(touches & ~full)
    rem = radius**2 - (y[:, None] + SUB - cy)**2
    width = np.sqrt(np.maximum(rem, 0))
    # Inclusive integer subpixel indices; clip the span to each native pixel.
    lo = np.ceil((cx-width)*S - .5).astype(np.int64)
    hi = np.floor((cx+width)*S - .5).astype(np.int64)
    count = np.maximum(0, np.minimum(hi, (x[:, None]+1)*S-1) - np.maximum(lo, x[:, None]*S) + 1)
    count[rem < 0] = 0
    image = full.astype(np.uint8)*255
    image[y, x] = (count.sum(axis=1)*255 + S*S//2)//(S*S)
    return image


def reference(cx, cy, radius):
    """Independent direct squared-distance predicate on each boundary subpixel."""
    xs = (np.arange(64*S) + .5).reshape(64, S)/S - cx
    ys = (np.arange(64*S) + .5).reshape(64, S)/S - cy
    xs, ys = xs**2, ys**2
    white = ys.max(1)[:, None] + xs.max(1) <= radius**2
    boundary = (ys.min(1)[:, None]+xs.min(1) <= radius**2) & ~white
    image = white.astype(np.uint8)*255
    y, x = np.nonzero(boundary)
    for offset in range(0, len(y), 32):
        row, col = y[offset:offset+32], x[offset:offset+32]
        counts = np.count_nonzero(ys[row, :, None]+xs[col, None, :] <= radius**2, axis=(1, 2))
        image[row, col] = (counts*255+2048)//4096
    return image


def draw(kind, split, rng, n):
    if kind == HOLD:
        u = rng.uniform(0., 6. if split == "test" else 13., size=n)
        r = 12+u if split == "test" else np.where(u < 7, 5+u, 11+u)
        return np.column_stack((np.full(n, 32.), np.full(n, 32.), r))
    low, high = (16,48) if kind == V2 else (20,44)
    xy = rng.uniform(low, high, (n,2))
    r = np.full(n, 10.) if kind == V2 else rng.uniform(5,18,n)
    return np.column_stack((xy, r))


def domain(kind,split,params):
    x,y,r = params.T
    if kind == HOLD:
        ok = ((r>=12)&(r<=18) if split=="test" else (((5<=r)&(r<12))|((18<r)&(r<=24))))
        return bool(np.all(ok & (x==32) & (y==32)))
    low,high=(16,48) if kind==V2 else (20,44)
    return bool(np.all((low<=x)&(x<=high)&(low<=y)&(y<=high)&
                       ((r==10) if kind==V2 else ((5<=r)&(r<=18)))))


def stats(a):
    return dict(min=float(a.min()),max=float(a.max()),mean=float(a.mean()),std=float(a.std()))


def distribution(params):
    active=[i for i in range(3) if np.ptp(params[:,i])>0]
    return dict(variables={f:stats(params[:,i]) for i,f in enumerate(FIELDS)},
                correlation_fields=[FIELDS[i] for i in active],
                pearson=np.atleast_2d(np.corrcoef(params[:,active].T)).tolist())


def write_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")


def make(root, kind, counts, seed):
    (root/"metadata").mkdir()
    renderer=CircleRenderer(64) if kind==HOLD else None
    streams=np.random.SeedSequence(seed).spawn(3)
    rngs=[np.random.Generator(np.random.PCG64(s)) for s in streams]
    originals=[draw(kind,s,g,counts[s]) for s,g in zip(SPLITS,rngs)]
    if kind==HOLD:
        needed=np.histogram(np.concatenate(originals)[:,2],bins=np.linspace(5,24,77))[0]
        if np.any(needed>renderer.bin_capacities()):
            raise ValueError("Requested radius histogram exceeds the discrete render capacity")
    seen={}
    rejected={}
    with (root/"metadata/sampling_audit.csv").open("w",newline="",encoding="utf8") as f:
        audit=csv.writer(f)
        audit.writerow(("split","filename","attempt",*FIELDS,"outcome"))
        for split,initial,rng in zip(SPLITS,originals,rngs):
            (root/split).mkdir()
            reject=Counter()
            with (root/"metadata"/(split+".csv")).open("w",newline="",encoding="utf8") as out:
                writer=csv.writer(out)
                writer.writerow(("image_id","filename",*FIELDS))
                for i,first in enumerate(initial):
                    name=f"{i:06}.png"
                    candidate=first.copy()
                    for attempt in range(10001):
                        image=(renderer.render(candidate[2]) if renderer else render_circle(*candidate))
                        encoded=io.BytesIO()
                        Image.fromarray(image).save(encoded,format="PNG")
                        encoded.seek(0)
                        with Image.open(encoded) as decoded:
                            digest=hashlib.sha256(decoded.tobytes()).digest()
                        prev=seen.get(digest)
                        audit.writerow((split,name,attempt,*candidate,prev or "accepted"))
                        if prev is None:
                            seen[digest]=split
                            (root/split/name).write_bytes(encoded.getvalue())
                            writer.writerow((name[:-4],name,*candidate))
                            break
                        reject[prev]+=1
                        if kind==HOLD:
                            left=math.floor(first[2]*4)/4
                            candidate[2]=rng.uniform(left,left+.25)
                        else:
                            candidate=draw(kind,split,rng,1)[0]
                    else:
                        raise RuntimeError(f"No unique image after 10000 retries: {split}/{name}")
            rejected[split]=dict(reject)
    cfg=dict(name=kind,counts=counts,seed=seed,size=[64,64],supersample=64,
             rng="PCG64 SeedSequence.spawn(3)",pixel_centers="(x+0.5,y+0.5)",
             fold="floor(255*coverage+0.5)",variable_fields=FIELDS,format="uint8 grayscale PNG",
             domains={"cx":[16,48],"cy":[16,48],"radius":10} if kind==V2 else
             ({"cx":[20,44],"cy":[20,44],"radius":[5,18]} if kind==V3 else
              {"cx":32,"cy":32,"train_val_radius":"[5,12) union (18,24] (weighted by length)",
               "test_radius":"[12,18]"}),
             rejected_by_previous_split=rejected,
             retries="same first-draw quarter-pixel bin" if kind==HOLD else "new independent uniform draw")
    write_json(root/"config.json",cfg)


def near(a,b):
    """Exact image L1 nearest neighbors. Block sums give a provable lower bound."""
    def blocks(batch):
        return batch.reshape(-1,8,8,8,8).sum(axis=(2,4),dtype=np.int32).reshape(-1,64)
    ba,bb=blocks(a),blocks(b)
    nn=cKDTree(ba).query(bb,k=1,p=1)[1]
    nearest=np.empty(len(b),dtype=np.int32)
    for lo in range(0,len(b),32):
        bounds=cdist(bb[lo:lo+32],ba,metric="cityblock")
        for offset,lower in enumerate(bounds):
            i=lo+offset
            img=b[i].astype(np.int16)
            upper=int(np.abs(a[nn[i]]-img).sum())
            candidates=np.flatnonzero(lower<upper)
            for j in range(0,len(candidates),64):
                dist=np.abs(a[candidates[j:j+64]]-img).sum(axis=(1,2))
                upper=min(upper,int(dist.min()))
            nearest[i]=upper
    return dict(count=len(b),min=int(nearest.min()),median=float(np.median(nearest)),
                p05=float(np.quantile(nearest,.05)),p95=float(np.quantile(nearest,.95)),
                max=int(nearest.max()),at_most_8=int(np.sum(nearest<=8)),at_most_64=int(np.sum(nearest<=64)))


def audit_data(root):
    cfg=json.loads((root/"config.json").read_text())
    kind=cfg["name"]
    report=dict(dataset=kind,passed=False,checks={},near_duplicate_metric="exact minimum sum(abs(uint8 differences)); query -> reference",splits={})
    images={}
    seen=set()
    streams=np.random.SeedSequence(cfg["seed"]).spawn(3)
    for split,stream in zip(SPLITS,streams):
        count=cfg["counts"][split]
        table=list(csv.DictReader((root/"metadata"/(split+".csv")).read_text().splitlines()))
        names=[row["filename"] for row in table]
        if names!=[f"{i:06}.png" for i in range(count)] or sorted(p.name for p in (root/split).iterdir())!=names:
            raise ValueError(f"Incorrect file set in {split}")
        params=np.array([[float(row[k]) for k in FIELDS] for row in table])
        if not domain(kind,split,params):
            raise ValueError(f"Parameter outside permitted interval in {split}")
        before=draw(kind,split,np.random.default_rng(stream),count)
        batch=np.empty((count,64,64),np.uint8)
        offsets=[]
        areas=[]
        for i,(name,(cx,cy,r)) in enumerate(zip(names,params)):
            pixels=read_png(root/split/name)
            if not np.array_equal(pixels,reference(cx,cy,r)):
                raise ValueError(f"Subpixel predicate mismatch in {split}/{name}")
            if pixels.min()!=0 or pixels.max()!=255 or not np.any((pixels>0)&(pixels<255)):
                raise ValueError(f"Pixel format error: {split}/{name}")
            d=hashlib.sha256(pixels.tobytes()).digest()
            if d in seen:
                raise ValueError(f"Decoded duplicate {split}/{name}")
            seen.add(d)
            batch[i]=pixels
            mass=float(pixels.sum())
            areas.append(mass/255-np.pi*r*r)
            offsets.append((pixels.sum(axis=0)@CENTERS/mass-cx,pixels.sum(axis=1)@CENTERS/mass-cy))
        images[split]=batch
        err=np.array(areas)
        centroid=np.linalg.norm(offsets,axis=1)
        if np.max(np.abs(err))>1 or centroid.max()>.05:
            raise ValueError("Area or centroid error outside QA tolerance (1 px² / 0.05 px)")
        changed=np.any(params!=before,axis=1)
        shift={}
        uniform={}
        for j,key in enumerate(FIELDS):
            if np.ptp(params[:,j])==0:
                continue
            left,right=np.sort(before[:,j]),np.sort(params[:,j])
            grid=np.union1d(left,right)
            shift[key]=float(np.max(np.abs(np.searchsorted(left,grid,side="right")-np.searchsorted(right,grid,side="right")))/count)
            if kind==HOLD:
                u=(right-12)/6 if split=="test" else np.where(right<12,right-5,right-11)/13
            else:
                bounds=cfg["domains"][key]
                u=(right-bounds[0])/(bounds[1]-bounds[0])
            uniform[key]=float(max(np.max(np.arange(1,count+1)/count-u),np.max(u-np.arange(count)/count)))
        report["splits"][split]=dict(images=count,duplicates=0,initial=distribution(before),final=distribution(params),
            changed_after_first_draw=int(changed.sum()),max_empirical_cdf_change=shift,uniform_cdf_distance=uniform,
            rejected_candidates=sum(cfg["rejected_by_previous_split"][split].values()),
            area=dict(mean_signed_px2=float(err.mean()),mae_px2=float(np.abs(err).mean()),
                      rmse_px2=float(np.sqrt(np.mean(err**2))),max_abs_px2=float(np.max(np.abs(err)))),
            centroid=dict(mean_error_px=float(centroid.mean()),max_error_px=float(centroid.max()),
                          rmse_px=float(np.sqrt(np.mean(centroid**2)))))
        if kind==HOLD and split=="test":
            report["splits"][split]["interior_13_17_count"]=int(np.sum((params[:,2]>=13)&(params[:,2]<=17)))
    report["cross_split_nearest"]={f"{query}_to_{ref}":near(images[ref],images[query])
        for ref,query in (("train","val"),("train","test"),("val","test"))}
    report["unique_pixel_hashes"]=len(seen)
    report["cross_split_duplicate_pairs"]=0
    report["checks"]=dict(full_pixel_reference="all images verified",parameter_bounds="pass",
            file_mapping="pass",area_abs_tolerance_px2=1.,centroid_tolerance_px=.05,placement="fully inside")
    report["passed"]=True
    write_json(root/"validation_report.json",report)
    rng=np.random.default_rng(42)
    preview=Image.new("L",(8*65-1,8*65-1),96)
    for i,index in enumerate(rng.choice(len(images["train"]),min(64,len(images["train"])),replace=False)):
        preview.paste(Image.fromarray(images["train"][index]),(i%8*65,i//8*65))
    (root/"previews").mkdir(exist_ok=True)
    preview.save(root/"previews/samples.png")
    return report


def build(kind, parent, counts=COUNTS, seed=42):
    parent.mkdir(exist_ok=True,parents=True)
    destination=parent/kind
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=parent,prefix=".stage2-") as tmp:
        root=Path(tmp)/kind
        root.mkdir()
        make(root,kind,counts,seed)
        print(f"{kind}: written, validating", flush=True)
        result=audit_data(root)
        root.rename(destination)
    print(f"{kind}: accepted, {result['unique_pixel_hashes']} unique images",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=NAMES,nargs="+",default=NAMES)
    parser.add_argument("--parent",type=Path,default=Path("data"))
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    for name in args.dataset:
        build(name,args.parent,seed=args.seed)
