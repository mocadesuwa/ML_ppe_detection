"""Offline eye-region fallback for two-stage PPE. Never changes production weights."""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import ppe_two_stage_yolo as a

OUT = a.WORK / 'direct_eye_v1'
DS = OUT / 'dataset'
FACE = a.ROOT / 'weights/yolov8n-face.onnx'
CLS = a.ROOT / 'weights/goggles-yolo11n-cls.pt'
INIT = a.ROOT / 'weights/yolo11n.pt'
MANIFEST = a.WORK / 'crop_manifest.json'
DIGESTS = {
    FACE: 'fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046',
    CLS: 'bfe419da8b943a689a87a64d531e5daab2cc14e547b0b00626112ea400d68dc5',
    INIT: '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1',
}

# Hand-reviewed eye regions in percent of each reference head, in crop_manifest order.
# The list is bound to the audited manifest fingerprint. '-' means not annotated.
EYES = """4,35,38,62 6,38,69,63 5,39,83,66 26,26,99,53 21,31,83,72 8,51,72,80 7,37,91,68 8,43,68,71 11,21,83,61 6,47,83,76
6,45,60,70 45,51,83,73 44,47,96,71 12,33,96,58 4,24,79,65 5,26,75,62 8,31,99,65 28,24,99,66 10,30,73,74 12,28,91,68
2,24,88,70 15,37,98,66 6,22,80,67 8,34,88,73 10,36,87,61 14,44,80,81 14,40,82,68 6,27,86,64 8,39,69,64 -
3,47,70,81 14,50,87,78 10,39,98,72 21,37,87,64 28,40,90,73 8,29,86,71 0,27,66,57 14,28,86,68 10,36,86,76 11,38,76,70
42,45,85,71 26,42,77,70 30,42,88,73 19,37,70,63 16,30,78,65 27,46,86,72 22,49,81,78 9,29,83,80 17,32,77,56 35,35,83,67
41,32,95,67 1,22,76,53 10,29,72,59 7,21,70,55 4,43,77,75 22,44,87,69 - - 9,41,83,74 15,42,72,68
8,33,91,60 6,32,98,59 6,45,94,73 49,27,95,59 8,21,84,71 16,34,88,61 3,38,81,67 8,35,83,82 4,11,69,57 23,28,99,62
5,15,71,56 53,40,91,67 11,43,79,80 4,29,52,62 5,41,95,68 10,27,63,67 3,32,91,64 31,29,94,59 0,47,60,79 34,36,96,72
13,28,93,62 7,34,78,67 3,32,65,60 5,29,73,77 34,24,92,55 43,30,88,63 14,45,90,75 5,36,85,68 3,27,76,59 19,35,66,58
5,35,74,62 34,33,78,64 12,44,65,73 29,34,95,61 35,39,93,70 20,29,93,80 - 22,31,87,54 9,43,82,78 19,27,87,63
9,43,56,76 43,48,92,77 6,28,89,61 11,34,88,69 10,24,94,58 1,34,61,63 20,44,91,81 0,35,67,65 52,39,95,70 26,36,79,70
7,50,78,81 0,33,32,58 23,33,90,66 20,44,85,71 16,35,93,64 30,31,96,61 7,42,62,67 11,31,94,64 30,30,93,64 62,37,98,62
5,29,58,54 5,24,63,62 10,37,82,80 8,29,63,67 29,47,84,71""".split()


def prepare(expected_sha):
    assert a.sha(MANIFEST) == expected_sha
    rows = a.read(MANIFEST)
    assert len(rows) == len(EYES) == 125
    splits = a.read(a.DATA / 'manifest.json')['splits']
    assert not ({x['group'] for x in splits['train']} & {x['group'] for x in splits['val'] + splits['test']})
    assert not ({x['sha256'] for x in splits['train']} & {x['sha256'] for x in splits['val'] + splits['test']})
    counts = Counter()
    saved = []
    for row, token in zip(rows, EYES):
        if token == '-':
            continue
        split = row['split']
        p = a.DATA / 'images' / split / row['source']
        assert a.sha(p) == row['source_sha']
        im = a.image(p)
        h, w = im.shape[:2]
        l, t, r, b = row['reference_head']
        x, y, u, v = (int(s) / 100 for s in token.split(','))
        eye = (round(l + x*(r-l)), round(t + y*(b-t)), round(l + u*(r-l)), round(t + v*(b-t)))
        x, y, u, v = eye
        assert 0 <= x < u <= w and 0 <= y < v <= h, (p.name, eye)
        images, labels = DS/'images'/split, DS/'labels'/split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        (images/p.name).write_bytes(p.read_bytes())
        q = labels/(p.stem+'.txt')
        assert not q.exists()
        q.write_text('0 %.8f %.8f %.8f %.8f\n' % ((x+u)/2/w, (y+v)/2/h, (u-x)/w, (v-y)/h))
        counts[split, row['label']] += 1
        saved.append(dict(row, eye=eye))
    cfg = DS/'eye.yaml'
    cfg.write_text('train: images/train\nval: images/val\nnames:\n  0: eye_region\n')
    a.save(OUT/'dataset_manifest.json', saved)
    print('ANNOTATED', dict(counts), flush=True)
    return cfg


def fit(cfg, epochs, tag, init=INIT):
    model = a.YOLO(str(init))
    before = next(model.model.parameters()).detach().cpu().clone()
    model.train(data=str(cfg), epochs=epochs, imgsz=512, batch=8, workers=0, device=0,
                seed=42, patience=epochs, amp=False, plots=False, verbose=False,
                mosaic=0., mixup=0., degrees=12., perspective=.0004,
                project=str(OUT), name=tag)
    dest = Path(model.trainer.save_dir)
    with (dest/'results.csv').open(encoding='utf8') as f:
        results = list(csv.DictReader(f))
    assert len(results) == epochs and all(math.isfinite(float(v)) for r in results for v in r.values())
    best = dest/'weights/best.pt'
    reloaded = a.YOLO(str(best))
    delta = float((before - next(reloaded.model.parameters()).detach().cpu()).abs().max())
    assert delta > 0 and math.isfinite(delta) and reloaded.names == {0: 'eye_region'}
    sample = a.image(next((DS/'images/val').iterdir()))
    assert a.np.isfinite(reloaded.predict(sample, verbose=False, device=0)[0].boxes.data.cpu().numpy()).all()
    a.save(dest/'verified.json', dict(epochs=epochs, delta=delta, sha256=a.sha(best), last=results[-1]))
    return reloaded


def iou(a0, b0):
    x,y,u,v = a0
    l,t,r,b = b0
    i = max(0,min(u,r)-max(x,l))*max(0,min(v,b)-max(y,t))
    return i / max(1, (u-x)*(v-y)+(r-l)*(b-t)-i)


def eye_crop(frame, box):
    l,t,r,b = box
    w,h = r-l,b-t
    enlarged = (l-.12*w,t-.65*h,r+.12*w,b+.55*h)
    return a.crop(frame, enlarged, face=False)


def rotation_retry(face, frame):
    h,w = frame.shape[:2]
    k = min(1, 1280/max(w,h))
    small = a.cv2.resize(frame, (round(w*k), round(h*k)), interpolation=a.cv2.INTER_AREA) if k<1 else frame
    hh,ww=small.shape[:2]
    options=[]
    for angle in (-40,40):
        mat = a.cv2.getRotationMatrix2D((ww/2,hh/2),angle,1)
        nw=math.ceil(abs(mat[0,0])*ww+abs(mat[0,1])*hh)
        nh=math.ceil(abs(mat[1,0])*ww+abs(mat[1,1])*hh)
        mat[0,2]+=(nw-ww)/2
        mat[1,2]+=(nh-hh)/2
        rot=a.cv2.warpAffine(small,mat,(nw,nh),borderValue=(114,)*3)
        found=face.boxes(rot)
        if len(found)>1:
            return None, True
        if not found:
            continue
        (l,t,r,b),score=found[0]
        pts=a.cv2.transform(a.np.array([[[l,t],[r,t],[r,b],[l,b]]],dtype='float32'),
                            a.cv2.invertAffineTransform(mat))[0] / a.np.array([ww/w,hh/h])
        center=pts.mean(axis=0)
        if not (0<=center[0]<w and 0<=center[1]<h):
            continue
        bounds=[float(z) for z in (*pts.min(axis=0),*pts.max(axis=0))]
        options.append((rot,(l,t,r,b),bounds,score,center))
    if len(options)==2 and a.np.linalg.norm(options[0][-1]-options[1][-1])>.10*min(w,h):
        return None,True
    return (max(options,key=lambda x:x[3]) if options else None),False


class Pipeline:
    def __init__(self, eye):
        self.eye=eye
        self.face=a.Face(FACE)
        self.cls=a.YOLO(str(CLS))

    def decision(self, patch, box, kind, score=None):
        label, conf = a.classify(self.cls, patch)
        return dict(label=label, confidence=conf, box=box, method=kind, detection_score=score)

    def fallback(self, image):
        r=self.eye.predict(image, imgsz=512, device=a.DEVICE, verbose=False,
                           conf=.45, iou=.50)[0].boxes
        if len(r)!=1:
            return dict(label='unknown',box=None,method='no_unique_eye')
        box=tuple(map(round,r.xyxy[0].cpu().tolist()))
        if min(box[2]-box[0],box[3]-box[1])*512/max(image.shape[:2]) < 16:
            return dict(label='unknown',box=None,method='eye_too_small')
        return self.decision(eye_crop(image,box),box,'direct_eye',float(r.conf[0]))

    def infer(self, image, diagnose=False):
        faces=self.face.boxes(image)
        empty=dict(label='unknown',box=None,method='no_unique_face')
        original=roll=candidate=empty
        if len(faces)==1:
            b,s=faces[0]
            original=roll=candidate=self.decision(a.crop(image,b,face=True),b,'face',s)
        elif not faces:
            retry, ambiguous=rotation_retry(self.face,image)
            if retry:
                frame,b,xyxy,s,_=retry
                roll=candidate=self.decision(a.crop(frame,b,face=True),xyxy,'roll',s)
            elif not ambiguous and not diagnose:
                candidate=self.fallback(image)
        out=dict(original=original,roll=roll,candidate=candidate)
        if diagnose:
            out['direct_eye_only']=self.fallback(image)
            if not faces and not retry and not ambiguous:
                out['candidate']=out['direct_eye_only']
        return out


def score(p, truth, head, eye, im, sample):
    results=p.infer(im,diagnose=True)
    for value in results.values():
        b=value['box']
        match=bool(b and head and a.face_in_head(b,head))
        if b and value['method']=='direct_eye':
            value['eye_iou']=round(iou(b,eye),4) if eye else None
            match = bool(eye and value['eye_iou']>=.35 and (head is None or match))
        value['matched']=match
    return dict(file=sample, truth=truth, results=results)


def compare(p, name='comparison.json'):
    splits=a.read(a.DATA/'manifest.json')['splits']
    annotations={r['source']:r['eye'] for r in a.read(OUT/'dataset_manifest.json') if r['split']=='val'}
    rows=[]
    for s,r in [('val',r) for r in splits['val']]+[('train',r) for r in splits['train'] if not r['class_ids']]:
        path=a.DATA/'images'/s/r['filename']
        assert a.sha(path)==r['sha256']
        tr=a.CLASSES[r['class_ids'][0]] if r['class_ids'] else 'unknown'
        rows.append(score(p,tr,r['box_xyxy'],annotations.get(path.name),a.image(path),path.name))
    summary={}
    for mode in rows[0]['results']:
        pairs=[(r['truth'],r['results'][mode]) for r in rows]
        summary[mode]=dict(match=dict(Counter(tr for tr,s in pairs if s['matched'])),
            correct=dict(Counter(tr for tr,s in pairs if tr==s['label'] and (s['matched'] or tr=='unknown'))),
            false_wearing=sum(s['label']=='wearing' and (tr!='wearing' or not s['matched']) for tr,s in pairs),
            wrong_on_unknown=[r['file'] for r in rows if r['truth']=='unknown' and r['results'][mode]['label']!='unknown'])
    syn=[]
    source=a.WORK/'synthetic_angle_v1'
    eye400={'03':(87,331,331,409),'04':(73,291,349,421)}
    for r in a.read(source/'review_manifest.json'):
        key=r['id']
        if key not in eye400:
            continue
        img=source/'samples'/f'{key}.png'
        assert a.sha(img)==r['sample_sha']
        im=a.image(img)
        expected=[round(z*im.shape[1]/400) for z in eye400[key]]
        syn.append(score(p,r['label'],None,expected,im,key))
    assert summary['original']['correct']==dict(wearing=4,not_wearing=17,unknown=11)
    assert summary['roll']['correct']==dict(wearing=5,not_wearing=19,unknown=11)
    a.save(OUT/name,dict(summary=summary,rows=rows,synthetic=syn))
    print('COMPARE',summary,syn,flush=True)


def main():
    parser=argparse.ArgumentParser()
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--start',action='store_true')
    actions.add_argument('--image',type=Path)
    actions.add_argument('--compare',action='store_true')
    actions.add_argument('--warm-head',action='store_true')
    parser.add_argument('--head-init',action='store_true',
                        help='Use the trained head-initialized variant for comparison or single image')
    args=parser.parse_args()
    if args.head_init and not (args.compare or args.image):
        parser.error('--head-init requires --compare or --image')
    assert all(a.sha(p)==DIGESTS[p] for p in ((FACE,CLS,INIT) if args.start else (FACE,CLS)))
    a.cv2.setNumThreads(3)
    import torch
    a.DEVICE=0 if torch.cuda.is_available() else 'cpu'
    if args.warm_head:
        assert a.DEVICE==0, 'Training requires CUDA'
        head = a.WORK/'head_only_localizer_v1/formal/weights/best.pt'
        assert a.sha(head)=='76e5d60b9b460a4ceb7e3c920fa3a09563f66d2a5c2f12ccd00c46e1d5724da8'
        assert not (OUT/'headinit_formal').exists()
        assert a.sha(DS/'eye.yaml')=='18d0639f2299aaa69890b267c196617ae6362eb2498168aeef5879699e7ecae3'
        fit(DS/'eye.yaml',2,'headinit_smoke',head)
        compare(Pipeline(fit(DS/'eye.yaml',12,'headinit_formal',head)),'comparison_headinit.json')
        return
    if not args.start:
        run='headinit_formal' if args.head_init else 'formal'
        pipe=Pipeline(a.YOLO(str(OUT/run/'weights/best.pt')))
        if args.image:
            import json
            print(json.dumps(pipe.infer(a.image(args.image)),ensure_ascii=False))
        else:
            compare(pipe,'comparison_headinit.json' if args.head_init else 'comparison.json')
        return
    assert a.DEVICE==0, 'Training requires CUDA'
    OUT.mkdir(parents=True,exist_ok=False)
    cfg=prepare('5096ee9a5aee9ebced6335fd76e521670cede67e4c82a698e64284c776952451')
    fit(cfg,2,'smoke')
    pipe=Pipeline(fit(cfg,20,'formal'))
    compare(pipe)


if __name__=='__main__':
    main()
