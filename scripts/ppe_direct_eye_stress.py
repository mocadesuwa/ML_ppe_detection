"""Reapply the fixed dark/small stress transforms, without touching frozen tests."""
import ppe_direct_eye_experiment as e


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--head-init',action='store_true')
    args=parser.parse_args()
    a=e.a
    a.cv2.setNumThreads(3)
    import torch
    a.DEVICE=0 if torch.cuda.is_available() else 'cpu'
    run='headinit_formal' if args.head_init else 'formal'
    pipe=e.Pipeline(a.YOLO(str(e.OUT/run/'weights/best.pt')))
    d=a.read(a.DATA/'manifest.json')['splits']
    eyes={r['source']:r['eye'] for r in a.read(e.OUT/'dataset_manifest.json') if r['split']=='val'}
    rows=[]
    for split,r in [('val',r) for r in d['val']]+[('train',r) for r in d['train'] if not r['class_ids']]:
        p=a.DATA/'images'/split/r['filename']
        assert a.sha(p)==r['sha256']
        im=a.image(p)
        head=r['box_xyxy']
        eye=eyes.get(p.name)
        truth=a.CLASSES[r['class_ids'][0]] if r['class_ids'] else 'unknown'
        dark=((im.astype(a.np.float32)/255)**1.85*255).astype(a.np.uint8)
        h,w=im.shape[:2]
        ww,hh=round(.61*w),round(.61*h)
        x,y=(w-ww)//3,(h-hh)//3
        small=a.np.full_like(im,114)
        small[y:y+hh,x:x+ww]=a.cv2.resize(im,(ww,hh),interpolation=a.cv2.INTER_AREA)
        def scaled(b):
            return [round(v*s+d) for v,s,d in zip(b,(ww/w,hh/h,ww/w,hh/h),(x,y,x,y))] if b else None
        for tag,fr,h0,e0 in [('dark',dark,head,eye),('small',small,scaled(head),scaled(eye))]:
            rows.append(dict(scenario=tag,**e.score(pipe,truth,h0,e0,fr,p.name)))
    summary={}
    for tag in ('dark','small'):
        summary[tag]={}
        group=[r for r in rows if r['scenario']==tag]
        for m in ('original','roll','candidate'):
            stats=dict(match={},correct={},false_wearing=0,wrong_on_unknown=[])
            for r in group:
                tr=r['truth']
                v=r['results'][m]
                if v['matched']:
                    stats['match'][tr]=stats['match'].get(tr,0)+1
                if v['label']==tr and (v['matched'] or tr=='unknown'):
                    stats['correct'][tr]=stats['correct'].get(tr,0)+1
                if v['label']=='wearing' and (tr!='wearing' or not v['matched']):
                    stats['false_wearing']+=1
                if tr=='unknown' and v['label']!='unknown':
                    stats['wrong_on_unknown'].append(r['file'])
            summary[tag][m]=stats
    a.save(e.OUT/('stress_headinit.json' if args.head_init else 'stress.json'),dict(rows=rows,summary=summary))
    print(summary)


if __name__=='__main__':
    main()
