"""Local PPE experiment: separate YOLO face detector and YOLO11 image classifier."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache/ppe-yolo-two-stage-20261208"
DATA = ROOT / "dataset/processed/head_detection_v5"
BENCH = ROOT / "dataset/processed/head_detection_v5_new_holdout"
CLASSES = ("wearing", "not_wearing")
DEVICE = 0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def image(path):
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot decode {path.name}")
    return frame


class Face:
    def __init__(self, weights):
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(weights.read_bytes(), np.uint8))

    def boxes(self, frame):
        h, w = frame.shape[:2]
        scale = 640 / max(h, w)
        nw, nh = round(w*scale), round(h*scale)
        dx, dy = (640-nw)//2, (640-nh)//2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[dy:dy+nh, dx:dx+nw] = cv2.resize(frame, (nw, nh))
        self.net.setInput(cv2.dnn.blobFromImage(canvas, 1/255, swapRB=True))
        pred = self.net.forward()
        if pred.shape != (1, 5, 8400):
            raise ValueError(f"Unexpected face model output: {pred.shape}")
        rects, scores = [], []
        for cx, cy, bw, bh, confidence in pred[0].T[pred[0, 4] >= .45]:
            if min(bw, bh) < 24:
                continue
            x1, y1 = max(0, (cx-bw/2-dx)/scale), max(0, (cy-bh/2-dy)/scale)
            x2, y2 = min(w, (cx+bw/2-dx)/scale), min(h, (cy+bh/2-dy)/scale)
            if x2 > x1 and y2 > y1:
                rects.append([float(x1), float(y1), float(x2-x1), float(y2-y1)])
                scores.append(float(confidence))
        if not rects:
            return []
        keep = np.asarray(cv2.dnn.NMSBoxes(rects, scores, .45, .45)).ravel()
        return [(tuple(round(x) for x in (rects[i][0], rects[i][1],
                   rects[i][0]+rects[i][2], rects[i][1]+rects[i][3])), scores[i]) for i in keep]


def face_in_head(face, head):
    x1,y1,x2,y2 = face
    a,b,c,d = head
    area = max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
    return area/max(1,(x2-x1)*(y2-y1)) >= .65 and a <= (x1+x2)/2 <= c and b <= (y1+y2)/2 <= d


def crop(frame, box, *, face):
    x1,y1,x2,y2 = map(int,box)
    w,h = x2-x1,y2-y1
    # Expand farther above the detected face: forehead is necessary for raised-goggle negatives.
    if face:
        x1 -= round(.13*w)
        x2 += round(.13*w)
        y1 -= round(.38*h)
        y2 = y1 + round(1.16*h)
    y1,x1,y2,x2 = max(0,y1),max(0,x1),min(frame.shape[0],y2),min(frame.shape[1],x2)
    patch = frame[y1:y2,x1:x2]
    if not patch.size:
        raise ValueError("empty crop")
    ph,pw = patch.shape[:2]
    size = max(pw,ph)
    a,b = (size-ph)//2,(size-pw)//2
    square = cv2.copyMakeBorder(patch,a,size-ph-a,b,size-pw-b,cv2.BORDER_CONSTANT,value=(114,)*3)
    return cv2.resize(square,(224,224),interpolation=cv2.INTER_AREA if size>224 else cv2.INTER_LINEAR)


def prepare(detector, *, source_dir=DATA, holdout_dir=BENCH, crop_root=WORK):
    source = read(source_dir / "manifest.json")["splits"]
    held = read(holdout_dir / "manifest.json")["rows"]
    assert not ({r["sha256"] for s in ("train","val") for r in source[s]} & {r["sha256"] for r in held})
    assert not ({r["group"] for r in source["train"]} & {r["group"] for r in source["val"]})
    data = crop_root / "crops"
    for split in ("train","val"):
        for cls in CLASSES:
            (data/split/cls).mkdir(parents=True,exist_ok=True)
    rows=[]
    for split in ("train","val"):
        for row in source[split]:
            if len(row["class_ids"]) != 1 or not row["box_xyxy"]:
                continue
            label = CLASSES[row["class_ids"][0]]
            path = source_dir / "images" / split / row["filename"]
            if sha(path) != row["sha256"]:
                raise ValueError(f"changed source: {path.name}")
            frame = image(path)
            faces = [b for b,_ in detector.boxes(frame) if face_in_head(b,row["box_xyxy"])]
            dst=None
            if len(faces)==1:
                dst=data/split/label/(Path(row["filename"]).stem+".png")
                dst.write_bytes(cv2.imencode(".png",crop(frame,faces[0],face=True))[1].tobytes())
            rows.append(dict(split=split,label=label,source=path.name,source_sha=row["sha256"],
                             group=row["group"],reference_head=row["box_xyxy"],subtype=row.get("subtype"),
                             matched_faces=len(faces),face_xyxy=faces[0] if len(faces)==1 else None,
                             crop=dst.relative_to(crop_root).as_posix() if dst else None))
    save(crop_root / "crop_manifest.json", rows)
    counts={s:{c:sum(r["split"]==s and r["label"]==c and r["crop"] is not None for r in rows)
               for c in CLASSES} for s in ("train","val")}
    save(crop_root / "crop_counts.json", counts)
    if min(counts["train"].values())<10 or min(counts["val"].values())<3:
        raise ValueError(f"Insufficient matched face crops: {counts}")
    return data


def train(data, epochs, name, *, initial=WORK / "yolo11n-cls.pt", output=WORK,
          batch=8, seed=42, device=None):
    selected_device = DEVICE if device is None else device
    model = YOLO(str(initial))
    before = next(model.model.parameters()).detach().cpu().clone()
    model.train(
        data=str(data), epochs=epochs, batch=batch, imgsz=224, device=selected_device,
        project=str(output), name=name, workers=0, seed=seed, patience=epochs,
        amp=False, plots=False, verbose=False, erasing=0.0, auto_augment=None,
    )
    run = Path(model.trainer.save_dir)
    with (run / "results.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != epochs or not all(
        math.isfinite(float(value)) for row in rows for value in row.values()
    ):
        raise ValueError("Missing epochs or non-finite training numbers")
    best = run / "weights/best.pt"
    checked = YOLO(str(best))
    delta = float((next(checked.model.parameters()).detach().cpu() - before).abs().max())
    if delta <= 0:
        raise ValueError("Reloaded checkpoint did not update the first layer")
    blank = np.zeros((224, 224, 3), np.uint8)
    probs = checked.predict(blank, device=selected_device, verbose=False)[0].probs
    if probs is None or not np.isfinite(probs.data.cpu().numpy()).all():
        raise ValueError("Best checkpoint could not perform finite classification")
    save(run / "verified.json", {
        "epochs": epochs,
        "first_layer_delta": delta,
        "checkpoint_sha256": sha(best),
        "final": rows[-1],
    })
    return checked


def classify(model, patch, *, device=None):
    result=model.predict(patch,device=DEVICE if device is None else device,verbose=False)[0]
    confidence=float(result.probs.top1conf)
    return (result.names[result.probs.top1] if confidence>=.70 else "unknown"),confidence


def infer(detector, model, frame, *, device=None):
    faces=detector.boxes(frame)
    if len(faces)!=1:
        return "unknown",None,None,"no_face" if not faces else "multiple_faces"
    box,face_conf=faces[0]
    status,confidence=classify(model,crop(frame,box,face=True),device=device)
    return status,confidence,box,"low_confidence" if status=="unknown" else "classified"


def assess(detector, model):
    results=[]
    # Reuse an immutable prior regression set only, not a new blind comparison or tuning set.
    for row in read(BENCH/"manifest.json")["rows"]:
        path=BENCH/"images"/row["filename"]
        if sha(path)!=row["sha256"]:
            raise ValueError("frozen image changed")
        frame=image(path)
        status,confidence,box,reason=infer(detector,model,frame)
        head=row["box_xyxy"]
        located=bool(head and box and face_in_head(box,head)) if row["state"]!="unknown" else None
        correct=(status==row["state"] and (status=="unknown" or located))
        ref_status,ref_score=classify(model,crop(frame,head,face=False)) if head else (None,None)
        results.append(dict(id=row["id"],expected=row["state"],status=status,confidence=confidence,
                            face_box=box,matched_head=located,reason=reason,correct=correct,
                            reference_head_crop_status=ref_status,reference_head_crop_score=ref_score))
    control=read(ROOT/".cache/ppe-yolo-v5-20261208/fresh_comparison.json")["4"]
    summary={state:{"correct":sum(r["correct"] for r in results if r["expected"]==state),
                    "total":sum(r["expected"]==state for r in results)}
             for state in ("wearing","not_wearing","unknown")}
    save(WORK/"comparison.json",dict(candidate=summary,control=control["groups"],control_false_wearing=control["false_wearing"],
        false_wearing=sum(r["status"]=="wearing" and (r["expected"]!="wearing" or not r["matched_head"]) for r in results),
        rows=results,notes="Previously evaluated frozen 9-image regression, not new blind acceptance. Face matches via containment; control uses full-head IoU. Reference fallback is annotated head, not an independently verified face crop."))


def main():
    parser=argparse.ArgumentParser()
    arg=parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--start", action="store_true")
    arg.add_argument("--image", type=Path)
    args=parser.parse_args()
    detector=Face(WORK/"yolov8n-face.onnx")
    if args.image:
        model=YOLO(str(WORK/"formal/weights/best.pt"))
        print(json.dumps(infer(detector,model,image(args.image))))
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA device 0")
    stage=WORK/"stage_status.txt"
    try:
        stage.write_text("prepare")
        data=prepare(detector)
        stage.write_text("smoke, 2 epochs")
        train(data,2,"smoke")
        stage.write_text("formal, 20 epochs")
        model=train(data,20,"formal")
        stage.write_text("evaluate locked regression")
        assess(detector,model)
        stage.write_text("complete")
    except Exception as err:
        stage.write_text("failed: "+str(err),encoding="utf-8")
        raise


if __name__=="__main__":
    main()
