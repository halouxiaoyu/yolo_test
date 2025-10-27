import numpy as np

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB-xA) * max(0, yB-yA)
    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return interArea / (boxAArea + boxBArea - interArea + 1e-6)

def compute_metrics(preds, gt_path, iou_threshold=0.5):
    gt_boxes = []
    with open(gt_path) as f:
        for line in f:
            parts = list(map(float, line.strip().split()))
            x_center, y_center, w, h = parts[1:5]
            x1 = x_center - w/2
            y1 = y_center - h/2
            x2 = x_center + w/2
            y2 = y_center + h/2
            gt_boxes.append([x1, y1, x2, y2, int(parts[0])])
    gt_boxes = np.array(gt_boxes)

    TP=FP=0
    for pred in preds:
        if len(gt_boxes)==0:
            FP+=1
            continue
        ious = [iou(pred[:4], gt[:4]) for gt in gt_boxes]
        max_idx = np.argmax(ious)
        if ious[max_idx] >= iou_threshold:
            TP+=1
            gt_boxes = np.delete(gt_boxes, max_idx, axis=0)
        else:
            FP+=1
    FN = len(gt_boxes)
    precision = TP/(TP+FP+1e-6)
    recall = TP/(TP+FN+1e-6)
    return {"precision":precision,"recall":recall,"TP":TP,"FP":FP,"FN":FN}