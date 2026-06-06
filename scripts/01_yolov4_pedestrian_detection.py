# ===== Common tiny helpers =====
import cv2
import numpy as np
import requests
from pathlib import Path
import matplotlib.pyplot as plt
def download(url: str, dest: str):
    p = Path(dest); p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        r = requests.get(url, stream=True); r.raise_for_status()
        with open(p, "wb") as f:
            for ch in r.iter_content(1<<20):
                if ch: f.write(ch)
    return str(p)
def draw_boxes(img, boxes_xyxy, scores, class_ids, names):
    out = img.copy()
    for (x1,y1,x2,y2), s, c in zip(boxes_xyxy, scores, class_ids):
        cv2.rectangle(out, (x1,y1),(x2,y2),(0,255,0),2)
        label = f"{names[c]} {s:.2f}"
        (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,0.5,1)
        cv2.rectangle(out,(x1,y1-th-6),(x1+tw+4,y1),(0,255,0),-1)
        cv2.putText(out,label,(x1+2,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
    return out
# ===== YOLOv4 Pedestrian Detection =====
# COCO dataset class names (index 0 is 'person')
COCO = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light',
        'fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear',
        'zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
        'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup',
        'fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut',
        'cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard',
        'cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear',
        'hair drier','toothbrush']
def detect_pedestrians(image_path):
    """
    Detect pedestrians in an image using YOLOv4
    Returns: image with bounding boxes, pedestrian count, and detection data
    """
    # Download model files if not exists
    cfg = download("https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg", "weights/yolov4.cfg")
    wts = download("https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4.weights", "weights/yolov4.weights")
    # Load YOLOv4 network
    net = cv2.dnn.readNetFromDarknet(cfg, wts)
    # Read input image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    H, W = img.shape[:2]
    # Preprocess image
    blob = cv2.dnn.blobFromImage(img, 1/255.0, (608,608), swapRB=True, crop=False)
    net.setInput(blob)
    # Forward pass
    outs = net.forward(net.getUnconnectedOutLayersNames())
    # Parse detections
    boxes_xyxy, scores, class_ids = [], [], []
    for out in outs:
        for det in out:
            confs = det[5:]
            cid = int(np.argmax(confs))
            score = float(det[4] * confs[cid])
            # Only keep detections with confidence >= 0.25 and class 'person' (class_id = 0)
            if score >= 0.25 and cid == 0:
                cx, cy, bw, bh = det[0]*W, det[1]*H, det[2]*W, det[3]*H
                x1, y1 = int(cx - bw/2), int(cy - bh/2)
                boxes_xyxy.append((x1,y1,int(x1+bw),int(y1+bh)))
                scores.append(score)
                class_ids.append(cid)
    # Apply Non-Maximum Suppression
    if boxes_xyxy:
        idxs = cv2.dnn.NMSBoxes(
            [(x1,y1,x2-x1,y2-y1) for (x1,y1,x2,y2) in boxes_xyxy],
            scores,
            0.25, # score threshold
            0.45 # NMS IoU threshold
        )
        keep = idxs.flatten().tolist() if hasattr(idxs,"flatten") and len(idxs)>0 else list(range(len(scores)))
        boxes_xyxy = [boxes_xyxy[i] for i in keep]
        scores = [scores[i] for i in keep]
        class_ids = [class_ids[i] for i in keep]
    # Draw bounding boxes
    vis = draw_boxes(img, boxes_xyxy, scores, class_ids, COCO)
    return vis, len(boxes_xyxy), boxes_xyxy, scores
# ===== Main execution =====
if __name__ == "__main__":
    # Example usage with different image sources:
    # Option 1: Use a sample pedestrian image
    sample_img_path = download("https://callsam.com/wp-content/uploads/2019/12/crosswalk-featured.jpg", "data/pedestrian_sample.jpg")
    # Option 2: Replace with your own image path
    # sample_img_path = "path/to/your/image.jpg"
    # Detect pedestrians
    result_img, pedestrian_count, boxes, scores = detect_pedestrians(sample_img_path)
    # Save and display results
    output_path = "out/pedestrian_detection.jpg"
    cv2.imwrite(output_path, result_img)
    # Display results
    print(f"Detected {pedestrian_count} pedestrians")
    print(f"Saved result -> {output_path}")
    # Convert BGR to RGB for matplotlib
    result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
    # Create visualization
    plt.figure(figsize=(12, 8))
    plt.imshow(result_rgb)
    plt.axis('off')
    plt.title(f"Pedestrian Detection - Found {pedestrian_count} pedestrians")
    plt.show()
    # Print detailed detection information
    if pedestrian_count > 0:
        print("\nDetailed detection information:")
        for i, (box, score) in enumerate(zip(boxes, scores)):
            x1, y1, x2, y2 = box
            print(f"Pedestrian {i+1}: BBox [{x1}, {y1}, {x2}, {y2}], Confidence: {score:.3f}")
