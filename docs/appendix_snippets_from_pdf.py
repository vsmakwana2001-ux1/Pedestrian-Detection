# These are the 80 object categories the YOLOv4 was trained to detect (COCO dataset)
COCO = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light',
        'fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear',
        'zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
        'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup',
        'fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut',
        'cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard',
# YOLOv4 architecture (.cfg) and pretrained weights (.weights) are fetched automatically if not already available
cfg = download("https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg", "weights/yolov4.cfg")
wts = download("https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4.weights", "weights/yolov4.w
