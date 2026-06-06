import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import cv2
from pathlib import Path
import requests
# ===== First, use YOLO to find all objects =====
def download(url: str, dest: str):
    p = Path(dest); p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        r = requests.get(url, stream=True); r.raise_for_status()
        with open(p, "wb") as f:
            for ch in r.iter_content(1<<20):
                if ch: f.write(ch)
    return str(p)
# COCO class names
COCO = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light',
        'fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear',
        'zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
        'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup',
        'fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut',
        'cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard',
        'cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear',
        'hair drier','toothbrush']
def detect_objects_yolo(image_path):
    """Detect all objects using YOLOv4 and categorize them"""
    # Download model files
    cfg = download("https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg", "weights/yolov4.cfg")
    wts = download("https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4.weights", "weights/yolov4.weights")
    # Load YOLO network
    net = cv2.dnn.readNetFromDarknet(cfg, wts)
    img = cv2.imread(image_path)
    H, W = img.shape[:2]
    # Preprocess and run detection
    blob = cv2.dnn.blobFromImage(img, 1/255.0, (608,608), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(net.getUnconnectedOutLayersNames())
    # Parse detections for all objects
    pedestrian_boxes = []
    vehicle_boxes = []
    other_boxes = []
    for out in outs:
        for det in out:
            confs = det[5:]
            cid = int(np.argmax(confs))
            score = float(det[4] * confs[cid])
            if score >= 0.25:
                cx, cy, bw, bh = det[0]*W, det[1]*H, det[2]*W, det[3]*H
                x1, y1 = int(cx - bw/2), int(cy - bh/2)
                x2, y2 = int(x1 + bw), int(y1 + bh)
                detection_info = (x1, y1, x2, y2, score, cid, COCO[cid])
                # Categorize detections
                if cid == 0: # person
                    pedestrian_boxes.append(detection_info)
                elif cid in [1, 2, 3, 5, 6, 7]: # vehicles: bicycle, car, motorcycle, bus, train, truck
                    vehicle_boxes.append(detection_info)
                else: # other objects
                    other_boxes.append(detection_info)
    return pedestrian_boxes, vehicle_boxes, other_boxes, img
# ===== Simulate radar for different object types =====
def simulate_radar_for_objects(image_path, pedestrian_boxes, vehicle_boxes, other_boxes):
    """
    Simulate radar points for different object categories with different characteristics
    """
    img = cv2.imread(image_path)
    height, width = img.shape[:2]
    all_radar_points = []
    point_categories = [] # 0: pedestrian, 1: vehicle, 2: other, 3: background noise
    clusters_info = []
    # Radar simulation parameters for different object types
    params = {
        'pedestrian': {'points': 40, 'spread': 0.3, 'height_range': (1.0, 2.0), 'color': 'red'},
        'vehicle': {'points': 80, 'spread': 0.5, 'height_range': (0.5, 1.5), 'color': 'blue'},
        'other': {'points': 25, 'spread': 0.4, 'height_range': (0.2, 3.0), 'color': 'orange'},
        'noise': {'points': 100, 'spread': 2.0, 'height_range': (0.1, 5.0), 'color': 'gray'}
    }
    # Generate radar points for pedestrians
    for i, (x1, y1, x2, y2, score, cid, name) in enumerate(pedestrian_boxes):
        points = generate_object_radar_points(x1, y1, x2, y2, height, params['pedestrian'])
        all_radar_points.extend(points)
        point_categories.extend([0] * len(points))
        clusters_info.append({
            'type': 'pedestrian',
            'id': i,
            'center': [np.mean([p[0] for p in points]), np.mean([p[1] for p in points])],
            'points': np.array(points),
            'bbox': (x1, height-y2, x2, height-y1),
            'size': len(points),
            'confidence': score,
            'color': params['pedestrian']['color']
        })
    # Generate radar points for vehicles
    for i, (x1, y1, x2, y2, score, cid, name) in enumerate(vehicle_boxes):
        points = generate_object_radar_points(x1, y1, x2, y2, height, params['vehicle'])
        all_radar_points.extend(points)
        point_categories.extend([1] * len(points))
        clusters_info.append({
            'type': 'vehicle',
            'id': i,
            'name': name,
            'center': [np.mean([p[0] for p in points]), np.mean([p[1] for p in points])],
            'points': np.array(points),
            'bbox': (x1, height-y2, x2, height-y1),
            'size': len(points),
            'confidence': score,
            'color': params['vehicle']['color']
        })
    # Generate radar points for other objects
    for i, (x1, y1, x2, y2, score, cid, name) in enumerate(other_boxes):
        points = generate_object_radar_points(x1, y1, x2, y2, height, params['other'])
        all_radar_points.extend(points)
        point_categories.extend([2] * len(points))
        clusters_info.append({
            'type': 'other',
            'id': i,
            'name': name,
            'center': [np.mean([p[0] for p in points]), np.mean([p[1] for p in points])],
            'points': np.array(points),
            'bbox': (x1, height-y2, x2, height-y1),
            'size': len(points),
            'confidence': score,
            'color': params['other']['color']
        })
    # Generate background noise (random points throughout the scene)
    noise_points = generate_background_noise(height, width, params['noise'])
    all_radar_points.extend(noise_points)
    point_categories.extend([3] * len(noise_points))
    clusters_info.append({
        'type': 'background_noise',
        'points': np.array(noise_points),
        'size': len(noise_points),
        'color': params['noise']['color']
    })
    return np.array(all_radar_points), np.array(point_categories), clusters_info
def generate_object_radar_points(x1, y1, x2, y2, img_height, params):
    """Generate radar points for a specific object"""
    points = []
    obj_width = x2 - x1
    obj_height = y2 - y1
    for _ in range(params['points']):
        # Add spread around the object
        spread_x = obj_width * params['spread']
        spread_y = obj_height * params['spread']
        x = np.random.uniform(x1 - spread_x/2, x2 + spread_x/2)
        y = np.random.uniform(y1 - spread_y/2, y2 + spread_y/2)
        # Ensure points are within image bounds
        x = np.clip(x, 0, img_height-1)
        y = np.clip(y, 0, img_height-1)
        # Convert to radar coordinates
        radar_y = img_height - y
        z = np.random.uniform(params['height_range'][0], params['height_range'][1])
        points.append([x, radar_y, z])
    return points
def generate_background_noise(img_height, img_width, params):
    """Generate random background noise points"""
    noise_points = []
    for _ in range(params['points']):
        x = np.random.uniform(0, img_width)
        y = np.random.uniform(0, img_height)
        radar_y = img_height - y
        z = np.random.uniform(params['height_range'][0], params['height_range'][1])
        noise_points.append([x, radar_y, z])
    return noise_points
def apply_dbscan_with_categories(radar_points, point_categories, eps=30, min_samples=8):
    """
    Apply DBSCAN and maintain category information
    """
    if len(radar_points) == 0:
        return [], [], []
    points_2d = radar_points[:, :2]
    # DBSCAN clustering
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = dbscan.fit_predict(points_2d)
    # Analyze clusters with category information
    refined_clusters = []
    unique_labels = set(cluster_labels)
    for label in unique_labels:
        if label == -1: # Noise points from DBSCAN
            continue
        cluster_mask = (cluster_labels == label)
        cluster_points = points_2d[cluster_mask]
        cluster_categories = point_categories[cluster_mask]
        if len(cluster_points) >= min_samples:
            # Determine dominant category in cluster
            unique_cats, counts = np.unique(cluster_categories, return_counts=True)
            dominant_cat = unique_cats[np.argmax(counts)]
            category_names = {0: 'pedestrian', 1: 'vehicle', 2: 'other', 3: 'noise'}
            category_colors = {0: 'red', 1: 'blue', 2: 'orange', 3: 'gray'}
            min_x, min_y = np.min(cluster_points, axis=0)
            max_x, max_y = np.max(cluster_points, axis=0)
            refined_clusters.append({
                'label': label,
                'type': category_names[dominant_cat],
                'center': np.mean(cluster_points, axis=0),
                'bbox': (min_x, min_y, max_x, max_y),
                'size': len(cluster_points),
                'points': cluster_points,
                'color': category_colors[dominant_cat],
                'category_composition': dict(zip(unique_cats, counts))
            })
    return cluster_labels, refined_clusters, point_categories
# ===== Visualization =====
def visualize_complete_radar_detection(original_img, radar_points, point_categories, clusters_info, refined_clusters, yolo_detections):
    """
    Visualize complete radar detection with different colors for each object type
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
    # Color mapping
    category_colors = {
        0: 'red', # pedestrians
        1: 'blue', # vehicles
        2: 'orange', # other objects
        3: 'gray' # background noise
    }
    category_labels = {
        0: 'Pedestrian',
        1: 'Vehicle',
        2: 'Other Object',
        3: 'Background Noise'
    }
    # Plot 1: Original image with YOLO detections (color-coded)
    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    ax1.imshow(img_rgb)
    # Draw bounding boxes with different colors
    for category_boxes, color in zip(yolo_detections, ['red', 'blue', 'orange']):
        for x1, y1, x2, y2, score, cid, name in category_boxes:
            ax1.add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1,
                                      fill=False, edgecolor=color, linewidth=2))
            ax1.text(x1, y1-10, f'{name}: {score:.2f}',
                    color=color, weight='bold', fontsize=7)
    ax1.set_title('YOLO Object Detection\n(Red: Pedestrians, Blue: Vehicles, Orange: Other Objects)')
    ax1.axis('off')
    # Plot 2: Raw radar point cloud (color by category)
    if len(radar_points) > 0:
        for category in [0, 1, 2, 3]:
            mask = (point_categories == category)
            if np.any(mask):
                category_points = radar_points[mask]
                ax2.scatter(category_points[:, 0], category_points[:, 1],
                           c=category_colors[category], s=20, alpha=0.7,
                           label=category_labels[category])
    ax2.set_xlabel('X Position')
    ax2.set_ylabel('Y Position (Radar Coordinates)')
    ax2.set_title('Radar Point Cloud - Color by Object Type')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_aspect('equal')
    # Plot 3: DBSCAN clustering results
    if len(radar_points) > 0:
        # Plot all points first
        for category in [0, 1, 2, 3]:
            mask = (point_categories == category)
            if np.any(mask):
                category_points = radar_points[mask]
                ax3.scatter(category_points[:, 0], category_points[:, 1],
                           c=category_colors[category], s=15, alpha=0.5)
        # Draw DBSCAN cluster bounding boxes
        for cluster in refined_clusters:
            bbox = cluster['bbox']
            min_x, min_y, max_x, max_y = bbox
            rect = plt.Rectangle((min_x, min_y), max_x-min_x, max_y-min_y,
                               fill=False, edgecolor=cluster['color'], linewidth=2)
            ax3.add_patch(rect)
            ax3.scatter(cluster['center'][0], cluster['center'][1],
                       c=cluster['color'], marker='x', s=100, linewidths=2)
            ax3.text(min_x, min_y-15, f'{cluster["type"].title()}\n{cluster["size"]} pts',
                    fontsize=7, color=cluster['color'], weight='bold')
    ax3.set_xlabel('X Position')
    ax3.set_ylabel('Y Position (Radar Coordinates)')
    ax3.set_title('DBSCAN Clustering Results with Bounding Boxes')
    ax3.grid(True, alpha=0.3)
    ax3.legend([plt.Line2D([0], [0], color=color, lw=2) for color in category_colors.values()],
               category_labels.values())
    ax3.set_aspect('equal')
    # Plot 4: Combined overlay on image
    ax4.imshow(img_rgb)
    height = original_img.shape[0]
    # Overlay radar points (convert back to image coordinates)
    if len(radar_points) > 0:
        for category in [0, 1, 2, 3]:
            mask = (point_categories == category)
            if np.any(mask):
                category_points = radar_points[mask]
                img_y = height - category_points[:, 1] # Convert back to image coordinates
                ax4.scatter(category_points[:, 0], img_y,
                           c=category_colors[category], s=15, alpha=0.6,
                           label=category_labels[category])
    # Overlay DBSCAN clusters
    for cluster in refined_clusters:
        bbox = cluster['bbox']
        min_x, min_y, max_x, max_y = bbox
        # Convert back to image coordinates
        img_min_y = height - max_y
        img_max_y = height - min_y
        rect = plt.Rectangle((min_x, img_min_y), max_x-min_x, img_max_y-img_min_y,
                           fill=False, edgecolor=cluster['color'], linewidth=2)
        ax4.add_patch(rect)
        center_img_y = height - cluster['center'][1]
        ax4.scatter(cluster['center'][0], center_img_y,
                   c=cluster['color'], marker='x', s=100, linewidths=2)
        ax4.text(min_x, img_min_y-10, f'{cluster["type"].title()}',
                fontsize=8, color=cluster['color'], weight='bold')
    ax4.set_title('Combined YOLO + Radar Detection Overlay')
    ax4.axis('off')
    ax4.legend()
    plt.tight_layout()
    plt.show()
    return fig
def print_detailed_results(pedestrian_boxes, vehicle_boxes, other_boxes, refined_clusters):
    """Print detailed detection results"""
    print(f"\n=== YOLO DETECTION RESULTS ===")
    print(f"Pedestrians detected: {len(pedestrian_boxes)}")
    print(f"Vehicles detected: {len(vehicle_boxes)}")
    print(f"Other objects detected: {len(other_boxes)}")
    print(f"\n=== RADAR CLUSTERING RESULTS ===")
    print(f"Total DBSCAN clusters: {len(refined_clusters)}")
    # Count clusters by type
    type_counts = {}
    for cluster in refined_clusters:
        cluster_type = cluster['type']
        type_counts[cluster_type] = type_counts.get(cluster_type, 0) + 1
    for obj_type, count in type_counts.items():
        print(f"{obj_type.title()} clusters: {count}")
    print(f"\n=== CLUSTER DETAILS ===")
    for i, cluster in enumerate(refined_clusters):
        print(f"Cluster {i+1}: {cluster['type'].title()}")
        print(f" - Center: ({cluster['center'][0]:.1f}, {cluster['center'][1]:.1f})")
        print(f" - Size: {cluster['size']} points")
        print(f" - BBox: [{cluster['bbox'][0]:.1f}, {cluster['bbox'][1]:.1f}, {cluster['bbox'][2]:.1f}, {cluster['bbox'][3]:.1f}]")
        if 'category_composition' in cluster:
            comp = cluster['category_composition']
            print(f" - Composition: {comp}")
def main():
    """Main function for complete radar-based object detection"""
    image_path = "data/pedestrian_sample.jpg"
    # Ensure image exists
    if not Path(image_path).exists():
        print("Downloading sample image...")
        Path("data").mkdir(exist_ok=True)
        download("https://callsam.com/wp-content/uploads/2019/12/crosswalk-featured.jpg", image_path)
    print("Step 1: Detecting all objects with YOLO...")
    pedestrian_boxes, vehicle_boxes, other_boxes, original_img = detect_objects_yolo(image_path)
    total_objects = len(pedestrian_boxes) + len(vehicle_boxes) + len(other_boxes)
    if total_objects == 0:
        print("No objects detected in the image!")
        return
    print(f"YOLO detected {total_objects} objects total")
    print("Step 2: Simulating radar for all object categories...")
    radar_points, point_categories, clusters_info = simulate_radar_for_objects(
        image_path, pedestrian_boxes, vehicle_boxes, other_boxes
    )
    print("Step 3: Applying DBSCAN clustering...")
    cluster_labels, refined_clusters, point_categories = apply_dbscan_with_categories(
        radar_points, point_categories
    )
    # Print detailed results
    yolo_detections = [pedestrian_boxes, vehicle_boxes, other_boxes]
    print_detailed_results(pedestrian_boxes, vehicle_boxes, other_boxes, refined_clusters)
    print("\nGenerating comprehensive visualization...")
    fig = visualize_complete_radar_detection(
        original_img, radar_points, point_categories, clusters_info, refined_clusters, yolo_detections
    )
    # Save results
    output_dir = Path("out")
    output_dir.mkdir(exist_ok=True)
    fig.savefig("out/comprehensive_radar_detection.jpg", dpi=300, bbox_inches='tight')
    print("Saved results -> out/comprehensive_radar_detection.jpg")
if __name__ == "__main__":
    main()
