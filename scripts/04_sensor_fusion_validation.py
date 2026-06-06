import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from scipy.optimize import linear_sum_assignment
import cv2
from pathlib import Path
import json
import time
from dataclasses import dataclass
from typing import List, Dict, Tuple
from enum import Enum
# ===== Sensor Fusion Classes =====
class ObjectType(Enum):
    PEDESTRIAN = 0
    VEHICLE = 1
    OTHER = 2
    UNKNOWN = 3
class SensorType(Enum):
    CAMERA = 0
    RADAR = 1
    FUSED = 2
class Detection:
    def __init__(self, x, y, width, height, confidence, object_type, sensor_type, timestamp):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.confidence = confidence
        self.object_type = object_type
        self.sensor_type = sensor_type
        self.timestamp = timestamp
    @property
    def center(self):
        return np.array([self.x + self.width/2, self.y + self.height/2])
    @property
    def bbox(self):
        return (self.x, self.y, self.x + self.width, self.y + self.height)
# ===== Extended Kalman Filter Implementation =====
class ExtendedKalmanFilter:
    def __init__(self, dt=0.1):
        # State: [x, y, vx, vy, ax, ay]
        self.dt = dt
        self.state_dim = 6
        self.obs_dim = 4 # [x, y, vx, vy]
        # State transition matrix
        self.F = np.array([
            [1, 0, dt, 0, 0.5*dt**2, 0],
            [0, 1, 0, dt, 0, 0.5*dt**2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])
        # Observation matrix
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0]
        ])
        # Process noise covariance
        self.Q = np.eye(self.state_dim) * 0.1
        # Measurement noise covariance
        self.R = np.eye(self.obs_dim) * 1.0
        # State covariance
        self.P = np.eye(self.state_dim) * 10
        self.state = np.zeros(self.state_dim)
    def predict(self):
        """Prediction step"""
        # State prediction
        self.state = self.F @ self.state
        # Covariance prediction
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state
    def update(self, z):
        """Update step"""
        # Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # State update
        y = z - self.H @ self.state
        self.state = self.state + K @ y
        # Covariance update
        I = np.eye(self.state_dim)
        self.P = (I - K @ self.H) @ self.P
        return self.state
    def initialize(self, initial_state):
        """Initialize filter with first measurement"""
        # Extend 4D measurement to 6D state
        self.state = np.zeros(self.state_dim)
        self.state[:4] = initial_state
        return self.state
class TrackedPedestrian:
    def __init__(self, track_id, initial_position, timestamp):
        self.track_id = track_id
        self.ekf = ExtendedKalmanFilter()
        self.ekf.initialize(np.array([initial_position[0], initial_position[1], 0, 0]))
        self.position_history = [initial_position]
        self.velocity_history = [(0, 0)]
        self.distance_history = []
        self.timestamp = timestamp
        self.age = 0
        self.total_visible_count = 1
        self.consecutive_invisible_count = 0
    def calculate_distance(self, ego_vehicle_position=(0, 0)):
        """Calculate distance from ego vehicle"""
        current_pos = self.ekf.state[:2]
        distance = np.linalg.norm(current_pos - np.array(ego_vehicle_position))
        return distance
    def predict(self, current_time):
        """Predict next state"""
        dt = current_time - self.timestamp
        if dt > 0:
            self.ekf.dt = dt
            predicted_state = self.ekf.predict()
            self.timestamp = current_time
            return predicted_state
        return self.ekf.state
    def update(self, measurement, current_time, ego_vehicle_position=(0, 0)):
        """Update with new measurement"""
        dt = current_time - self.timestamp
        if dt > 0:
            self.ekf.dt = dt
            # Create measurement vector [x, y, vx, vy]
            z = np.array([
                measurement[0], # x
                measurement[1], # y
                (measurement[0] - self.position_history[-1][0]) / dt if self.position_history else 0, # vx
                (measurement[1] - self.position_history[-1][1]) / dt if self.position_history else 0 # vy
            ])
            updated_state = self.ekf.update(z)
            self.timestamp = current_time
            self.position_history.append(updated_state[:2])
            self.velocity_history.append(updated_state[2:4])
            # Update distance history
            current_distance = self.calculate_distance(ego_vehicle_position)
            self.distance_history.append(current_distance)
            self.total_visible_count += 1
            self.consecutive_invisible_count = 0
            return updated_state
        return self.ekf.state
# ===== Sensor Fusion Core =====
class SensorFusion:
    def __init__(self):
        self.fused_objects = []
        self.next_object_id = 0
        self.timestamp = 0
    def fuse_detections(self, camera_detections, radar_detections, timestamp):
        """
        Fuse camera and radar detections using Hungarian algorithm for data association
        """
        self.timestamp = timestamp
        fused_detections = []
        # Convert to world coordinates (simple mapping for demo)
        camera_world_dets = self._camera_to_world(camera_detections)
        radar_world_dets = self._radar_to_world(radar_detections)
        # Data association between camera and radar
        associations = self._associate_detections(camera_world_dets, radar_world_dets, 50)
        # Create fused detections
        used_camera = set()
        used_radar = set()
        for cam_idx, radar_idx in associations:
            if cam_idx != -1 and radar_idx != -1:
                # Both sensors detected the same object - fuse them
                cam_det = camera_world_dets[cam_idx]
                radar_det = radar_world_dets[radar_idx]
                # Weighted fusion based on confidence
                cam_weight = cam_det.confidence
                radar_weight = radar_det.confidence
                total_weight = cam_weight + radar_weight
                if total_weight > 0:
                    fused_x = (cam_det.x * cam_weight + radar_det.x * radar_weight) / total_weight
                    fused_y = (cam_det.y * cam_weight + radar_det.y * radar_weight) / total_weight
                    fused_conf = (cam_det.confidence + radar_det.confidence) / 2
                    fused_det = Detection(fused_x, fused_y,
                                        (cam_det.width + radar_det.width) / 2,
                                        (cam_det.height + radar_det.height) / 2,
                                        fused_conf, cam_det.object_type, SensorType.FUSED, timestamp)
                    fused_detections.append(fused_det)
                used_camera.add(cam_idx)
                used_radar.add(radar_idx)
        # Add unmatched camera detections
        for i, det in enumerate(camera_world_dets):
            if i not in used_camera:
                fused_detections.append(det)
        # Add unmatched radar detections (with lower confidence)
        for i, det in enumerate(radar_world_dets):
            if i not in used_radar:
                # Reduce confidence for radar-only detections
                det.confidence *= 0.7
                fused_detections.append(det)
        return fused_detections
    def _camera_to_world(self, camera_detections):
        """Convert camera pixel coordinates to world coordinates (simplified)"""
        world_dets = []
        for det in camera_detections:
            # Simple scaling - in real system you'd use camera calibration
            world_det = Detection(det.x * 0.1, det.y * 0.1,
                                det.width * 0.1, det.height * 0.1,
                                det.confidence, det.object_type,
                                SensorType.CAMERA, det.timestamp)
            world_dets.append(world_det)
        return world_dets
    def _radar_to_world(self, radar_detections):
        """Convert radar coordinates to world coordinates"""
        world_dets = []
        for det in radar_detections:
            # Radar already in world coordinates, just copy
            world_det = Detection(det.x, det.y, det.width, det.height,
                                det.confidence, det.object_type,
                                SensorType.RADAR, det.timestamp)
            world_dets.append(world_det)
        return world_dets
    def _associate_detections(self, camera_dets, radar_dets, threshold):
        """Use Hungarian algorithm for data association"""
        if not camera_dets or not radar_dets:
            return []
        # Create cost matrix
        cost_matrix = np.zeros((len(camera_dets), len(radar_dets)))
        for i, cam_det in enumerate(camera_dets):
            for j, radar_det in enumerate(radar_dets):
                # Distance between detections
                distance = np.linalg.norm(cam_det.center - radar_det.center)
                # Cost based on distance and object type compatibility
                type_cost = 0 if cam_det.object_type == radar_det.object_type else 100
                cost_matrix[i, j] = distance + type_cost
        # Apply Hungarian algorithm
        cam_indices, radar_indices = linear_sum_assignment(cost_matrix)
        associations = []
        for cam_idx, radar_idx in zip(cam_indices, radar_indices):
            if cost_matrix[cam_idx, radar_idx] < threshold:
                associations.append((cam_idx, radar_idx))
            else:
                associations.append((cam_idx, -1))
                associations.append((-1, radar_idx))
        # Add unassociated detections
        for i in range(len(camera_dets)):
            if i not in cam_indices:
                associations.append((i, -1))
        for j in range(len(radar_dets)):
            if j not in radar_indices:
                associations.append((-1, j))
        return associations
# ===== Complete Sensor Fusion Pipeline =====
class PedestrianTrackingSystem:
    def __init__(self, ego_vehicle_position=(0, 0)):
        self.sensor_fusion = SensorFusion()
        self.tracked_pedestrians = []
        self.next_track_id = 0
        self.frame_count = 0
        self.ego_vehicle_position = np.array(ego_vehicle_position)
    def process_frame(self, camera_detections, radar_detections, timestamp):
        """Process new frame with sensor fusion and tracking"""
        self.frame_count += 1
        # Sensor fusion
        fused_detections = self.sensor_fusion.fuse_detections(
            camera_detections, radar_detections, timestamp
        )
        # Extract pedestrian positions for tracking
        pedestrian_positions = []
        for det in fused_detections:
            if det.object_type == ObjectType.PEDESTRIAN:
                pedestrian_positions.append(det.center)
        return fused_detections, pedestrian_positions
# ===== Validation Data Classes =====
@dataclass
class ValidationMetrics:
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    iou_score: float = 0.0
    association_accuracy: float = 0.0
    fusion_confidence_gain: float = 0.0
    processing_time: float = 0.0
@dataclass
class GroundTruth:
    object_id: int
    x: float
    y: float
    width: float
    height: float
    object_type: ObjectType
    timestamp: float
# ===== Validation Framework =====
class SensorFusionValidator:
    def __init__(self):
        self.ground_truth_data = []
        self.validation_results = []
        self.detection_history = []
    def generate_synthetic_ground_truth(self, num_frames=10, num_objects=3):
        """Generate synthetic ground truth data for validation"""
        self.ground_truth_data = []
        # Create moving objects
        for frame in range(num_frames):
            frame_truth = []
            timestamp = frame * 0.1
            for obj_id in range(num_objects):
                # Simulate object movement
                base_x = 10 + obj_id * 15
                base_y = 15 + obj_id * 5
                # Add some movement
                x = base_x + np.sin(frame * 0.5) * 2
                y = base_y + np.cos(frame * 0.3) * 1.5
                gt = GroundTruth(
                    object_id=obj_id,
                    x=x,
                    y=y,
                    width=0.8,
                    height=1.8,
                    object_type=ObjectType.PEDESTRIAN,
                    timestamp=timestamp
                )
                frame_truth.append(gt)
            self.ground_truth_data.append(frame_truth)
        return self.ground_truth_data
    def add_noise_to_detections(self, detections, camera_noise=0.1, radar_noise=0.05):
        """Add realistic noise to simulate sensor imperfections"""
        noisy_detections = []
        for det in detections:
            noisy_det = Detection(
                x=det.x + np.random.normal(0, camera_noise if det.sensor_type == SensorType.CAMERA else radar_noise),
                y=det.y + np.random.normal(0, camera_noise if det.sensor_type == SensorType.CAMERA else radar_noise),
                width=det.width * (1 + np.random.normal(0, 0.1)),
                height=det.height * (1 + np.random.normal(0, 0.1)),
                confidence=det.confidence * (1 + np.random.normal(0, 0.05)),
                object_type=det.object_type,
                sensor_type=det.sensor_type,
                timestamp=det.timestamp
            )
            noisy_detections.append(noisy_det)
        return noisy_detections
    def simulate_sensor_detections(self, ground_truth, detection_probability=0.9, false_positive_rate=0.1):
        """Simulate camera and radar detections from ground truth"""
        camera_detections = []
        radar_detections = []
        for gt in ground_truth:
            # Simulate camera detection (sometimes misses)
            if np.random.random() < detection_probability:
                camera_det = Detection(
                    x=gt.x * 10, # Convert to pixel coordinates
                    y=gt.y * 10,
                    width=gt.width * 10,
                    height=gt.height * 10,
                    confidence=np.random.uniform(0.7, 0.95),
                    object_type=gt.object_type,
                    sensor_type=SensorType.CAMERA,
                    timestamp=gt.timestamp
                )
                camera_detections.append(camera_det)
            # Simulate radar detection (more accurate position, less accurate size)
            if np.random.random() < detection_probability:
                radar_det = Detection(
                    x=gt.x,
                    y=gt.y,
                    width=gt.width * np.random.uniform(0.8, 1.2),
                    height=gt.height * np.random.uniform(0.8, 1.2),
                    confidence=np.random.uniform(0.8, 0.98),
                    object_type=gt.object_type,
                    sensor_type=SensorType.RADAR,
                    timestamp=gt.timestamp
                )
                radar_detections.append(radar_det)
        # Add false positives
        num_false_positives = int(len(ground_truth) * false_positive_rate)
        for _ in range(num_false_positives):
            # Camera false positive
            if np.random.random() < 0.5:
                false_cam = Detection(
                    x=np.random.uniform(5, 50) * 10,
                    y=np.random.uniform(10, 30) * 10,
                    width=np.random.uniform(0.5, 1.0) * 10,
                    height=np.random.uniform(1.5, 2.0) * 10,
                    confidence=np.random.uniform(0.3, 0.6),
                    object_type=ObjectType.PEDESTRIAN,
                    sensor_type=SensorType.CAMERA,
                    timestamp=ground_truth[0].timestamp
                )
                camera_detections.append(false_cam)
            # Radar false positive
            if np.random.random() < 0.5:
                false_radar = Detection(
                    x=np.random.uniform(5, 50),
                    y=np.random.uniform(10, 30),
                    width=np.random.uniform(0.3, 0.7),
                    height=np.random.uniform(1.0, 1.5),
                    confidence=np.random.uniform(0.4, 0.7),
                    object_type=ObjectType.PEDESTRIAN,
                    sensor_type=SensorType.RADAR,
                    timestamp=ground_truth[0].timestamp
                )
                radar_detections.append(false_radar)
        return camera_detections, radar_detections
    def calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        # Calculate intersection area
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        intersection_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        # Calculate union area
        bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = bbox1_area + bbox2_area - intersection_area
        return intersection_area / union_area if union_area > 0 else 0
    def validate_frame(self, ground_truth, fused_detections, camera_detections, radar_detections):
        """Validate fusion results against ground truth"""
        metrics = ValidationMetrics()
        # Convert ground truth to detection format for comparison
        gt_detections = []
        for gt in ground_truth:
            gt_det = Detection(
                x=gt.x, y=gt.y, width=gt.width, height=gt.height,
                confidence=1.0, object_type=gt.object_type,
                sensor_type=SensorType.FUSED, timestamp=gt.timestamp
            )
            gt_detections.append(gt_det)
        # Association validation
        correct_associations = self._validate_associations(gt_detections, fused_detections)
        metrics.association_accuracy = correct_associations / len(gt_detections) if gt_detections else 0
        # Detection performance
        tp, fp, fn = self._calculate_detection_metrics(gt_detections, fused_detections)
        metrics.precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics.recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics.f1_score = 2 * (metrics.precision * metrics.recall) / (metrics.precision + metrics.recall) if (metrics.precision + metrics.recall) > 0 else 0
        # Position accuracy (IoU)
        iou_scores = []
        for gt in gt_detections:
            best_iou = 0
            for fused in fused_detections:
                iou = self.calculate_iou(gt.bbox, fused.bbox)
                best_iou = max(best_iou, iou)
            iou_scores.append(best_iou)
        metrics.iou_score = np.mean(iou_scores) if iou_scores else 0
        # Fusion confidence gain
        if camera_detections and radar_detections:
            avg_camera_conf = np.mean([det.confidence for det in camera_detections])
            avg_radar_conf = np.mean([det.confidence for det in radar_detections])
            avg_fused_conf = np.mean([det.confidence for det in fused_detections])
            metrics.fusion_confidence_gain = avg_fused_conf - (avg_camera_conf + avg_radar_conf) / 2
        return metrics
    def _validate_associations(self, gt_detections, fused_detections):
        """Validate correct association between sensors"""
        if not gt_detections or not fused_detections:
            return 0
        correct_associations = 0
        for gt in gt_detections:
            # Find closest fused detection
            min_distance = float('inf')
            for fused in fused_detections:
                distance = np.linalg.norm(gt.center - fused.center)
                if distance < min_distance and distance < 2.0: # Association threshold
                    min_distance = distance
                    correct_associations += 1
                    break
        return correct_associations
    def _calculate_detection_metrics(self, gt_detections, fused_detections):
        """Calculate true positives, false positives, and false negatives"""
        if not gt_detections:
            return 0, len(fused_detections), 0
        if not fused_detections:
            return 0, 0, len(gt_detections)
        # Use Hungarian algorithm for optimal matching
        cost_matrix = np.zeros((len(gt_detections), len(fused_detections)))
        for i, gt in enumerate(gt_detections):
            for j, fused in enumerate(fused_detections):
                distance = np.linalg.norm(gt.center - fused.center)
                cost_matrix[i, j] = distance
        gt_indices, fused_indices = linear_sum_assignment(cost_matrix)
        tp = 0
        for gt_idx, fused_idx in zip(gt_indices, fused_indices):
            if cost_matrix[gt_idx, fused_idx] < 2.0: # Matching threshold
                tp += 1
        fp = len(fused_detections) - tp
        fn = len(gt_detections) - tp
        return tp, fp, fn
    def run_validation(self, tracking_system, num_frames=20):
        """Run complete validation pipeline"""
        print("Starting validation pipeline...")
        # Generate synthetic ground truth
        ground_truth_frames = self.generate_synthetic_ground_truth(num_frames)
        all_metrics = []
        for frame_idx, ground_truth in enumerate(ground_truth_frames):
            print(f"Validating frame {frame_idx + 1}/{num_frames}")
            # Simulate sensor detections with noise
            camera_dets, radar_dets = self.simulate_sensor_detections(ground_truth)
            # Add realistic noise
            camera_dets = self.add_noise_to_detections(camera_dets, camera_noise=0.2)
            radar_dets = self.add_noise_to_detections(radar_dets, radar_noise=0.1)
            # Process through fusion system
            start_time = time.time()
            fused_dets, tracked_peds = tracking_system.process_frame(
                camera_dets, radar_dets, frame_idx * 0.1
            )
            processing_time = time.time() - start_time
            # Validate results
            metrics = self.validate_frame(ground_truth, fused_dets, camera_dets, radar_dets)
            metrics.processing_time = processing_time
            all_metrics.append(metrics)
            # Store detection history for analysis
            self.detection_history.append({
                'frame': frame_idx,
                'ground_truth': ground_truth,
                'camera_detections': camera_dets,
                'radar_detections': radar_dets,
                'fused_detections': fused_dets,
                'metrics': metrics
            })
        self.validation_results = all_metrics
        return all_metrics
    def generate_validation_report(self):
        """Generate comprehensive validation report"""
        if not self.validation_results:
            print("No validation results available. Run validation first.")
            return
        # Calculate average metrics
        avg_metrics = ValidationMetrics()
        for metrics in self.validation_results:
            avg_metrics.precision += metrics.precision
            avg_metrics.recall += metrics.recall
            avg_metrics.f1_score += metrics.f1_score
            avg_metrics.iou_score += metrics.iou_score
            avg_metrics.association_accuracy += metrics.association_accuracy
            avg_metrics.fusion_confidence_gain += metrics.fusion_confidence_gain
            avg_metrics.processing_time += metrics.processing_time
        num_frames = len(self.validation_results)
        for field in avg_metrics.__dataclass_fields__:
            setattr(avg_metrics, field, getattr(avg_metrics, field) / num_frames)
        # Generate report
        print("\n" + "="*80)
        print("SENSOR FUSION VALIDATION REPORT")
        print("="*80)
        print(f"Total Frames Validated: {num_frames}")
        print(f"Average Precision: {avg_metrics.precision:.3f}")
        print(f"Average Recall: {avg_metrics.recall:.3f}")
        print(f"Average F1-Score: {avg_metrics.f1_score:.3f}")
        print(f"Average IoU Score: {avg_metrics.iou_score:.3f}")
        print(f"Association Accuracy: {avg_metrics.association_accuracy:.3f}")
        print(f"Fusion Confidence Gain: {avg_metrics.fusion_confidence_gain:.3f}")
        print(f"Average Processing Time: {avg_metrics.processing_time*1000:.2f} ms")
        # Performance interpretation
        print("\nPERFORMANCE INTERPRETATION:")
        if avg_metrics.f1_score >= 0.9:
            print("EXCELLENT - Fusion system is highly reliable")
        elif avg_metrics.f1_score >= 0.7:
            print("GOOD - Fusion system is performing well")
        elif avg_metrics.f1_score >= 0.5:
            print("FAIR - Fusion system needs improvement")
        else:
            print("POOR - Fusion system requires significant optimization")
        if avg_metrics.fusion_confidence_gain > 0:
            print("Fusion improves detection confidence")
        else:
            print("Fusion does not improve confidence")
        return avg_metrics
    def plot_validation_results(self):
        """Plot comprehensive validation results"""
        if not self.validation_results:
            print("No validation results to plot.")
            return
        frames = list(range(1, len(self.validation_results) + 1))
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        # Plot 1: Detection metrics over time
        precision_vals = [m.precision for m in self.validation_results]
        recall_vals = [m.recall for m in self.validation_results]
        f1_vals = [m.f1_score for m in self.validation_results]
        ax1.plot(frames, precision_vals, 'b-', label='Precision', linewidth=2)
        ax1.plot(frames, recall_vals, 'r-', label='Recall', linewidth=2)
        ax1.plot(frames, f1_vals, 'g-', label='F1-Score', linewidth=2)
        ax1.set_xlabel('Frame Number')
        ax1.set_ylabel('Score')
        ax1.set_title('Detection Performance Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1.1)
        # Plot 2: Position accuracy
        iou_vals = [m.iou_score for m in self.validation_results]
        association_vals = [m.association_accuracy for m in self.validation_results]
        ax2.plot(frames, iou_vals, 'purple', label='IoU Score', linewidth=2)
        ax2.plot(frames, association_vals, 'orange', label='Association Accuracy', linewidth=2)
        ax2.set_xlabel('Frame Number')
        ax2.set_ylabel('Score')
        ax2.set_title('Position Accuracy and Association Performance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.1)
        # Plot 3: Confidence analysis
        confidence_gains = [m.fusion_confidence_gain for m in self.validation_results]
        ax3.plot(frames, confidence_gains, 'teal', linewidth=2)
        ax3.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax3.set_xlabel('Frame Number')
        ax3.set_ylabel('Confidence Gain')
        ax3.set_title('Fusion Confidence Improvement')
        ax3.grid(True, alpha=0.3)
        # Plot 4: Processing time
        processing_times = [m.processing_time * 1000 for m in self.validation_results]
        ax4.plot(frames, processing_times, 'brown', linewidth=2)
        ax4.set_xlabel('Frame Number')
        ax4.set_ylabel('Processing Time (ms)')
        ax4.set_title('System Processing Time')
        ax4.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        # Save plots
        output_dir = Path("out/validation")
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / "validation_results.jpg", dpi=300, bbox_inches='tight')
        return fig
# ===== Main Validation Function =====
def main_with_validation():
    """Run the complete system with validation"""
    # Initialize tracking system
    ego_vehicle_position = (0, 0)
    tracking_system = PedestrianTrackingSystem(ego_vehicle_position=ego_vehicle_position)
    # Initialize validator
    validator = SensorFusionValidator()
    print("=== SENSOR FUSION VALIDATION PIPELINE ===")
    print("1. Generating synthetic test scenarios...")
    print("2. Running validation tests...")
    print("3. Analyzing performance metrics...")
    # Run validation
    validation_metrics = validator.run_validation(tracking_system, num_frames=15)
    # Generate report
    print("\n4. Generating validation report...")
    final_metrics = validator.generate_validation_report()
    # Plot results
    print("\n5. Creating validation visualizations...")
    validator.plot_validation_results()
    # Save detailed results
    output_dir = Path("out/validation")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save metrics to JSON
    metrics_dict = {
        'average_metrics': {
            'precision': final_metrics.precision,
            'recall': final_metrics.recall,
            'f1_score': final_metrics.f1_score,
            'iou_score': final_metrics.iou_score,
            'association_accuracy': final_metrics.association_accuracy,
            'fusion_confidence_gain': final_metrics.fusion_confidence_gain,
            'processing_time_ms': final_metrics.processing_time * 1000
        }
    }
    with open(output_dir / "validation_metrics.json", 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"\nValidation complete! Results saved to {output_dir}")
    return validator, tracking_system
if __name__ == "__main__":
    # Run full validation
    validator, system = main_with_validation()
