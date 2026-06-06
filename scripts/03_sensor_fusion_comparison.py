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
    def update_without_measurement(self, current_time, ego_vehicle_position=(0, 0)):
        """Update track without measurement"""
        self.consecutive_invisible_count += 1
        self.predict(current_time)
        self.position_history.append(self.ekf.state[:2])
        self.velocity_history.append(self.ekf.state[2:4])
        # Update distance even without measurement
        current_distance = self.calculate_distance(ego_vehicle_position)
        self.distance_history.append(current_distance)
# ===== Simple Fusion (No EKF) =====
class SimpleFusion:
    def __init__(self):
        self.fused_objects = []
        self.next_object_id = 0
        self.timestamp = 0
    def fuse_detections_simple(self, camera_detections, radar_detections, timestamp):
        """
        Simple fusion without EKF - just weighted average of detections
        """
        self.timestamp = timestamp
        fused_detections = []
        # Convert to world coordinates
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
        """Convert camera pixel coordinates to world coordinates"""
        world_dets = []
        for det in camera_detections:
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
            world_det = Detection(det.x, det.y, det.width, det.height,
                                det.confidence, det.object_type,
                                SensorType.RADAR, det.timestamp)
            world_dets.append(world_det)
        return world_dets
    def _associate_detections(self, camera_dets, radar_dets, threshold):
        """Use Hungarian algorithm for data association"""
        if not camera_dets or not radar_dets:
            return []
        cost_matrix = np.zeros((len(camera_dets), len(radar_dets)))
        for i, cam_det in enumerate(camera_dets):
            for j, radar_det in enumerate(radar_dets):
                distance = np.linalg.norm(cam_det.center - radar_det.center)
                type_cost = 0 if cam_det.object_type == radar_det.object_type else 100
                cost_matrix[i, j] = distance + type_cost
        cam_indices, radar_indices = linear_sum_assignment(cost_matrix)
        associations = []
        for cam_idx, radar_idx in zip(cam_indices, radar_indices):
            if cost_matrix[cam_idx, radar_idx] < threshold:
                associations.append((cam_idx, radar_idx))
            else:
                associations.append((cam_idx, -1))
                associations.append((-1, radar_idx))
        for i in range(len(camera_dets)):
            if i not in cam_indices:
                associations.append((i, -1))
        for j in range(len(radar_dets)):
            if j not in radar_indices:
                associations.append((-1, j))
        return associations
# ===== Complete Sensor Fusion Pipeline with EKF =====
class SensorFusionWithEKF:
    def __init__(self):
        self.simple_fusion = SimpleFusion()
        self.tracked_pedestrians = []
        self.next_track_id = 0
        self.frame_count = 0
    def process_frame_with_ekf(self, camera_detections, radar_detections, timestamp, ego_vehicle_position=(0, 0)):
        """Process frame with EKF tracking"""
        self.frame_count += 1
        # Step 1: Simple fusion first
        fused_detections = self.simple_fusion.fuse_detections_simple(
            camera_detections, radar_detections, timestamp
        )
        # Step 2: Extract pedestrian positions for EKF tracking
        pedestrian_positions = []
        for det in fused_detections:
            if det.object_type == ObjectType.PEDESTRIAN:
                pedestrian_positions.append(det.center)
        # Step 3: Update EKF tracking
        self._update_ekf_tracking(pedestrian_positions, timestamp, ego_vehicle_position)
        return fused_detections, self.tracked_pedestrians
    def _update_ekf_tracking(self, measurements, timestamp, ego_vehicle_position):
        """Update EKF tracking with new measurements"""
        # Predict all existing tracks
        for track in self.tracked_pedestrians:
            track.predict(timestamp)
        # Data association between tracks and measurements
        if self.tracked_pedestrians and measurements:
            cost_matrix = np.zeros((len(self.tracked_pedestrians), len(measurements)))
            for i, track in enumerate(self.tracked_pedestrians):
                for j, meas in enumerate(measurements):
                    distance = np.linalg.norm(track.ekf.state[:2] - meas)
                    cost_matrix[i, j] = distance
            track_indices, meas_indices = linear_sum_assignment(cost_matrix)
            updated_tracks = set()
            for track_idx, meas_idx in zip(track_indices, meas_indices):
                if cost_matrix[track_idx, meas_idx] < 30: # Association threshold
                    self.tracked_pedestrians[track_idx].update(measurements[meas_idx], timestamp, ego_vehicle_position)
                    updated_tracks.add(track_idx)
            # Update tracks without measurements
            for i, track in enumerate(self.tracked_pedestrians):
                if i not in updated_tracks:
                    track.update_without_measurement(timestamp, ego_vehicle_position)
        else:
            # Predict all tracks without update
            for track in self.tracked_pedestrians:
                track.update_without_measurement(timestamp, ego_vehicle_position)
        # Create new tracks for unassociated measurements
        if measurements:
            used_measurements = set(meas_indices) if 'meas_indices' in locals() else set()
            for j, meas in enumerate(measurements):
                if j not in used_measurements:
                    new_track = TrackedPedestrian(self.next_track_id, meas, timestamp)
                    # Initialize distance for new track
                    initial_distance = new_track.calculate_distance(ego_vehicle_position)
                    new_track.distance_history.append(initial_distance)
                    self.tracked_pedestrians.append(new_track)
                    self.next_track_id += 1
        # Remove old tracks
        max_age = 3.0 # seconds
        max_consecutive_invisible = 10 # frames
        self.tracked_pedestrians = [
            track for track in self.tracked_pedestrians
            if (timestamp - track.timestamp) < max_age and
            track.consecutive_invisible_count < max_consecutive_invisible
        ]
# ===== Comparison Framework =====
class FusionComparison:
    def __init__(self, ego_vehicle_position=(0, 0)):
        self.simple_fusion = SimpleFusion()
        self.ekf_fusion = SensorFusionWithEKF()
        self.ego_vehicle_position = np.array(ego_vehicle_position)
        self.comparison_results = []
    def process_frame_comparison(self, camera_detections, radar_detections, timestamp):
        """Process frame with both methods and compare results"""
        # Process with simple fusion (no EKF)
        start_time_simple = time.time()
        simple_fused = self.simple_fusion.fuse_detections_simple(camera_detections, radar_detections, timestamp)
        simple_time = time.time() - start_time_simple
        # Process with EKF fusion
        start_time_ekf = time.time()
        ekf_fused, ekf_tracks = self.ekf_fusion.process_frame_with_ekf(
            camera_detections, radar_detections, timestamp, self.ego_vehicle_position
        )
        ekf_time = time.time() - start_time_ekf
        # Calculate comparison metrics
        comparison_data = {
            'timestamp': timestamp,
            'simple_fusion': {
                'detections': simple_fused,
                'processing_time': simple_time,
                'num_detections': len(simple_fused),
                'avg_confidence': np.mean([d.confidence for d in simple_fused]) if simple_fused else 0
            },
            'ekf_fusion': {
                'detections': ekf_fused,
                'tracks': ekf_tracks,
                'processing_time': ekf_time,
                'num_detections': len(ekf_fused),
                'num_tracks': len(ekf_tracks),
                'avg_confidence': np.mean([d.confidence for d in ekf_fused]) if ekf_fused else 0,
                'track_stability': self._calculate_track_stability(ekf_tracks)
            }
        }
        self.comparison_results.append(comparison_data)
        return comparison_data
    def _calculate_track_stability(self, tracks):
        """Calculate track stability metrics"""
        if not tracks:
            return 0
        stabilities = []
        for track in tracks:
            if len(track.position_history) > 1:
                # Calculate position variance (lower = more stable)
                positions = np.array(track.position_history)
                variance = np.mean(np.var(positions, axis=0))
                stability = 1.0 / (1.0 + variance) # Convert to stability score
                stabilities.append(stability)
        return np.mean(stabilities) if stabilities else 0
# ===== Visualization for Comparison =====
def visualize_fusion_comparison(original_img, camera_detections, radar_detections,
                              comparison_data, frame_num, ego_vehicle_position=(0, 0)):
    """Visualize comparison between simple fusion and EKF fusion"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
    # Convert image to RGB
    if original_img is not None:
        if len(original_img.shape) == 3:
            img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = original_img
        height, width = img_rgb.shape[:2]
    else:
        # Create blank image if none provided
        img_rgb = np.ones((480, 640, 3), dtype=np.uint8) * 255
        height, width = 480, 640
    # Plot 1: Raw Sensor Detections
    ax1.imshow(img_rgb)
    # Camera detections
    for det in camera_detections:
        color = 'red' if det.object_type == ObjectType.PEDESTRIAN else 'blue'
        x1, y1, x2, y2 = det.bbox
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2,
                           edgecolor=color, facecolor='none')
        ax1.add_patch(rect)
        ax1.text(x1, y1-10, f'Cam: {det.confidence:.2f}',
                color=color, weight='bold', fontsize=6)
    # Radar detections
    for det in radar_detections:
        color = 'red' if det.object_type == ObjectType.PEDESTRIAN else 'blue'
        img_x = det.x * 10
        img_y = height - (det.y * 10)
        ax1.scatter(img_x, img_y, c=color, s=30, alpha=0.7)
        ax1.text(img_x, img_y-15, f'Radar: {det.confidence:.2f}',
                color=color, weight='bold', fontsize=6)
    ax1.set_title('Raw Sensor Detections\n(Red: Pedestrians, Blue: Vehicles)')
    ax1.axis('off')
    # Plot 2: Simple Fusion (No EKF)
    ax2.imshow(img_rgb)
    simple_data = comparison_data['simple_fusion']
    for det in simple_data['detections']:
        color = 'orange'
        img_x = det.x * 10
        img_y = height - (det.y * 10)
        ax2.scatter(img_x, img_y, c=color, s=80, marker='s', alpha=0.8)
        ax2.text(img_x, img_y-20, f'Simple: {det.confidence:.2f}',
                color=color, weight='bold', fontsize=7)
    ax2.set_title(f'Simple Fusion (No EKF)\nDetections: {simple_data["num_detections"]}, Time: {simple_data["processing_time"]*1000:.1f}ms')
    ax2.axis('off')
    # Plot 3: EKF Fusion
    ax3.imshow(img_rgb)
    ekf_data = comparison_data['ekf_fusion']
    # Show fused detections
    for det in ekf_data['detections']:
        color = 'green'
        img_x = det.x * 10
        img_y = height - (det.y * 10)
        ax3.scatter(img_x, img_y, c=color, s=50, alpha=0.6)
    # Show EKF tracks
    for track in ekf_data['tracks']:
        current_pos = track.ekf.state[:2]
        img_x = current_pos[0] * 10
        img_y = height - (current_pos[1] * 10)
        # Draw current position
        ax3.scatter(img_x, img_y, c='yellow', s=100, marker='*')
        # Draw track history
        if len(track.position_history) > 1:
            history_x = [pos[0] * 10 for pos in track.position_history]
            history_y = [height - (pos[1] * 10) for pos in track.position_history]
            ax3.plot(history_x, history_y, 'y-', alpha=0.6, linewidth=2)
        # Draw velocity vector
        velocity = track.ekf.state[2:4]
        if np.linalg.norm(velocity) > 0.1:
            ax3.arrow(img_x, img_y, velocity[0] * 20, -velocity[1] * 20,
                     head_width=8, head_length=6, fc='yellow', ec='yellow')
        distance = track.calculate_distance(ego_vehicle_position)
        ax3.text(img_x, img_y-25, f'Track {track.track_id}\nDist: {distance:.1f}m',
                color='yellow', weight='bold', fontsize=6)
    ax3.set_title(f'EKF Fusion\nTracks: {ekf_data["num_tracks"]}, Time: {ekf_data["processing_time"]*1000:.1f}ms')
    ax3.axis('off')
    # Plot 4: Performance Comparison
    methods = ['Simple Fusion', 'EKF Fusion']
    processing_times = [simple_data['processing_time'] * 1000, ekf_data['processing_time'] * 1000]
    num_objects = [simple_data['num_detections'], ekf_data['num_tracks']]
    confidences = [simple_data['avg_confidence'], ekf_data['avg_confidence']]
    x_pos = np.arange(len(methods))
    bars1 = ax4.bar(x_pos - 0.2, processing_times, 0.4, label='Processing Time (ms)', alpha=0.7)
    bars2 = ax4.bar(x_pos + 0.2, [c * 100 for c in confidences], 0.4, label='Avg Confidence (%)', alpha=0.7)
    ax4.set_xlabel('Fusion Method')
    ax4.set_ylabel('Metrics')
    ax4.set_title('Performance Comparison')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(methods)
    ax4.legend()
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}ms', ha='center', va='bottom')
    for bar in bars2:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom')
    ax4.grid(True, alpha=0.3)
    plt.suptitle(f'Sensor Fusion Comparison - Frame {frame_num}\nSimple Fusion vs EKF Fusion', fontsize=16)
    plt.tight_layout()
    plt.show()
    return fig
def plot_comparison_over_time(comparison_results):
    """Plot comparison metrics over multiple frames"""
    if not comparison_results:
        print("No comparison results to plot.")
        return
    frames = list(range(1, len(comparison_results) + 1))
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    # Extract data
    simple_times = [r['simple_fusion']['processing_time'] * 1000 for r in comparison_results]
    ekf_times = [r['ekf_fusion']['processing_time'] * 1000 for r in comparison_results]
    simple_detections = [r['simple_fusion']['num_detections'] for r in comparison_results]
    ekf_tracks = [r['ekf_fusion']['num_tracks'] for r in comparison_results]
    simple_confidences = [r['simple_fusion']['avg_confidence'] for r in comparison_results]
    ekf_confidences = [r['ekf_fusion']['avg_confidence'] for r in comparison_results]
    track_stabilities = [r['ekf_fusion']['track_stability'] for r in comparison_results]
    # Plot 1: Processing Time Comparison
    ax1.plot(frames, simple_times, 'r-', label='Simple Fusion', linewidth=2)
    ax1.plot(frames, ekf_times, 'g-', label='EKF Fusion', linewidth=2)
    ax1.set_xlabel('Frame Number')
    ax1.set_ylabel('Processing Time (ms)')
    ax1.set_title('Processing Time Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    # Plot 2: Object Count Comparison
    ax2.plot(frames, simple_detections, 'r-', label='Simple Fusion Detections', linewidth=2)
    ax2.plot(frames, ekf_tracks, 'g-', label='EKF Fusion Tracks', linewidth=2)
    ax2.set_xlabel('Frame Number')
    ax2.set_ylabel('Number of Objects')
    ax2.set_title('Object Count Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    # Plot 3: Confidence Comparison
    ax3.plot(frames, simple_confidences, 'r-', label='Simple Fusion', linewidth=2)
    ax3.plot(frames, ekf_confidences, 'g-', label='EKF Fusion', linewidth=2)
    ax3.set_xlabel('Frame Number')
    ax3.set_ylabel('Average Confidence')
    ax3.set_title('Confidence Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 1)
    # Plot 4: EKF Track Stability
    ax4.plot(frames, track_stabilities, 'b-', label='Track Stability', linewidth=2)
    ax4.set_xlabel('Frame Number')
    ax4.set_ylabel('Stability Score')
    ax4.set_title('EKF Track Stability Over Time')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 1)
    plt.tight_layout()
    plt.show()
    return fig
# ===== Example Usage with Comparison =====
def create_sample_detections_comparison(frame_num, img_width, img_height):
    """Create sample camera and radar detections for comparison testing"""
    timestamp = frame_num * 0.1 # 10 FPS
    # Sample camera detections (in pixel coordinates)
    camera_detections = [
        Detection(100 + frame_num * 5, 200, 30, 80, 0.9, ObjectType.PEDESTRIAN, SensorType.CAMERA, timestamp),
        Detection(300, 180 - frame_num * 3, 40, 70, 0.8, ObjectType.PEDESTRIAN, SensorType.CAMERA, timestamp),
        Detection(500, 220, 100, 50, 0.7, ObjectType.VEHICLE, SensorType.CAMERA, timestamp),
    ]
    # Sample radar detections (in world coordinates)
    radar_detections = [
        Detection(10.0 + frame_num * 0.5, 18.0, 0.5, 0.5, 0.85, ObjectType.PEDESTRIAN, SensorType.RADAR, timestamp),
        Detection(30.0, 17.5 - frame_num * 0.2, 0.6, 0.6, 0.75, ObjectType.PEDESTRIAN, SensorType.RADAR, timestamp),
        Detection(50.0, 22.0, 1.5, 1.0, 0.8, ObjectType.VEHICLE, SensorType.RADAR, timestamp),
    ]
    # Add some noise and false detections occasionally
    if frame_num % 3 == 0:
        # Add a false positive
        camera_detections.append(
            Detection(400, 250, 35, 75, 0.4, ObjectType.PEDESTRIAN, SensorType.CAMERA, timestamp)
        )
    if frame_num % 4 == 0:
        # Add radar noise
        radar_detections.append(
            Detection(25.0, 16.0, 0.4, 0.4, 0.6, ObjectType.PEDESTRIAN, SensorType.RADAR, timestamp)
        )
    return camera_detections, radar_detections
def main_comparison_demo():
    """Main demonstration comparing simple fusion vs EKF fusion"""
    # Create a sample image (or load one)
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    height, width = img.shape[:2]
    # Initialize comparison system
    ego_vehicle_position = (0, 0)
    comparison_system = FusionComparison(ego_vehicle_position=ego_vehicle_position)
    print("=== SENSOR FUSION COMPARISON: SIMPLE vs EKF ===")
    print("Processing multiple frames to show comparison...")
    all_comparisons = []
    # Process multiple frames
    for frame_num in range(8):
        print(f"Processing frame {frame_num + 1}...")
        # Create sample detections
        camera_dets, radar_dets = create_sample_detections_comparison(frame_num, width, height)
        # Process with both methods
        comparison_data = comparison_system.process_frame_comparison(
            camera_dets, radar_dets, frame_num * 0.1
        )
        all_comparisons.append(comparison_data)
        # Visualize current frame comparison
        fig = visualize_fusion_comparison(
            img, camera_dets, radar_dets, comparison_data, frame_num + 1, ego_vehicle_position
        )
        # Print current frame stats
        simple = comparison_data['simple_fusion']
        ekf = comparison_data['ekf_fusion']
        print(f" Simple Fusion: {simple['num_detections']} detections, {simple['processing_time']*1000:.1f}ms")
        print(f" EKF Fusion: {ekf['num_tracks']} tracks, {ekf['processing_time']*1000:.1f}ms")
        print(f" EKF Advantage: {len(ekf['tracks'])} stable tracks with velocity estimates")
        print("-" * 50)
        # Save visualization
        output_dir = Path("out/comparison")
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"comparison_frame_{frame_num+1:03d}.jpg", dpi=150, bbox_inches='tight')
        plt.close(fig)
    # Plot overall comparison
    print("\nGenerating overall performance comparison...")
    overall_fig = plot_comparison_over_time(all_comparisons)
    # Save overall comparison
    overall_fig.savefig(output_dir / "overall_comparison.jpg", dpi=300, bbox_inches='tight')
    # Print summary statistics
    print("\n=== COMPARISON SUMMARY ===")
    avg_simple_time = np.mean([c['simple_fusion']['processing_time'] * 1000 for c in all_comparisons])
    avg_ekf_time = np.mean([c['ekf_fusion']['processing_time'] * 1000 for c in all_comparisons])
    avg_simple_conf = np.mean([c['simple_fusion']['avg_confidence'] for c in all_comparisons])
    avg_ekf_conf = np.mean([c['ekf_fusion']['avg_confidence'] for c in all_comparisons])
    print(f"Average Processing Time:")
    print(f" Simple Fusion: {avg_simple_time:.1f} ms")
    print(f" EKF Fusion: {avg_ekf_time:.1f} ms")
    print(f" Time Increase: {((avg_ekf_time/avg_simple_time)-1)*100:.1f}%")
    print(f"\nAverage Confidence:")
    print(f" Simple Fusion: {avg_simple_conf:.3f}")
    print(f" EKF Fusion: {avg_ekf_conf:.3f}")
    print(f" Confidence Change: {((avg_ekf_conf/avg_simple_conf)-1)*100:+.1f}%")
    print(f"\nEKF Advantages:")
    print(f" - Provides velocity estimates")
    print(f" - Maintains track continuity")
    print(f" - Handles occlusions better")
    print(f" - Smoother position estimates")
    print(f"\nResults saved to: {output_dir}")
    return comparison_system, all_comparisons
if __name__ == "__main__":
    # Run the comparison demo
    comparison_system, results = main_comparison_demo()
