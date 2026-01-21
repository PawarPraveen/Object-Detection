"""
Lane Detection Pipeline with FPS Measurement

A classic computer vision approach to lane detection using:
- Canny edge detection
- Hough Line Transform
- Region of Interest (ROI) masking for optimization

This script processes video at multiple resolutions and measures FPS performance.
"""

import cv2
import sys
import time
import os
from pathlib import Path

# Import utility functions
sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    resize_frame, convert_to_grayscale, apply_gaussian_blur,
    apply_canny_edge_detection, apply_roi_mask, detect_lanes_hough,
    draw_lanes, put_fps_text
)


class LaneDetectionPipeline:
    """Lane detection pipeline with configurable resolution and optimization."""
    
    def __init__(self, video_path, target_width, target_height, use_roi=True):
        """
        Initialize lane detection pipeline.
        
        Args:
            video_path: Path to input video file
            target_width: Target frame width for processing
            target_height: Target frame height for processing
            use_roi: Whether to apply ROI optimization (bottom half cropping)
        """
        self.video_path = video_path
        self.target_width = target_width
        self.target_height = target_height
        self.use_roi = use_roi
        
        # Performance metrics
        self.total_frames = 0
        self.total_time = 0
        self.fps = 0
    
    def process_frame(self, frame):
        """
        Process a single frame through the lane detection pipeline.
        
        Pipeline steps:
        1. Resize frame to target resolution
        2. Convert to grayscale
        3. Apply Gaussian blur (noise reduction)
        4. Apply Canny edge detection
        5. Apply ROI mask (optimization: bottom half only)
        6. Detect lanes using Hough Line Transform
        7. Draw lanes on original frame
        
        Args:
            frame: Input BGR image frame
        
        Returns:
            Processed frame with detected lanes drawn
        """
        # Step 1: Resize frame
        frame_resized = resize_frame(frame, self.target_width, self.target_height)
        
        # Step 2: Convert to grayscale
        frame_gray = convert_to_grayscale(frame_resized)
        
        # Step 3: Apply Gaussian blur for noise reduction
        frame_blurred = apply_gaussian_blur(frame_gray, kernel_size=5)
        
        # Step 4: Apply Canny edge detection
        frame_edges = apply_canny_edge_detection(frame_blurred, low_threshold=50, high_threshold=150)
        
        # Step 5: Apply ROI mask (OPTIMIZATION)
        # Only process bottom half of frame where lanes are visible
        # This reduces computation and improves FPS
        if self.use_roi:
            frame_roi = apply_roi_mask(frame_edges, vertices=None)
        else:
            frame_roi = frame_edges
        
        # Step 6: Detect lanes using Hough Line Transform
        lines = detect_lanes_hough(
            frame_roi,
            rho=2,
            theta=3.14159 / 180,  # 1 degree
            threshold=50,
            min_line_length=50,
            max_line_gap=10
        )
        
        # Step 7: Draw detected lanes on original resized frame
        output_frame = draw_lanes(frame_resized, lines, color=(0, 255, 0), thickness=2)
        
        return output_frame
    
    def run(self):
        """
        Run lane detection pipeline on video and measure FPS.
        
        Returns:
            Dictionary with performance metrics
        """
        # Open video file
        if not os.path.exists(self.video_path):
            print(f"Error: Video file not found at {self.video_path}")
            return {"fps": 0, "total_frames": 0, "total_time": 0}
        
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video file {self.video_path}")
            return {"fps": 0, "total_frames": 0, "total_time": 0}
        
        print(f"\nProcessing video at {self.target_width}x{self.target_height}")
        print(f"ROI Optimization: {'Enabled' if self.use_roi else 'Disabled'}")
        
        start_time = time.time()
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Process frame
            output_frame = self.process_frame(frame)
            
            # Display output (optional - may slow down FPS measurement)
            # Uncomment to visualize:
            # cv2.imshow("Lane Detection", output_frame)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break
            
            frame_count += 1
        
        end_time = time.time()
        
        # Calculate metrics
        total_time = end_time - start_time
        fps = frame_count / total_time if total_time > 0 else 0
        
        self.total_frames = frame_count
        self.total_time = total_time
        self.fps = fps
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        
        return {
            "fps": fps,
            "total_frames": frame_count,
            "total_time": total_time,
            "resolution": f"{self.target_width}x{self.target_height}",
            "roi_enabled": self.use_roi
        }


def create_test_video(output_path, width=1920, height=1080, fps=30, duration=5):
    """
    Create a synthetic test video for demonstration.
    Generates moving diagonal lines to simulate lane-like features.
    
    Args:
        output_path: Output video file path
        width: Video width in pixels
        height: Video height in pixels
        fps: Frames per second
        duration: Video duration in seconds
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = fps * duration
    
    print(f"Generating test video: {output_path}")
    
    for frame_idx in range(total_frames):
        # Create blank frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add gradient background
        frame[:, :] = [30, 30, 30]  # Dark gray background
        
        # Simulate left lane (diagonal white line)
        offset = int((frame_idx / total_frames) * 100) % 200
        x1_left = 300 + offset
        y1_left = 0
        x2_left = 400 + offset
        y2_left = height
        cv2.line(frame, (x1_left, y1_left), (x2_left, y2_left), (255, 255, 255), 5)
        
        # Simulate right lane (diagonal white line)
        x1_right = 1300 + offset
        y1_right = 0
        x2_right = 1400 + offset
        y2_right = height
        cv2.line(frame, (x1_right, y1_right), (x2_right, y2_right), (255, 255, 255), 5)
        
        # Add some noise to make it more realistic
        noise = np.random.randint(-10, 10, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        out.write(frame)
    
    out.release()
    print(f"Test video created: {output_path}\n")


def main():
    """
    Main entry point for lane detection with FPS measurement.
    Tests at two resolutions: 640x360 and 1280x720
    """
    # Setup paths
    project_root = Path(__file__).parent.parent
    video_path = project_root / "data" / "driving.mp4"
    results_file = project_root / "results" / "fps_results.txt"
    
    # Create test video if it doesn't exist
    if not video_path.exists():
        print("Test video not found. Creating synthetic test video...")
        create_test_video(str(video_path), width=1920, height=1080, fps=30, duration=10)
    
    # Test resolutions
    test_configs = [
        {"width": 640, "height": 360, "name": "SD (640x360)"},
        {"width": 1280, "height": 720, "name": "HD (1280x720)"}
    ]
    
    results_summary = []
    
    print("=" * 60)
    print("Lane Detection Pipeline - FPS Measurement")
    print("=" * 60)
    
    # Run pipeline at each resolution
    for config in test_configs:
        pipeline = LaneDetectionPipeline(
            video_path=str(video_path),
            target_width=config["width"],
            target_height=config["height"],
            use_roi=True  # Enable ROI optimization
        )
        
        results = pipeline.run()
        results["name"] = config["name"]
        results_summary.append(results)
        
        print(f"\n{config['name']} Results:")
        print(f"  FPS: {results['fps']:.2f}")
        print(f"  Total Frames: {results['total_frames']}")
        print(f"  Total Time: {results['total_time']:.2f}s")
        print(f"  ROI Optimization: {'Yes' if results['roi_enabled'] else 'No'}")
    
    # Save results to file
    print("\n" + "=" * 60)
    print("Saving results to:", results_file)
    print("=" * 60)
    
    with open(results_file, 'w') as f:
        f.write("Lane Detection Pipeline - FPS Measurement Results\n")
        f.write("=" * 60 + "\n\n")
        
        for result in results_summary:
            f.write(f"Resolution: {result['name']} ({result['resolution']})\n")
            f.write(f"  FPS: {result['fps']:.2f}\n")
            f.write(f"  Total Frames Processed: {result['total_frames']}\n")
            f.write(f"  Processing Time: {result['total_time']:.2f} seconds\n")
            f.write(f"  ROI Optimization: {'Enabled' if result['roi_enabled'] else 'Disabled'}\n")
            f.write(f"  Frame Processing Time: {(1000 / result['fps']):.2f} ms/frame\n\n")
        
        # Add analysis
        f.write("Performance Analysis:\n")
        f.write("-" * 60 + "\n")
        
        if len(results_summary) >= 2:
            fps_640 = results_summary[0]['fps']
            fps_1280 = results_summary[1]['fps']
            
            if fps_640 > 0:
                speedup_ratio = fps_1280 / fps_640
                f.write(f"FPS Ratio (1280x720 / 640x360): {speedup_ratio:.2f}x\n")
                f.write(f"Pixel Processing Ratio: 2.67x (1280x720 has 2.67x more pixels)\n")
                f.write(f"Efficiency: {'Good' if speedup_ratio >= 0.4 else 'Expected degradation'} \n\n")
    
    print(f"\nResults saved to: {results_file}")
    print("\nLane detection pipeline completed successfully!")


if __name__ == "__main__":
    # Import numpy for synthetic video generation
    import numpy as np
    
    main()
