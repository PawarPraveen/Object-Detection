"""
Utility functions for lane detection pipeline.
Includes image processing, ROI masking, and visualization.
"""

import cv2
import numpy as np


def resize_frame(frame, target_width, target_height):
    """
    Resize frame to target resolution while maintaining aspect ratio.
    
    Args:
        frame: Input image frame
        target_width: Target width in pixels
        target_height: Target height in pixels
    
    Returns:
        Resized frame
    """
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)


def convert_to_grayscale(frame):
    """
    Convert RGB/BGR frame to grayscale.
    
    Args:
        frame: Input color image frame
    
    Returns:
        Grayscale frame
    """
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(frame, kernel_size=5):
    """
    Apply Gaussian blur to reduce noise and smooth image.
    
    Args:
        frame: Input image frame
        kernel_size: Size of the Gaussian kernel (must be odd)
    
    Returns:
        Blurred frame
    """
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)


def apply_canny_edge_detection(frame, low_threshold=50, high_threshold=150):
    """
    Apply Canny edge detection to identify lane boundaries.
    
    Args:
        frame: Input grayscale image frame
        low_threshold: Lower threshold for edge detection
        high_threshold: Upper threshold for edge detection
    
    Returns:
        Edge-detected frame (binary image)
    """
    return cv2.Canny(frame, low_threshold, high_threshold)


def apply_roi_mask(frame, vertices=None):
    """
    Apply Region of Interest (ROI) mask to process only the lane area.
    Optimization: Focus on bottom half of frame where lanes are visible.
    
    Args:
        frame: Input image frame (binary or grayscale)
        vertices: Vertices of polygon for ROI (if None, defaults to bottom half)
    
    Returns:
        Masked frame with ROI applied
    """
    height, width = frame.shape[:2]
    
    # Default ROI: bottom half of frame (optimization for lane detection)
    if vertices is None:
        vertices = np.array([
            [0, height // 2],           # Top-left
            [0, height],                 # Bottom-left
            [width, height],             # Bottom-right
            [width, height // 2]         # Top-right
        ], np.int32)
    
    # Create mask
    mask = np.zeros_like(frame)
    cv2.fillPoly(mask, [vertices], 255)
    
    # Apply mask
    masked_frame = cv2.bitwise_and(frame, mask)
    
    return masked_frame


def detect_lanes_hough(frame, rho=2, theta=np.pi/180, threshold=50, 
                       min_line_length=50, max_line_gap=10):
    """
    Detect lanes using Hough Line Transform.
    
    Args:
        frame: Input binary image (edge-detected)
        rho: Distance resolution of accumulator in pixels
        theta: Angle resolution of accumulator in radians
        threshold: Minimum votes (intersections) to detect a line
        min_line_length: Minimum length of line segment
        max_line_gap: Maximum gap between line segments
    
    Returns:
        Array of detected lines [[x1, y1, x2, y2], ...]
    """
    lines = cv2.HoughLinesP(
        frame,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )
    
    return lines if lines is not None else np.array([], dtype=np.int32)


def draw_lanes(frame, lines, color=(0, 255, 0), thickness=3):
    """
    Draw detected lanes on the original frame.
    
    Args:
        frame: Original BGR image frame
        lines: Array of detected lines from Hough transform
        color: Color of lines in BGR format
        thickness: Thickness of drawn lines
    
    Returns:
        Frame with drawn lanes
    """
    output_frame = frame.copy()
    
    if len(lines) > 0:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(output_frame, (x1, y1), (x2, y2), color, thickness)
    
    return output_frame


def put_fps_text(frame, fps, position=(30, 60), font_scale=1.5, thickness=2, color=(0, 255, 0)):
    """
    Overlay FPS counter on the frame.
    
    Args:
        frame: Input BGR image frame
        fps: FPS value to display
        position: (x, y) position for text
        font_scale: Font size scale
        thickness: Text thickness
        color: Text color in BGR format
    
    Returns:
        Frame with FPS text overlay
    """
    output_frame = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"FPS: {fps:.1f}"
    cv2.putText(output_frame, text, position, font, font_scale, color, thickness)
    
    return output_frame
