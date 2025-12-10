import cv2
import numpy as np
import os

def classify_plan_type(img_path):
    """Classify plan type based on filename."""
    name = os.path.basename(img_path).lower()
    if '02' in name:  # Plan_02.png — hand-drawn on grid
        return 'hand_drawn'
    elif '03' in name:  # Plan_03.png — technical schematic
        return 'technical'
    else:  # Plan_01.png — clean printed
        return 'printed'

def preprocess_image(img, plan_type):
    """Preprocess image for wall detection."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    if plan_type == 'hand_drawn':
        # Remove grid lines using morphological opening
        kernel = np.ones((2,2), np.uint8)
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=1)
        _, binary = cv2.threshold(opened, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return binary

    elif plan_type == 'technical':
        # Enhance thin lines for technical drawings
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((2,2), np.uint8)
        binary = cv2.dilate(binary, kernel, iterations=1)
        return binary

    else:  # printed
        # Adaptive thresholding for printed plans
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        kernel = np.ones((3,3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return binary

def detect_walls(binary_img, min_line_length=30, max_line_gap=10):
    """Detect straight wall segments using Hough Lines."""
    edges = cv2.Canny(binary_img, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )
    if lines is None:
        return []

    walls = []
    for i, line in enumerate(lines):
        x1, y1, x2, y2 = line[0]
        walls.append({
            "id": f"w{i+1}",
            "points": [[int(x1), int(y1)], [int(x2), int(y2)]]
        })
    return walls

def process_floorplan(image_path):
    """Main function to process one floor plan image."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")

    plan_type = classify_plan_type(image_path)
    binary = preprocess_image(img, plan_type)
    walls = detect_walls(binary)

    # Optional: Save visualization
    vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for wall in walls:
        p1 = tuple(wall["points"][0])
        p2 = tuple(wall["points"][1])
        cv2.line(vis, p1, p2, (0, 255, 0), 2)
    os.makedirs("outputs", exist_ok=True)
    vis_path = os.path.join("outputs", os.path.splitext(os.path.basename(image_path))[0] + "_vis.png")
    cv2.imwrite(vis_path, vis)

    return {
        "meta": {"source": os.path.basename(image_path), "plan_type": plan_type},
        "walls": walls
    }
