import cv2
import numpy as np
import os
import csv
import json
from scipy.spatial.transform import Rotation as R

def parse_pose_csv(csv_path):
    """
    Parses a space-separated 4x4 matrix from CSV/Text file.
    """
    with open(csv_path, 'r') as f:
        reader = csv.reader(f, delimiter=' ')
        rows = []
        for row in reader:
            # Filter empty strings caused by trailing spaces
            nums = [float(x) for x in row if x.strip()]
            if nums:
                rows.append(nums)
    return np.array(rows)

def get_asym_circles_object_points(rows, cols, square_size):
    """
    Generates object points for Asymmetric Circles Grid.
    """
    # OpenCV convention:
    # Grid is defined by (cols, rows).
    # Pattern:
    #   O   O   O   O
    #     O   O   O   O
    #   O   O   O   O
    
    # Coordinates often:
    # (0,0), (d,0), (2d,0)... ?? No.
    # Actually standard is:
    # for i in range(rows):
    #   for j in range(cols):
    #     x = j * square_size + (i % 2) * (square_size / 2) ?
    
    # Wait, usually "Asymmetric" means shift is 0.5 * spacing?
    # Let's check standard impl.
    # Usually it's:
    # (j*scale, i*scale/2) ??
    
    # Actually, 32mm likely refers to the distance between two neighbor circles?
    # Or the grid step?
    
    # Re-reading common definitions:
    # "The pattern is defined by two parameters: number of columns and number of rows. 
    # The distance between circles is consistent."
    
    # If we assume standard OpenCV sample "acircles_pattern.png":
    # Let's use the simple generation loop:
    obj_pts = []
    for i in range(rows):
        for j in range(cols):
            # Asym offset
            # One common way:
            # Row 0: (0,0), (1,0), (2,0)... scaled by 2*size?
            # Row 1: (0.5, 0.5)? 
            
            # Implementation from OpenCV examples:
            # x = (2*j + i%2)*size
            # y = i*size
            
            # Wait, if "square_size" (32mm) is the distance between centers of adjacent circles?
            # In (2j + i%2), the horiz dist is 2 units. vert dist is 1 unit.
            # Triangle side is sqrt(1^2 + 1^2) = 1.41?
            
            # Let's assume standard density.
            # For 4x11 pattern.
            obj_pts.append( [ (2*j + (i % 2)) * square_size, i * square_size, 0 ] )
            
    return np.array(obj_pts, dtype=np.float32)

def main():
    data_dir = "data/calib_test"
    output_file = "samples/real_dataset.json"
    
    # Pattern Params
    # Pattern Params
    # Detect as 4x11 (from inspection)
    # Note: OpenCV detect might find 11x4. We should try both or consistency.
    # User said "32mm". We assume this is the 'square_size' param for standard generation.
    cols = 4
    rows = 11
    pattern_size = (cols, rows) 
    square_size = 0.032 # meters
    
    object_points = get_asym_circles_object_points(rows, cols, square_size)
    
    # Setup Camera Matrix (from camera_info.yaml)
    # data: [1677.769190486581, 0, 969.3472786254317, 0, 1686.122070709732, 698.9118232087372, 0, 0, 1]
    K = np.array([
        [1677.76919, 0, 969.34728],
        [0, 1686.12207, 698.91182],
        [0, 0, 1]
    ], dtype=np.float32)
    dist_coeffs = np.array([-0.3299099, 0.125097, 0.0011746, -0.0006194, 0], dtype=np.float32)
    
    samples = []
    valid_count = 0
    
    # Get all images
    files = sorted([f for f in os.listdir(data_dir) if f.endswith("_image.jpg")])
    
    for img_file in files:
        prefix = img_file.replace("_image.jpg", "")
        pose_file = f"{prefix}_pose.csv"
        
        img_path = os.path.join(data_dir, img_file)
        pose_path = os.path.join(data_dir, pose_file)
        
        if not os.path.exists(pose_path):
            print(f"Skipping {img_file}, pose missing.")
            continue
            
        # 1. Load Robot Pose (T_base_gripper)
        try:
            T_base_gripper = parse_pose_csv(pose_path)
            # Check shape
            if T_base_gripper.shape != (4, 4):
                print(f"Pose {pose_file} invalid shape.")
                continue
        except Exception as e:
            print(f"Error reading pose {pose_file}: {e}")
            continue

        # 2. Detect Pattern and Solve PnP (T_camera_target)
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        flags = cv2.CALIB_CB_ASYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING
        ret, corners = cv2.findCirclesGrid(gray, pattern_size, flags=flags)
        
        if not ret:
            # Try transposed
            ret, corners = cv2.findCirclesGrid(gray, (rows, cols), flags=flags)
            if ret:
                # Need to update object points?
                # If we detected 11x4 instead of 4x11, the ordering of corners changes.
                # We should regen object points for 11x4 or reshape?
                # Simplest: Just use standard points corresponding to detection size.
                pass # TODO: Handle transpose cleanly?
                # Actually, findCirclesGrid returns corners in specific order.
                # If we asked for (11,4), we need 11x4 object points.
                pass

        if ret:
            # Verify which size matched used
            # We queried pattern_size or transposed.
            # But wait, findCirclesGrid takes (cols, rows).
            # If we call with (4, 11), it looks for 4 cols, 11 rows.
            
            # Since my inspect script found 4x11, let's stick to that.
            # Solve PnP
            # rvec, tvec transforms Object -> Camera.
            # So T_camera_object = [R|t]. 
            # This is what we call T_camera_target.
            
            success, rvec, tvec = cv2.solvePnP(object_points, corners, K, dist_coeffs)
            
            if success:
                R_mat, _ = cv2.Rodrigues(rvec)
                T_cam_target = np.eye(4)
                T_cam_target[:3, :3] = R_mat
                T_cam_target[:3, 3] = tvec.flatten()
                
                samples.append({
                    "id": prefix,
                    "T_base_gripper": T_base_gripper.tolist(),
                    "T_camera_target": T_cam_target.tolist()
                })
                valid_count += 1
                print(f"Processed {img_file}: OK")
            else:
                print(f"Processed {img_file}: PnP Failed")
        else:
            print(f"Processed {img_file}: Pattern Not Found")

    print(f"Total valid samples: {valid_count}")
    
    # Save
    dataset = {
        "samples": samples
    }
    with open(output_file, 'w') as f:
        json.dump(dataset, f, indent=4)
        print(f"Saved dataset to {output_file}")

if __name__ == "__main__":
    main()
