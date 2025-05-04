import cv2
import numpy as np
import json
import argparse
import os
from scipy.spatial.transform import Rotation as R

def load_dataset(filename):
    with open(filename, 'r') as f:
        data = json.load(f)
    return data

def inverse_transform(T):
    """Computes the inverse of a 4x4 homogeneous transform."""
    R_mat = T[:3, :3]
    t_vec = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R_mat.T
    T_inv[:3, 3] = -R_mat.T @ t_vec
    return T_inv

def check_rotation_matrix(R):
    """Assertion to check if R is a valid rotation matrix."""
    det = np.linalg.det(R)
    if not np.isclose(det, 1.0, atol=1e-3):
        raise ValueError(f"Invalid rotation matrix (det={det:.4f})")

def solve_handeye_calibration(data, method="TSAI"):
    """
    Parses dataset and solves AX=XB.
    """
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []
    
    samples = data["samples"]
    # print(f"Number of pose pairs used: {len(samples)}")
    
    for sample in samples:
        # Use noisy data if available, else clean
        if "T_base_gripper_noisy" in sample:
            T_b_g = np.array(sample["T_base_gripper_noisy"])
            T_c_t = np.array(sample["T_camera_target_noisy"])
        else:
             # Real data case
             T_b_g = np.array(sample["T_base_gripper"])
             T_c_t = np.array(sample["T_camera_target"])
        
        # Parse Rotation and Translation
        R_b_g = T_b_g[:3, :3]
        t_b_g = T_b_g[:3, 3]
        
        R_c_t = T_c_t[:3, :3]
        t_c_t = T_c_t[:3, 3]
        
        # Sanity Checks
        try:
            check_rotation_matrix(R_b_g)
            check_rotation_matrix(R_c_t)
        except ValueError as e:
            # print(f"Warning: Skipping sample ID {sample.get('id')} due to invalid rotation: {e}")
            continue

        # OpenCV expects lists
        R_gripper2base.append(R_b_g)
        t_gripper2base.append(t_b_g)
        
        R_target2cam.append(R_c_t)
        t_target2cam.append(t_c_t)
        
    if len(R_gripper2base) < 3:
        raise ValueError("Not enough valid samples to solve calibration.")

    # Select method
    method_dict = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS
    }
    
    if method not in method_dict:
        raise ValueError(f"Unknown method {method}")
        
    method_enum = method_dict[method]
    
    R_est, t_est = cv2.calibrateHandEye(
        R_gripper2base, t_gripper2base,
        R_target2cam, t_target2cam,
        method=method_enum
    )
    
    X_est = np.eye(4)
    X_est[:3, :3] = R_est
    X_est[:3, 3] = t_est.flatten()
    
    return X_est

def main():
    parser = argparse.ArgumentParser(description="Solve AX=XB Hand-Eye Calibration")
    parser.add_argument("--input", type=str, default="samples/synthetic_dataset.json", help="Input dataset JSON")
    parser.add_argument("--output", type=str, default="calibration_result.json", help="Output result JSON")
    parser.add_argument("--method", type=str, default="TSAI", choices=["TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"], help="Calibration method")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        return

    data = load_dataset(args.input)
    
    try:
        X_est = solve_handeye_calibration(data, args.method)
    except Exception as e:
        print(f"Calibration failed: {e}")
        return

    print(f"Calibration Method: {args.method}")
    print("-" * 30)
    print("Estimated Transform X:")
    print(X_est)
    
    result = {
        "method": args.method,
        "estimated_X": X_est.tolist()
    }

    # Extract Ground Truth for error comparison (if available)
    if "ground_truth_X" in data:
        X_gt = np.array(data["ground_truth_X"])
        
        # Calculate Errors
        R_gt = X_gt[:3, :3]
        R_est = X_est[:3, :3]
        R_diff = R_gt.T @ R_est
        r = R.from_matrix(R_diff)
        rot_error_deg = np.degrees(np.linalg.norm(r.as_rotvec()))
        
        t_gt = X_gt[:3, 3]
        t_est = X_est[:3, 3]
        trans_error_cm = np.linalg.norm(t_est - t_gt)
        
        print("-" * 30)
        print(f"Rotation Error:    {rot_error_deg:.4f} degrees")
        print(f"Translation Error: {trans_error_cm:.4f} cm")
        print("-" * 30)
        
        result["errors"] = {
            "rotation_deg": rot_error_deg,
            "translation_cm": trans_error_cm
        }
        result["ground_truth_X"] = X_gt.tolist()
    else:
        print("-" * 30)
        print("No Ground Truth available for error calculation.")
        print("-" * 30)

    
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=4)
        print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
