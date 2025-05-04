import cv2
import numpy as np
import json
import argparse
import sys
import os
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

# Add src to path to import solver
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.solver import solve_handeye_calibration

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def compute_errors(A, B, X):
    """
    Computes Error E = AX - XB.
    Returns translation error (norm of t component of E)
    and rotation error (angle of R component of E, or R_A * R_X * R_B^T * R_X^T).
    
    Actually, commonly used metric is:
    AX = XB  =>  A = X B X^-1
    Error in Rotation: Geodesic distance between R_A and R_X R_B R_X^T.
    Error in Translation: Norm of (t_A - (R_X t_B + t_X - R_A t_X)).
       (Derived from (R_A t_X + t_A) = (R_X R_B t_X + R_X t_B + t_X) ... wait)
    
    User proposed: E = AX - XB.
    E is a 4x4 matrix.
    We can look at norm(E[:3,3]) for translation residual?
    And angle of E[:3,:3]? E[:3,:3] is R_A R_X - R_X R_B.
    This is difference of matrices.
    
    Let's stick to the physical meaning:
    Diff between LHS (AX) and RHS (XB).
    LHS_pos = R_A t_X + t_A
    RHS_pos = R_X t_B + t_X
    Trans_Err = || LHS_pos - RHS_pos ||
    
    LHS_rot = R_A R_X
    RHS_rot = R_X R_B
    Rot_Err = Geodesic(LHS_rot, RHS_rot)
    """
    
    R_A = A[:3, :3]
    t_A = A[:3, 3]
    
    R_B = B[:3, :3]
    t_B = B[:3, 3]
    
    R_X = X[:3, :3]
    t_X = X[:3, 3]
    
    # LHS: Motion of X-transformed frame resulting from A
    # (gripper moves by A, so camera moves by A?) 
    # Wait: AX = XB.
    # LHS = (A * X) transformation
    LHS = A @ X
    
    # RHS = (X * B) transformation
    RHS = X @ B
    
    # Translation Difference
    t_diff = np.linalg.norm(LHS[:3, 3] - RHS[:3, 3])
    
    # Rotation Difference
    # R_diff = LHS_R * RHS_R^T
    R_diff_mat = LHS[:3, :3] @ RHS[:3, :3].T
    
    # Trace method for angle
    # angle = arccos( (tr(R) - 1) / 2 )
    # Clip trace to [-1, 3] safety equivalent for [1, 1+2cos] -> [-1, 1] range of arg?
    # tr(R) = 1 + 2cos(theta) -> cos(theta) = (tr - 1)/2
    tr = np.trace(R_diff_mat)
    cos_theta = (tr - 1) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    rot_diff_rad = np.arccos(cos_theta)
    rot_diff_deg = np.degrees(rot_diff_rad)
    
    return t_diff, rot_diff_deg

def evaluate_residuals(samples, X):
    """
    Computes residuals for all pairs.
    """
    rot_errors = []
    trans_errors = []
    
    indices = range(len(samples))
    # All pairs (i, j)
    import itertools
    pairs = list(itertools.combinations(indices, 2))
    
    print(f"Checking consistency over {len(pairs)} pairs...")
    
    for i, j in pairs:
        # Get absolute poses
        # A is relative motion of Gripper: A = Tg_i-1 * Tg_j  (Motion from i to j)
        # Note: T_base_gripper is Pose of Gripper in Base.
        # Tg_i = T_base_gripper[i]
        # Motion from i to j in Base frame? Or Gripper frame?
        # Hand-Eye equation AX=XB typically relates inter-station movement.
        # A is usually motion of gripper station i to j.
        # A = T_g(i)^{-1} * T_g(j)  (Motion in gripper frame)
        # B = T_c(i)^{-1} * T_c(j)  (Motion in camera frame)
        # CHECK: Standard Tsai/Lenz notation.
        # Yes, A and B are relative motions between station i and j.
        
        # Sample dict keys: "T_base_gripper", "T_camera_target"
        # Wait. "T_camera_target" is Pose of Target in Camera.
        # So T_c = T_camera_target?
        # Typically B is motion of CAMERA.
        # T_c_i = Pose of Camera in World? Or Pose of Target in Camera?
        # Standard Setup:
        # A = inv(T_b_g_i) * T_b_g_j  (Gripper relative movement)
        # B = T_c_g_i * inv(T_c_g_j) ? No.
        
        # Let's derive or recall:
        # T_g_i * X * T_c_t_i = T_base_target (Constant)?
        # If Target is fixed in Base (or fixed relative to base).
        # T_b_g * T_g_c * T_c_t = T_b_t
        # T_b_g_i * X * T_c_t_i = T_b_t
        # T_b_g_j * X * T_c_t_j = T_b_t
        
        # Equate:
        # T_b_g_i * X * T_c_t_i = T_b_g_j * X * T_c_t_j
        # inv(T_b_g_j) * T_b_g_i * X = X * T_c_t_j * inv(T_c_t_i)
        
        # A = inv(T_b_g_j) * T_b_g_i   (Move from j to i in Gripper base? Or Base?)
        # Let's check:
        # A * X = X * B
        
        # Let A = inv(T_b_g_i) * T_b_g_j  (Motion from i to j expressed in gripper frame i)
        # Then T_b_g_j = T_b_g_i * A
        
        # Substitute into consistency:
        # T_b_g_i * A * X * T_c_t_j = T_b_g_i * X * T_c_t_i
        # A * X * T_c_t_j = X * T_c_t_i
        # A * X = X * (T_c_t_i * inv(T_c_t_j))
        
        # So B = T_c_t_i * inv(T_c_t_j)
        
        Tg_i = np.array(samples[i]["T_base_gripper"])
        Tg_j = np.array(samples[j]["T_base_gripper"])
        
        # Use T_camera_target (Target in Camera)
        Tc_t_i = np.array(samples[i]["T_camera_target"])
        Tc_t_j = np.array(samples[j]["T_camera_target"])
        
        # A: Relative gripper motion
        A = np.linalg.inv(Tg_i) @ Tg_j
        
        # B: Relative camera motion (derived from target observs)
        # B = Tc_t_i @ inv(Tc_t_j)
        B = Tc_t_i @ np.linalg.inv(Tc_t_j)
        
        t_err_mm, r_err_deg = compute_errors(A, B, X)
        
        # Convert to mm
        trans_errors.append(t_err_mm * 1000.0)
        rot_errors.append(r_err_deg)
        
    return np.array(trans_errors), np.array(rot_errors)



def run_robustness_test(samples, num_iterations=100, subset_size=10, method="TSAI"):
    print(f"\nRunning Robustness Test ({num_iterations} iters, subset={subset_size}, method={method})...")
    
    rot_vecs = []
    t_vecs = []
    
    for k in range(num_iterations):
        # Random subset
        subset = np.random.choice(samples, subset_size, replace=False)
        
        # Create minimal dataset structure for solver
        data = {"samples": list(subset)}
        
        try:
            # Suppress prints from solver?
            # Doing a simple redirect or just ignoring
            X_est = solve_handeye_calibration(data, method=method)
            
            # Extract R, t
            R_est = X_est[:3, :3]
            t_est = X_est[:3, 3]
            
            r = R.from_matrix(R_est)
            rot_vecs.append(r.as_rotvec())
            t_vecs.append(t_est)
            
        except Exception:
            continue
            
    rot_vecs = np.array(rot_vecs)
    t_vecs = np.array(t_vecs)
    
    # Calculate Std Dev
    if len(rot_vecs) > 1:
        rot_std = np.std(np.linalg.norm(rot_vecs - np.mean(rot_vecs, axis=0), axis=1)) # Approx variation in magnitude? 
        # Better: Std of each component, or mean angular deviation?
        # Let's verify deviation from Mean Rotation.
        mean_rot_vec = np.mean(rot_vecs, axis=0)
        mean_R = R.from_rotvec(mean_rot_vec) # Approx mean R
        
        # Angular deviation of each sample from MEAN
        # theta = norm of (R_sample * R_mean^T)
        devs = []
        for rv in rot_vecs:
             r_curr = R.from_rotvec(rv)
             r_diff = r_curr * mean_R.inv()
             devs.append(np.linalg.norm(r_diff.as_rotvec()))
        
        rot_dev_deg = np.degrees(np.array(devs))
        rot_std_deg = np.std(rot_dev_deg)
        rot_mean_dev_deg = np.mean(rot_dev_deg)
        
        t_std_mm = np.std(t_vecs, axis=0) * 1000.0
        t_norm_std_mm = np.mean(np.std(t_vecs, axis=0)) * 1000 # Average std across XYZ
        
        return rot_mean_dev_deg, t_norm_std_mm
    else:
        return 0, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="samples/real_dataset.json")
    parser.add_argument("--result", default="calibration_result_real.json")
    args = parser.parse_args()
    
    if not os.path.exists(args.data) or not os.path.exists(args.result):
        print("Data or Result file missing.")
        return

    dataset = load_json(args.data)
    result = load_json(args.result)
    
    samples = dataset["samples"]
    X_est = np.array(result["estimated_X"])
    
    print(f"Evaluated X:\n{X_est}")
    
    # 1. Internal Consistency (Residuals)
    t_errs, r_errs = evaluate_residuals(samples, X_est)
    
    # 2. Robustness Test
    method = result.get("method", "TSAI")
    subset_size = max(5, int(len(samples) * 0.7)) # Use 70% or at least 5
    rot_stab, t_stab = run_robustness_test(samples, num_iterations=50, subset_size=subset_size, method=method)
    
    print("-" * 40)
    print("Internal Consistency Checks (AX - XB residuals)")
    print("-" * 40)
    print(f"Translation Residuals (mm): Mean={np.mean(t_errs):.4f}, Std={np.std(t_errs):.4f}, Max={np.max(t_errs):.4f}")
    print(f"Rotation Residuals (deg):    Mean={np.mean(r_errs):.4f}, Std={np.std(r_errs):.4f}, Max={np.max(r_errs):.4f}")
    
    print("-" * 40)
    print("Robustness / Stability Analysis")
    print("-" * 40)
    print(f"Method: {method}")
    print(f"Subset Size: {subset_size}/{len(samples)}")
    print(f"Rotation Variability (Mean Dev): {rot_stab:.4f} deg")
    print(f"Translation Variability (Mean Std): {t_stab:.4f} mm")
    print("-" * 40)



if __name__ == "__main__":
    main()
