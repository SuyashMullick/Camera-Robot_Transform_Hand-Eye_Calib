import numpy as np
import json
import os
import argparse
from scipy.spatial.transform import Rotation as R

def generate_random_transform(max_rotation_deg=45, max_translation_cm=20):
    """
    Generates a random 4x4 homogeneous transformation matrix.
    Rotation is random axis-angle roughly bounded by max_rotation_deg.
    Translation is random within bounding box of max_translation_cm.
    """
    # Random rotation
    # Generate a random unit vector for axis
    axis = np.random.rand(3)
    axis /= np.linalg.norm(axis)
    # Random angle between -max and +max degrees
    angle_rad = np.radians(np.random.uniform(-max_rotation_deg, max_rotation_deg))
    rot_vec = axis * angle_rad
    rotation = R.from_rotvec(rot_vec).as_matrix()

    # Random translation
    translation = np.random.uniform(-max_translation_cm, max_translation_cm, size=3)

    # Compose 4x4 matrix
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T

def inverse_transform(T):
    """Computes the inverse of a 4x4 homogeneous transform."""
    R_mat = T[:3, :3]
    t_vec = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R_mat.T
    T_inv[:3, 3] = -R_mat.T @ t_vec
    return T_inv

def add_noise(T, rot_noise_deg, trans_noise_cm):
    """
    Adds Gaussian noise to a transformation matrix.
    rot_noise_deg: standard deviation of rotation noise in degrees.
    trans_noise_cm: standard deviation of translation noise in cm.
    """
    if rot_noise_deg == 0 and trans_noise_cm == 0:
        return T.copy()

    # Rotation noise
    # Random axis
    axis = np.random.rand(3)
    axis /= np.linalg.norm(axis)
    # Random angle from Normal distribution
    angle_rad = np.radians(np.random.normal(0, rot_noise_deg))
    noise_rot_vec = axis * angle_rad
    noise_R = R.from_rotvec(noise_rot_vec).as_matrix()

    # Translation noise
    noise_t = np.random.normal(0, trans_noise_cm, size=3)

    # Apply noise
    # There are multiple ways to apply noise. Here we apply perturbation on the left (global) or right (local).
    # A common way for Pose measurement noise is T_noisy = T * T_perturbation (local noise)
    
    T_perturb = np.eye(4)
    T_perturb[:3, :3] = noise_R
    T_perturb[:3, 3] = noise_t
    
    T_noisy = T @ T_perturb
    return T_noisy

def generate_dataset(num_pairs, rot_noise_deg, trans_noise_cm):
    """
    Generates a dataset of (A, B) pairs for AX = XB.
    X is the unknown Hand-Eye calibration (Camera in Gripper or similar).
    A is Gripper movement (Robot base to Gripper or inverse).
    B is Camera movement (Camera to Target or inverse).
    
    Standard AX = XB formulation often assumes:
    A = T_g1_g2 (relative gripper motion)
    B = T_c1_c2 (relative camera motion)
    X = T_g_c (gripper to camera)
    
    Equation: A * X = X * B
    """
    
    # 1. Generate a constant "Ground Truth" X
    X_gt = generate_random_transform(max_rotation_deg=180, max_translation_cm=10) # Hand-eye is usually fixed but arbitrary

    samples = []

    # To generate A and B such that AX = XB, we pick a random A, calculate B = inv(X) * A * X.
    # But wait, A and B usually come from absolute poses.
    # Let's generate absolute poses for Gripper (T_base_gripper) at time 1 and 2.
    # Let's simulate N poses.
    
    gripper_poses = [generate_random_transform(max_rotation_deg=180, max_translation_cm=50) for _ in range(num_pairs + 1)]
    
    # Calculate corresponding Camera poses (T_base_camera) if we assume a fixed Target? 
    # Or usually AX=XB is derived from:
    # T_g1_g2 * T_g_c = T_g_c * T_c1_c2
    
    # Let's stick to the relative motion generation directly or generate absolute poses and derive relatives.
    # Generating absolute poses is more realistic.
    # T_c_w (camera to world) or T_w_c (world to camera) depends on the setup (eye-in-hand vs eye-to-hand).
    # Let's assume Eye-in-Hand.
    # Robot knows T_b_g (Base to Gripper).
    # Camera sees a static Target (Checkerboard). Camera computes T_c_t (Camera to Target).
    # We want X = T_g_c (Gripper to Camera).
    # Loop closure: T_b_g * T_g_c * T_c_t = T_b_t (Base to Target, constant)
    # Let T_b_t be constant.
    
    T_b_t = generate_random_transform() # Target in Base frame (unknown but constant)
    
    data_samples = []
    
    # We need pairs of movements. num_pairs usually means number of movements (i to j).
    # If we generate N+1 poses, we can get N pairs (0->1, 1->2, etc) or N pairs (0->i).
    # OpenCV calibrateHandEye takes lists of R_gripper2base, t_gripper2base, R_target2cam, t_target2cam.
    # So we should save the absolute poses too, it's easier for OpenCV.
    
    # However, to be strictly generic AX=XB, let's output A and B matrices as well.
    # OpenCV documentation says:
    # input: R_gripper2base, t_gripper2base (vector of poses)
    # input: R_target2cam, t_target2cam (vector of poses)
    # So we will generate lists of absolute poses.
    
    gripper_poses = []
    camera_poses = []
    
    gripper_poses_noisy = []
    camera_poses_noisy = []
    
    for _ in range(num_pairs):
        # Generate random Gripper pose T_b_g
        T_b_g = generate_random_transform(max_rotation_deg=180, max_translation_cm=50)
        
        # Calculate ideal Camera pose T_c_t (Camera to Target)
        # T_b_g * X * T_c_t = T_b_t
        # => T_c_t = inv(X) * inv(T_b_g) * T_b_t
        # Note: T_c_t is usually what the camera measures (Object in Camera frame).
        
        T_c_t = inverse_transform(X_gt) @ inverse_transform(T_b_g) @ T_b_t
        
        # Add noise to measurements
        # Robot encoder noise is usually small, but let's allow adding it
        # Camera noise is usually higher
        
        # In this script, we apply noise to the recorded matrices
        T_b_g_noisy = add_noise(T_b_g, rot_noise_deg/10.0, trans_noise_cm/10.0) # Robot is precise
        T_c_t_noisy = add_noise(T_c_t, rot_noise_deg, trans_noise_cm) # Camera is noisy
        
        gripper_poses.append(T_b_g)
        camera_poses.append(T_c_t)
        
        gripper_poses_noisy.append(T_b_g_noisy)
        camera_poses_noisy.append(T_c_t_noisy)
        
    return {
        "ground_truth_X": X_gt.tolist(),
        "ground_truth_T_target_base": T_b_t.tolist(),
        "noise_params": {"rot_deg": rot_noise_deg, "trans_cm": trans_noise_cm},
        "samples": [
            {
                "id": i,
                "T_base_gripper": gripper_poses[i].tolist(),
                "T_camera_target": camera_poses[i].tolist(),
                "T_base_gripper_noisy": gripper_poses_noisy[i].tolist(),
                "T_camera_target_noisy": camera_poses_noisy[i].tolist()
            }
            for i in range(num_pairs)
        ]
    }

def save_dataset(filename, data):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Dataset saved to {filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic hand-eye calibration dataset")
    parser.add_argument("--output", type=str, default="samples/synthetic_dataset.json", help="Output JSON file")
    parser.add_argument("--pairs", type=int, default=20, help="Number of pose pairs")
    parser.add_argument("--rot_noise", type=float, default=0.5, help="Rotation noise std dev (degrees)")
    parser.add_argument("--trans_noise", type=float, default=0.5, help="Translation noise std dev (cm)")
    
    args = parser.parse_args()
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    data = generate_dataset(args.pairs, args.rot_noise, args.trans_noise)
    save_dataset(args.output, data)
