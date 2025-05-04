import numpy as np
import os
import argparse
import sys
from generate_dataset import generate_dataset
from solver import solve_handeye_calibration
import numpy as np
from scipy.spatial.transform import Rotation as R
from visualization_utils import plot_noise_vs_error

def run_benchmark(max_noise=3.0, steps=10, pairs=20):
    noise_levels = np.linspace(0, max_noise, steps)
    rot_errors = []
    trans_errors = []
    
    print(f"Running benchmark with {steps} steps up to {max_noise} deg/cm noise...")
    print(f"{'Noise':<10} | {'Rot Err (deg)':<15} | {'Trans Err (cm)':<15}")
    print("-" * 50)
    
    for noise in noise_levels:
        # Generate data
        data = generate_dataset(num_pairs=pairs, rot_noise_deg=noise, trans_noise_cm=noise)
        
        # Determine Ground Truth X
        X_gt = np.array(data["ground_truth_X"])
        
        # Run Solver (TSAI) via Refactored Function
        try:
            X_est = solve_handeye_calibration(data, method="TSAI")
            R_est = X_est[:3, :3]
            t_est = X_est[:3, 3]
            
            # Error Calculation
            R_gt = X_gt[:3, :3]
            R_diff = R_gt.T @ R_est
            r = R.from_matrix(R_diff)
            r_err = np.degrees(np.linalg.norm(r.as_rotvec()))
            
            t_gt = X_gt[:3, 3]
            t_err = np.linalg.norm(t_est - t_gt)
            
        except Exception as e:
            # print(f"Solver failed at noise {noise}: {e}") # Optional verbosity
            r_err = np.nan
            t_err = np.nan
        
        rot_errors.append(r_err)
        trans_errors.append(t_err)
        
        print(f"{noise:<10.2f} | {r_err:<15.4f} | {t_err:<15.4f}")
        
    return noise_levels, rot_errors, trans_errors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Hand-Eye Calibration Robustness")
    parser.add_argument("--max_noise", type=float, default=2.0, help="Maximum noise level (deg/cm)")
    parser.add_argument("--steps", type=int, default=11, help="Number of noise steps")
    parser.add_argument("--output", type=str, default="experiments/noise_vs_accuracy.png", help="Output plot file")
    
    args = parser.parse_args()
    
    levels, r_errs, t_errs = run_benchmark(args.max_noise, args.steps)
    
    plot_noise_vs_error(levels, r_errs, t_errs, args.output)
