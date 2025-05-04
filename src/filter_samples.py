import json
import numpy as np
import argparse
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)["samples"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="samples/real_dataset.json")
    parser.add_argument("--output", default="samples/real_dataset_clean.json")
    parser.add_argument("--tol", type=float, default=0.010)
    args = parser.parse_args()
    
    samples = load_json(args.data)
    
    # RANSAC Filtering
    all_samples = list(samples)
    best_residual = float('inf')
    best_inliers = []
    
    # Need solver
    from src.solver import solve_handeye_calibration
    
    # Pre-calculate matrices
    Tgs = [np.array(s["T_base_gripper"]) for s in all_samples]
    Tcs = [np.array(s["T_camera_target"]) for s in all_samples]
    
    print(f"Running RANSAC on {len(all_samples)} samples...")
    
    for k in range(50):
        # Sample subset
        subset_indices = np.random.choice(len(all_samples), 6, replace=False)
        subset = [all_samples[i] for i in subset_indices]
        
        try:
            # Solve X for subset
            data = {"samples": list(subset)}
            X_est = solve_handeye_calibration(data, method="DANIILIDIS")
            # Or TSAI? TSAI fails often. DANIILIDIS is safer.
        except:
            continue
            
        # Evaluate Consistency on ALL pairs (or just sample-wise mean residual)
        # Compute mean residual for each sample against all others
        sample_residuals = []
        for i in range(len(all_samples)):
            errs = []
            # Check against subset? Or all? 
            # Check against subset. (Consistency with the model)
            for j in subset_indices:
                if i == j: continue
                # A, B
                A = np.linalg.inv(Tgs[i]) @ Tgs[j]
                B = Tcs[i] @ np.linalg.inv(Tcs[j])
                LHS = A @ X_est
                RHS = X_est @ B
                t_diff = np.linalg.norm(LHS[:3, 3] - RHS[:3, 3])
                errs.append(t_diff)
            
            mean_err = np.mean(errs) if errs else float('inf')
            sample_residuals.append(mean_err)
            
        # Count inliers (<10mm)
        inliers = [i for i, r in enumerate(sample_residuals) if r < 0.010]
        
        # Metric: Number of inliers, then avg residual of inliers
        score = -len(inliers) # Minimize
        
        if len(inliers) > len(best_inliers) or (len(inliers) == len(best_inliers) and np.mean([sample_residuals[i] for i in inliers]) < best_residual):
             best_inliers = inliers
             best_residual = np.mean([sample_residuals[i] for i in inliers]) if inliers else float('inf')
             print(f"Iter {k}: Found {len(inliers)} inliers, Mean Res {best_residual*1000:.1f} mm")
             
    print(f"Best Inliers: {len(best_inliers)} samples")
    clean_samples = [all_samples[i] for i in best_inliers]
    
    if len(clean_samples) < 4:
        print("RANSAC failed to find sufficient inliers. Using full dataset.")
        clean_samples = all_samples
        
    dataset = {"samples": clean_samples}
    with open(args.output, 'w') as f:
        json.dump(dataset, f, indent=4)
        print(f"Saved clean dataset to {args.output}")

if __name__ == "__main__":
    main()
