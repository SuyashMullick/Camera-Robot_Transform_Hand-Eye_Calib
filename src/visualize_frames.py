import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import os

def load_json(filename):
    with open(filename, 'r') as f:
        return json.load(f)

def plot_frame(ax, T, scale=1.0, label=None):
    """
    Plots a 3D coordinate frame.
    Red: X-axis
    Green: Y-axis
    Blue: Z-axis
    """
    origin = T[:3, 3]
    R = T[:3, :3]
    
    # Axis vectors
    x_axis = origin + R @ np.array([scale, 0, 0])
    y_axis = origin + R @ np.array([0, scale, 0])
    z_axis = origin + R @ np.array([0, 0, scale])
    
    # Plot axes
    ax.plot([origin[0], x_axis[0]], [origin[1], x_axis[1]], [origin[2], x_axis[2]], color='r')
    ax.plot([origin[0], y_axis[0]], [origin[1], y_axis[1]], [origin[2], y_axis[2]], color='g')
    ax.plot([origin[0], z_axis[0]], [origin[1], z_axis[1]], [origin[2], z_axis[2]], color='b')
    
    if label:
        ax.text(origin[0], origin[1], origin[2], label)

def visualize_alignment(dataset_path, result_path, output_path="screenshots/frame_alignment.png", show=False):
    data = load_json(dataset_path)
    result = load_json(result_path)
    
    # ... (rest of loading logic is same, but we need to re-copy or ensure we don't delete lines if I use replace_file_content poorly)
    # Wait, replace_file_content expects exact match for TargetContent.
    # I should use a smaller chunk or be careful.
    # The function is large. I should probably just replace the END of the function and the main block.
    
    X_est = np.array(result["estimated_X"])
    X_gt = np.array(data["ground_truth_X"])
    T_b_t_gt = np.array(data["ground_truth_T_target_base"]) # Ground Truth Target in Base
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot Robot Base Frame (Identity)
    plot_frame(ax, np.eye(4), scale=10, label="Base")
    
    # Plot Ground Truth Target (Fixed)
    plot_frame(ax, T_b_t_gt, scale=5, label="Target (GT)")
    
    # Process samples
    projected_targets = []
    
    for i, sample in enumerate(data["samples"]):
        T_b_g = np.array(sample["T_base_gripper_noisy"])
        T_c_t = np.array(sample["T_camera_target_noisy"])
        
        # Estimated Target Pose in Base
        T_b_t_est = T_b_g @ X_est @ T_c_t
        
        projected_targets.append(T_b_t_est[:3, 3])
        
        if i % 5 == 0: # Plot a few frames only
             plot_frame(ax, T_b_t_est, scale=3, label=f"Est_T{i}")
             
    projected_targets = np.array(projected_targets)
    
    # Scatter plot of estimated target centers
    ax.scatter(projected_targets[:, 0], projected_targets[:, 1], projected_targets[:, 2], c='m', marker='x', label="Est Targets")
    
    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.set_zlabel("Z (cm)")
    ax.set_title("3D Alignment Verification\n(Magenta Crosses should align with Target GT Frame)")
    ax.legend()
    
    center = T_b_t_gt[:3, 3]
    radius = 30 # View radius
    ax.set_xlim(center[0]-radius, center[0]+radius)
    ax.set_ylim(center[1]-radius, center[1]+radius)
    ax.set_zlim(center[2]-radius, center[2]+radius)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path)
        print(f"Alignment visualization saved to {output_path}")

    if show:
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="samples/synthetic_dataset.json")
    parser.add_argument("--result", default="calibration_result.json")
    parser.add_argument("--output", default="screenshots/frame_alignment.png")
    parser.add_argument("--show", action="store_true", help="Show plot in a window instead of just saving")
    args = parser.parse_args()
    
    visualize_alignment(args.dataset, args.result, args.output, args.show)
