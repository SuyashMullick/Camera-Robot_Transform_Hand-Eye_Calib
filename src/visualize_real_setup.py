import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import argparse

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def plot_frame(ax, T, length=0.1, label=None, color_scheme='rgb'):
    """
    Plots a coordinate frame.
    T: 4x4 matrix.
    """
    origin = T[:3, 3]
    R_mat = T[:3, :3]
    
    # Axes directions
    x_axis = origin + R_mat[:, 0] * length
    y_axis = origin + R_mat[:, 1] * length
    z_axis = origin + R_mat[:, 2] * length
    
    # colors
    c_x, c_y, c_z = 'r', 'g', 'b'
    if color_scheme == 'gray':
        c_x, c_y, c_z = 'gray', 'gray', 'gray'
    elif color_scheme == 'cyan':
        c_x, c_y, c_z = 'c', 'c', 'c' # gripper
        
    ax.plot([origin[0], x_axis[0]], [origin[1], x_axis[1]], [origin[2], x_axis[2]], color=c_x)
    ax.plot([origin[0], y_axis[0]], [origin[1], y_axis[1]], [origin[2], y_axis[2]], color=c_y)
    ax.plot([origin[0], z_axis[0]], [origin[1], z_axis[1]], [origin[2], z_axis[2]], color=c_z)
    
    if label:
        ax.text(origin[0], origin[1], origin[2], label, fontsize=8)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="samples/real_dataset.json")
    parser.add_argument("--result", default="calibration_result_real.json")
    parser.add_argument("--show", action="store_true", help="Show plot window")
    parser.add_argument("--save", type=str, default="results_real_setup.png")
    args = parser.parse_args()
    
    if not os.path.exists(args.data) or not os.path.exists(args.result):
        print("Data or Result file missing.")
        return

    dataset = load_json(args.data)
    result = load_json(args.result)
    
    samples = dataset["samples"]
    X_est = np.array(result["estimated_X"])
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Real Hand-Eye Calibration Setup\n(Base, Grippers, Cameras, Projected Targets)')
    
    # Plot Robot Base
    plot_frame(ax, np.eye(4), length=0.2, label="Base", color_scheme='rgb')
    
    projected_targets = []
    
    print(f"Visualizing {len(samples)} samples...")
    
    for i, sample in enumerate(samples):
        # Gripper in Base
        T_bg = np.array(sample["T_base_gripper"])
        
        # Camera in Base = T_bg * X
        T_bc = T_bg @ X_est
        
        # Target in Camera
        T_ct = np.array(sample["T_camera_target"])
        
        # Target in Base = T_bc * T_ct = T_bg * X * T_ct
        T_bt = T_bc @ T_ct
        
        projected_targets.append(T_bt[:3, 3])
        
        # Plot frames (subsample if too crowded)
        # Plot all grippers in Cyan
        plot_frame(ax, T_bg, length=0.05, color_scheme='cyan')
        
        # Plot all cameras cases? Maybe too messy.
        # Just plot Camera frame for first few
        if i < 50: 
            # Differentiate camera
             # Let's plot camera axes as R,G,B but smaller
             plot_frame(ax, T_bc, length=0.03, color_scheme='rgb')
    
    projected_targets = np.array(projected_targets)
    
    # Plot Projected Targets (Scatter)
    ax.scatter(projected_targets[:, 0], projected_targets[:, 1], projected_targets[:, 2], c='m', marker='x', label='Projected Targets')
    
    # Calculate Mean Target
    mean_target = np.mean(projected_targets, axis=0)
    std_target = np.std(projected_targets, axis=0)
    
    # Plot Mean Target
    ax.scatter(mean_target[0], mean_target[1], mean_target[2], c='k', marker='o', s=100, label='Mean Target')
    
    print(f"Projected Targets Std Dev (m): {std_target}")
    
    # Set view
    # Auto scaling
    ax.legend()
    
    if args.save:
        plt.savefig(args.save)
        print(f"Saved plot to {args.save}")
        
    if args.show:
        plt.show()

if __name__ == "__main__":
    main()
