import json
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)["samples"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="samples/real_dataset.json")
    args = parser.parse_args()
    
    samples = load_json(args.data)
    
    ids = [s["id"] for s in samples]
    t_bg = np.array([np.array(s["T_base_gripper"])[:3, 3] for s in samples])
    t_ct = np.array([np.array(s["T_camera_target"])[:3, 3] for s in samples])
    
    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    
    # Plot Gripper Translation
    ax[0].plot(ids, t_bg[:, 0], 'r.-', label='X')
    ax[0].plot(ids, t_bg[:, 1], 'g.-', label='Y')
    ax[0].plot(ids, t_bg[:, 2], 'b.-', label='Z')
    ax[0].set_title("Robot Base->Gripper Translation")
    ax[0].grid(True)
    ax[0].legend()
    
    # Plot Camera Translation
    ax[1].plot(ids, t_ct[:, 0], 'r.-', label='X')
    ax[1].plot(ids, t_ct[:, 1], 'g.-', label='Y')
    ax[1].plot(ids, t_ct[:, 2], 'b.-', label='Z')
    ax[1].set_title("Camera->Target Translation")
    ax[1].grid(True)
    ax[1].legend()
    
    # Check for jumps
    diffs = np.diff(t_ct, axis=0)
    jumps = np.linalg.norm(diffs, axis=1)
    
    print("Camera Translation Jumps (consecutive samples):")
    for i, jmp in enumerate(jumps):
        print(f"{ids[i]}->{ids[i+1]}: {jmp*1000:.1f} mm")
        
    plt.tight_layout()
    plt.savefig("poses_trajectory.png")
    # plt.show()

if __name__ == "__main__":
    main()
