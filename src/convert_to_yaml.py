import cv2
import json
import numpy as np
import argparse
import os

def load_json(filename):
    with open(filename, 'r') as f:
        return json.load(f)

def convert_to_yaml(json_path, yaml_path):
    data = load_json(json_path)
    
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []
    
    for sample in data["samples"]:
        # T_b_g = T_base_gripper (Gripper in Base) -> We use this directly as Gripper2Base
        T_b_g = np.array(sample["T_base_gripper_noisy"])
        # T_c_t = T_camera_target (Target in Camera) -> We use this directly as Target2Camera
        T_c_t = np.array(sample["T_camera_target_noisy"])
        
        R_gripper2base.append(T_b_g[:3, :3])
        t_gripper2base.append(T_b_g[:3, 3])
        
        R_target2cam.append(T_c_t[:3, :3])
        t_target2cam.append(T_c_t[:3, 3])
        
    # Write to YAML using OpenCV FileStorage
    fs = cv2.FileStorage(yaml_path, cv2.FILE_STORAGE_WRITE)
    
    # We can write matrices one by one or as a list?
    # FileStorage doesn't support writing a list of Mats easily in a loop without distinct keys or specific sequence logic.
    # But we can write as a big matrix with dimensions (NumSamples, 3, 3) or simply write separate entries with indices.
    # Standard approach: write a sequence.
    
    fs.write("num_samples", len(data["samples"]))
    
    # Option 1: Concatenate and write big matrices (OpenCV calibrateHandEye assumes vector<Mat>)
    # So in C++ we will read them back.
    # It's easier to verify if we write them as "R_g2b_0", "R_g2b_1", etc? No that's ugly.
    # Let's try to write a sequence.
    
    fs.startWriteStruct("R_gripper2base", cv2.FILE_NODE_SEQ)
    for R in R_gripper2base:
        fs.write("", R) # Empty string for key inside sequence
    fs.endWriteStruct()
    
    fs.startWriteStruct("t_gripper2base", cv2.FILE_NODE_SEQ)
    for t in t_gripper2base:
        fs.write("", t)
    fs.endWriteStruct()
    
    fs.startWriteStruct("R_target2cam", cv2.FILE_NODE_SEQ)
    for R in R_target2cam:
        fs.write("", R)
    fs.endWriteStruct()
    
    fs.startWriteStruct("t_target2cam", cv2.FILE_NODE_SEQ)
    for t in t_target2cam:
        fs.write("", t)
    fs.endWriteStruct()
    
    # Save Ground Truth as well for C++ verification
    X_gt = np.array(data["ground_truth_X"])
    fs.write("ground_truth_X", X_gt)

    fs.release()
    print(f"Dataset converted to YAML: {yaml_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="samples/synthetic_dataset.json")
    parser.add_argument("--output", default="samples/dataset.yml")
    args = parser.parse_args()
    
    convert_to_yaml(args.input, args.output)
