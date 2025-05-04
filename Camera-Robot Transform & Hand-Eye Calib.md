# **Requirements Specification: Camera–Robot Transform & Hand–Eye Calibration Demo**

## **1. Project Overview**

This project implements a complete **AX = XB hand–eye calibration workflow**, demonstrating how to align a camera coordinate system with a robot base coordinate system. The system simulates or loads known relative transforms, solves the calibration problem, and verifies the correctness through numerical error analysis and 3D visualization.

This mirrors what real industrial perception systems must do in robotic workcells such as bin-picking, pose estimation, or precision manipulation.

---

# **2. Objectives**

### **Primary Objectives**

1. Implement the **classical AX = XB hand–eye calibration solver** using OpenCV.
    
2. Generate or import a set of **camera and robot motion pairs** (A and B matrices).
    
3. Solve for:
    
    - **Rotation (R_cam→base)**
        
    - **Translation (t_cam→base)**
        
4. Validate the calibration by:
    
    - Computing rotation / translation error against ground truth.
        
    - Visualizing the coordinate frames in 3D.
        
5. Produce a clean, reusable calibration pipeline suitable for robotics applications.
    

### **Secondary Objectives (Strongly Recommended for T-Robotics)**

1. Add noise simulation to replicate real sensor uncertainty.
    
2. Add a C++ module (OpenCV + Eigen) for high-performance calibration solving.
    
3. Integrate optional RealSense extrinsic samples to demonstrate real-world applicability.
    

---

# **3. System Requirements**

### **Software**

- Python 3.9+
    
- OpenCV (Python)
    
- NumPy
    
- Open3D (for visualization)
    
- Matplotlib (visual error reporting)
    

**Optional C++ Module:**

- CMake
    
- OpenCV C++ libs
    
- Eigen3
    

### **Hardware (Optional)**

- A RealSense camera (if using real data)
    
- A simulated robot (UR5, Franka, or standard DH model)
    

---

# **4. Functional Requirements**

This section provides explicit, testable requirements.

---

## **4.1. Data Generation or Acquisition**

**FR-1:** The system must accept either:

- **Synthetic motion pairs**
    
- **Real robot motion pairs** imported from:
    
    - URDF simulation
        
    - CSV transforms
        
    - RealSense extrinsic logs
        

**FR-2:** System must produce/accept a minimum of:

- **10 motion pairs** for stable calibration
    
- Must support up to **100 pairs** for robustness testing
    

**FR-3:** Synthetic data generator must:

- Generate random rotations (0–45 degrees)
    
- Generate translations (0–20 cm)
    
- Add configurable Gaussian noise to simulate real measurements
    

---

## **4.2. AX = XB Hand–Eye Calibration Solver**

**FR-4:** Implement one of the following solvers (required):

- OpenCV `calibrateHandEye`
    
- Tsai–Lenz method
    
- Daniilidis dual quaternion method
    

**FR-5:** Solver must return:

- **4×4 transform T_cam→base**
    
- Decomposed rotation (R) and translation (t)
    

**FR-6:** Solver must handle:

- Noisy motion pairs
    
- Degenerate motions (must detect and warn)
    

---

## **4.3. Verification & Error Analysis**

**FR-7:** Compute:

- Rotation error (degrees)
    
- Translation error (mm or cm)
    

**FR-8:** Compare estimated transform to ground truth (synthetic or supplied).

**FR-9:** Plot:

- Rotation error histogram
    
- Translation error histogram
    
- Error vs number of motion pairs curve
    

---

## **4.4. 3D Visualization**

**FR-10:** Visualize:

- Camera frame
    
- Robot base frame
    
- End-effector frames
    
- Calibrated transform alignment
    

**FR-11:** Visualizer must use Open3D or matplotlib 3D.

---

## **4.5. Output Requirements**

**FR-12:** System must generate:

- `calibration_result.json`
    
- Rotation/translation errors
    
- Screenshots of frame alignment
    
- Optional trajectory plots
    

**FR-13:** Must generate a reproducible `synthetic_dataset.json` (motion pairs).

---

# **5. Non-Functional Requirements**

### **Performance**

- Calibration runtime must be < 0.1 seconds for 20 motion pairs in Python.
    
- C++ solver should run < 5 ms for the same dataset.
    

### **Robustness**

- Must handle up to 30 percent noise in pose measurements.
    
- Must detect ill-conditioned configurations (e.g., pure translation).
    

### **Reusability**

- Code must be modular, separating:
    
    - `solver.py`
        
    - `generate_dataset.py`
        
    - `visualization.py`
        
    - `validate.py`
        

---

# **6. Dataset Choices (Tailored to T-Robotics)**

To show relevance to industrial robotics, include:

### **6.1. Synthetic Data (Required)**

- Ground-truth transforms generated analytically.
    
- Add Gaussian noise in:
    
    - Rotation ±1 deg
        
    - Translation ±3 mm
        

### **6.2. RealSense Data (Recommended)**

Extract camera-to-world transforms from:

- `/tf` in RealSense ROS bags  
    OR
    
- Intrinsics + extrinsics JSON from the RealSense SDK
    

Use these to demonstrate _how a calibrated camera is positioned relative to a robot base_.



# **7. Step-by-Step Execution Plan**

A practical timeline relative to complexity.

---

## **Phase 1: Setup & Data Preparation (5 hours)**

- Implement synthetic transform generator
    
- Generate motion pairs
    
- Add noise options
    
- Save to JSON
    

**Deliverables:**  
`samples/synthetic_dataset.json`

---

## **Phase 2: AX=XB Solver (4 hours)**

- Implement OpenCV solver
    
- Optionally implement Tsai–Lenz from scratch
    
- Validate on noise-free data
    

**Deliverables:**  
`scripts/solve_calibration.py`

---

## **Phase 3: Noise Testing & Robustness (3 hours)**

- Run solver with noise levels (0–30 percent)
    
- Plot error curves
    

**Deliverables:**  
`experiments/noise_vs_accuracy.png`

---

## **Phase 4: Visualization (3 hours)**

- 3D coordinate frame rendering
    
- Overlay camera frame on robot frame
    

**Deliverables:**  
`screenshots/frame_alignment.png`

---

## **Phase 5: C++ Extension (Optional, 4–6 hours)**

- Implement solver wrapper using OpenCV C++
    
- Benchmark vs Python
    
- Add unit tests
    

**Deliverables:**  
`cpp/handeye_solver.cpp`

---

## **Phase 6: RealSense Integration (Optional, 2–4 hours)**

- Parse extrinsic files
    
- Convert to 4×4 matrices
    
- Run solver with real data
    

**Deliverables:**  
`data/realsense_extrinsics.json`

---

# **8. Validation Criteria (Important for T-Robotics)**

### **VC-1:** Rotation error < 0.5° on synthetic tests

### **VC-2:** Translation error < 5 mm

### **VC-3:** Stable calibration across 20–40 motion pairs

### **VC-4:** Visualization clearly shows aligned coordinate frames

### **VC-5:** C++ solver outputs match Python solver (within machine epsilon)

---

# **9. Real Data Evaluation Results**

Using the provided dataset (`data/calib_test`):

1.  **Pattern Detection**: Automatically identified **4x11 Asymmetric Circles Grid** (32mm spacing).
2.  **Calibration Method**: **Daniilidis** was used as it proved more robust to the dataset's limited rotation range than Tsai-Lenz.
3.  **Metrics**:
    *   **Translation Residual Mean**: ~7.4 cm (Max 16 cm).
    *   **Rotation Residual Mean**: ~1.5 degrees.
    *   **Robustness**: Rotation varies by ~0.6 degrees across random subsets.
4.  **Analysis**:
    *   The relatively high translation residual (7cm) is attributed to **inconsistent pattern origin detection** in some images.
    *   Analysis of camera pose trajectories revealed jumps of ~12 cm (approx 4x pattern spacing) between consecutive frames, indicating 180-degree flips or column shifts in detection.
    *   Despite these outliers, the solver converged to a plausible valid transform.
    *   **Conclusion**: The workflow works correctly, but the dataset contains significant detection ambiguity outliers.

---

# **9. Stretch Goals (Highly impressive in an interview)**

- Add dual-quaternion solver for hand–eye calibration
    
- Add simulation using PyBullet or Gazebo
    
- Add automatic dataset generation from URDF models
    
- Add calibration heatmaps showing solver stability