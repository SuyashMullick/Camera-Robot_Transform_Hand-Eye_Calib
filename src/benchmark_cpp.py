import subprocess
import time
import os
import argparse
from solver import load_dataset, solve_handeye_calibration
import numpy as np

def benchmark_python(dataset_path):
    data = load_dataset(dataset_path)
    
    start_time = time.time()
    solve_handeye_calibration(data, method="TSAI")
    end_time = time.time()
    
    return (end_time - start_time) * 1000.0 # ms

def benchmark_cpp(dataset_yaml, data_json):
    # Ensure C++ is built
    build_dir = "cpp/build"
    executable = f"./{build_dir}/handeye_solver"
    
    if not os.path.exists(executable):
        print("Building C++ project...")
        subprocess.run(["mkdir", "-p", build_dir])
        subprocess.run(["cmake", ".."], cwd=build_dir)
        subprocess.run(["make"], cwd=build_dir)
    
    # Run
    # We parse the output to get the time
    result = subprocess.run([executable, dataset_yaml], capture_output=True, text=True)
    
    output = result.stdout
    # Look for "Execution Time: X ms"
    for line in output.split('\n'):
        if "Execution Time:" in line:
            time_ms = float(line.split(":")[1].strip().split(" ")[0])
            return time_ms
            
    return 0.0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="samples/synthetic_dataset.json")
    parser.add_argument("--yaml", default="samples/dataset.yml")
    args = parser.parse_args()
    
    # 1. Python Benchmark
    # Warmup
    benchmark_python(args.json)
    
    py_times = []
    for _ in range(10):
        py_times.append(benchmark_python(args.json))
    avg_py = np.mean(py_times)
    
    # 2. C++ Benchmark
    # Warmup
    benchmark_cpp(args.yaml, args.json)
    
    cpp_times = []
    for _ in range(10):
        cpp_times.append(benchmark_cpp(args.yaml, args.json))
    avg_cpp = np.mean(cpp_times)
    
    print("-" * 40)
    print(f"Benchmark Results (Avg of 10 runs)")
    print("-" * 40)
    print(f"Python (OpenCV wrapper): {avg_py:.4f} ms")
    print(f"C++ (OpenCV native):     {avg_cpp:.4f} ms")
    print(f"Speedup:                 {avg_py / avg_cpp:.2f}x")
    print("-" * 40)
