#include <chrono>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

int main(int argc, char **argv) {
  if (argc < 2) {
    cerr << "Usage: ./handeye_solver <dataset.yml>" << endl;
    return -1;
  }

  string filename = argv[1];
  FileStorage fs(filename, FileStorage::READ);

  if (!fs.isOpened()) {
    cerr << "Failed to open " << filename << endl;
    return -1;
  }

  // Read Data
  int num_samples;
  fs["num_samples"] >> num_samples;
  cout << "Loading " << num_samples << " pose pairs..." << endl;

  vector<Mat> R_gripper2base, t_gripper2base;
  vector<Mat> R_target2cam, t_target2cam;

  FileNode fn_Rg = fs["R_gripper2base"];
  FileNode fn_tg = fs["t_gripper2base"];
  FileNode fn_Rc = fs["R_target2cam"];
  FileNode fn_tc = fs["t_target2cam"];

  for (FileNodeIterator it = fn_Rg.begin(); it != fn_Rg.end(); ++it) {
    Mat temp;
    *it >> temp;
    R_gripper2base.push_back(temp);
  }
  for (FileNodeIterator it = fn_tg.begin(); it != fn_tg.end(); ++it) {
    Mat temp;
    *it >> temp;
    t_gripper2base.push_back(temp);
  }
  for (FileNodeIterator it = fn_Rc.begin(); it != fn_Rc.end(); ++it) {
    Mat temp;
    *it >> temp;
    R_target2cam.push_back(temp);
  }
  for (FileNodeIterator it = fn_tc.begin(); it != fn_tc.end(); ++it) {
    Mat temp;
    *it >> temp;
    t_target2cam.push_back(temp);
  }

  if (R_gripper2base.size() != num_samples) {
    cerr << "Error: Loaded " << R_gripper2base.size() << " samples, expected "
         << num_samples << endl;
    return -1;
  }

  // Solve
  cout << "Running C++ Benchmark..." << endl;

  Mat R_est, t_est;

  auto start = chrono::high_resolution_clock::now();

  // Using TSAI method by default
  calibrateHandEye(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam,
                   R_est, t_est, CALIB_HAND_EYE_TSAI);

  auto end = chrono::high_resolution_clock::now();
  chrono::duration<double, milli> duration = end - start;

  cout << "Execution Time: " << duration.count() << " ms" << endl;

  // Output Result
  cout << "Estimated Rotation (R_est):" << endl << R_est << endl;
  cout << "Estimated Translation (t_est):" << endl
       << t_est.t() << endl; // Transpose for row view

  // Metrics variables
  double r_err_deg = -1.0;
  double t_err_cm = -1.0;

  // Verify against Ground Truth (if available in YAML)
  Mat X_gt;
  fs["ground_truth_X"] >> X_gt;

  if (!X_gt.empty()) {
    Mat R_gt = X_gt(Rect(0, 0, 3, 3));
    Mat t_gt =
        X_gt(Rect(3, 0, 1, 3)); // 4x4 matrix, t is col 3 (0-indexed indices:
                                // 0,1,2,3) -> Rect(x,y,w,h) -> Rect(3,0,1,3)
    // Wait, Rect(x, y, w, h).
    // 4x4 matrix:
    // 00 01 02 03
    // 10 11 12 13
    // ...
    // R is 3x3 at (0,0). t is 3x1 at (0,3)? No, (3,0) if (x,y) = (col, row).
    // OpenCV Rect takes (x, y, width, height). x is col, y is row.
    // So t is at col 3, row 0, width 1, height 3.

    t_gt = X_gt(Rect(3, 0, 1, 3));

    // Rotation Error
    // Geodesic distance: angle of R_diff = R_gt.t() * R_est
    Mat R_diff = R_gt.t() * R_est;
    Mat r_vec;
    Rodrigues(R_diff, r_vec);
    double r_err_rad = norm(r_vec);
    r_err_deg = r_err_rad * 180.0 / CV_PI;

    // Translation Error
    t_err_cm = norm(t_est - t_gt);

    cout << string(30, '-') << endl;
    cout << "Rotation Error:    " << r_err_deg << " degrees" << endl;
    cout << "Translation Error: " << t_err_cm << " cm" << endl;
    cout << string(30, '-') << endl;
  }

  fs.release();

  // Save Metrics to Output File if provided
  if (argc >= 3) {
    string outfile = argv[2];
    FileStorage fs_out(outfile, FileStorage::WRITE);

    if (!fs_out.isOpened()) {
      cerr << "Failed to open output file " << outfile << endl;
    } else {
      fs_out << "method" << "TSAI";
      fs_out << "execution_time_ms" << duration.count();
      fs_out << "estimated_R" << R_est;
      fs_out << "estimated_t" << t_est;

      if (r_err_deg >= 0) {
        fs_out << "rotation_error_deg" << r_err_deg;
        fs_out << "translation_error_cm" << t_err_cm;
      }

      fs_out.release();
      cout << "Metrics saved to " << outfile << endl;
    }
  }

  return 0;
}
