import cv2
import sys
import os

def find_pattern_size(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load {image_path}")
        return

    print(f"Inspecting {image_path}...")
    
    # Try FULL RESOLUTION first (comment out resize)
    # scale = 0.5
    # img = cv2.resize(img, None, fx=scale, fy=scale)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Try typical sizes first
    common_sizes = [
        (9, 6), (6, 9), 
        (8, 6), (6, 8), 
        (7, 6), (6, 7), 
        (7, 5), (5, 7),
        (6, 5), (5, 6),
        (5, 4), (4, 5)
    ]
    
    # SB (Sector Based) method is often more robust
    flags = cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY

    for (cols, rows) in common_sizes:
        print(f"Checking {cols}x{rows} (SB)...", end="\r")
        ret, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags)
        if ret:
            print(f"\nFound pattern: {cols}x{rows}")
            return (cols, rows)

    # Brute force if common sizes fail
    print("\nChecking extended ranges...")
    for rows in range(3, 14):
        for cols in range(3, 14):
            print(f"Checking {cols}x{rows} (SB)...", end="\r")
            try:
                ret, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags)
                if ret:
                    print(f"\nFound pattern: {cols}x{rows}")
                    return (cols, rows)
            except:
                pass
    
    print("\nChecking Circles Grid...")
    flags_circles = cv2.CALIB_CB_SYMMETRIC_GRID
    for rows in range(3, 12):
        for cols in range(3, 12):
             print(f"Checking Circles {cols}x{rows}...", end="\r")
             ret, corners = cv2.findCirclesGrid(gray, (cols, rows), flags=flags_circles)
             if ret:
                 print(f"\nFound Circles Pattern: {cols}x{rows}")
                 # continue searching for larger ones?
                 # Actually, findCirclesGrid is slow. 
                 # And usually if you search small, it finds subset.
                 # Let's just print and keep going.
                 
    print("\nChecking Asymmetric Circles Grid...")
    flags_asym = cv2.CALIB_CB_ASYMMETRIC_GRID
    for rows in range(3, 12):
        for cols in range(3, 12):
             print(f"Checking Asym Circles {cols}x{rows}...", end="\r")
             ret, corners = cv2.findCirclesGrid(gray, (cols, rows), flags=flags_asym)
             if ret:
                 print(f"\nFound Asym Circles Pattern: {cols}x{rows}")




if __name__ == "__main__":
    if len(sys.argv) > 1:
        find_pattern_size(sys.argv[1])
    else:
        # Default to 000_image.jpg
        find_pattern_size("data/calib_test/000_image.jpg")
