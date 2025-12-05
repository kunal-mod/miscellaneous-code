import cv2
import numpy as np
import glob
import yaml

def calibrate_camera(image_files, board_size, square_size, output_file):
    # termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    # The board_size is (cols, rows), so we iterate rows then cols or vice versa
    # Usually board_size is (inner_corners_width, inner_corners_height)
    objp = np.zeros((board_size[1]*board_size[0], 3), np.float32)
    objp[:,:2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp = objp * square_size

    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.

    img_shape = None

    print(f"Found {len(image_files)} images.")

    for fname in image_files:
        img = cv2.imread(fname)
        if img is None:
            print(f"Failed to load {fname}")
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray.shape[::-1] # width, height

        # Find the chess board corners
        ret, corners = cv2.findChessboardCorners(gray, board_size, None)

        # If found, add object points, image points (after refining them)
        if ret == True:
            objpoints.append(objp)

            corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners2)
            print(f"Corners found in {fname}")
        else:
            print(f"Corners NOT found in {fname}")

    if not objpoints:
        print("No corners found in any image. Check board_size or images.")
        return

    print("Calibrating camera...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)

    print(f"Calibration successful. RMS Error: {ret}")

    # Prepare YAML data
    # ROS camera_info format
    # https://github.com/ros-perception/image_common/blob/hydro-devel/camera_calibration_parsers/src/parse_yml.cpp
    
    camera_name = "camera"
    distortion_model = "plumb_bob"
    
    # Camera Matrix K
    K = mtx.flatten().tolist()
    
    # Distortion Coefficients D
    D = dist.flatten().tolist()
    
    # Rectification Matrix R (Identity for monocular)
    R = np.eye(3).flatten().tolist()
    
    # Projection Matrix P
    # For monocular, P = K [I|0] = [K|0]
    # P is 3x4
    P_matrix = np.zeros((3, 4))
    P_matrix[:3, :3] = mtx
    P = P_matrix.flatten().tolist()

    data = {
        "image_width": img_shape[0],
        "image_height": img_shape[1],
        "camera_name": camera_name,
        "camera_matrix": {
            "rows": 3,
            "cols": 3,
            "data": K
        },
        "distortion_model": distortion_model,
        "distortion_coefficients": {
            "rows": 1,
            "cols": len(D),
            "data": D
        },
        "rectification_matrix": {
            "rows": 3,
            "cols": 3,
            "data": R
        },
        "projection_matrix": {
            "rows": 3,
            "cols": 4,
            "data": P
        }
    }

    with open(output_file, 'w') as outfile:
        yaml.dump(data, outfile, default_flow_style=None)
    
    print(f"Calibration saved to {output_file}")

if __name__ == "__main__":
    images = glob.glob('frame_*.png')
    # Sort to ensure consistent order if needed, though not strictly necessary for calibration
    images.sort()
    
    # User specified: --size 7x9 --square 0.015
    # Note: OpenCV findChessboardCorners usually expects (columns, rows)
    # The user said "7x9". It's ambiguous which is width/height, but usually it's inner corners.
    # We will try (7, 9). If it fails, we might need to swap, but usually it's robust or user meant 7 cols, 9 rows.
    board_size = (7, 9) 
    square_size = 0.015
    output_file = "calibration.yaml"
    
    calibrate_camera(images, board_size, square_size, output_file)
