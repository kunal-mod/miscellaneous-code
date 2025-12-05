import cv2
import numpy as np
import yaml
import glob
import os

def load_calibration(yaml_file):
    with open(yaml_file, 'r') as f:
        data = yaml.safe_load(f)
    
    camera_matrix = np.array(data['camera_matrix']['data']).reshape(3, 3)
    dist_coeffs = np.array(data['distortion_coefficients']['data'])
    
    return camera_matrix, dist_coeffs

def verify_calibration(image_files, camera_matrix, dist_coeffs, output_dir="undistorted"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Undistorting {len(image_files)} images to '{output_dir}'...")

    for fname in image_files:
        img = cv2.imread(fname)
        if img is None:
            continue
        
        h,  w = img.shape[:2]
        
        # Refine the camera matrix (optional, but good for keeping all pixels)
        # getOptimalNewCameraMatrix returns a new camera matrix based on the free scaling parameter 'alpha'
        # alpha=1 -> all pixels are retained, some black pixels may be added
        # alpha=0 -> no black pixels, some valid pixels may be discarded
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w,h), 1, (w,h))

        # Undistort
        dst = cv2.undistort(img, camera_matrix, dist_coeffs, None, newcameramtx)

        # crop the image (optional, if roi is used)
        x, y, w, h = roi
        dst = dst[y:y+h, x:x+w]
        
        basename = os.path.basename(fname)
        outfile = os.path.join(output_dir, "undistorted_" + basename)
        cv2.imwrite(outfile, dst)
        # print(f"Saved {outfile}")

    print("Done. Check the 'undistorted' folder. Straight lines in the world should look straight in the images.")

def calculate_reprojection_error(image_files, camera_matrix, dist_coeffs, board_size, square_size):
    # This requires re-detecting corners to calculate error per image
    # Ideally, we would have saved the object points and image points from the calibration step,
    # but for verification, we can re-detect.
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = np.zeros((board_size[1]*board_size[0], 3), np.float32)
    objp[:,:2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp = objp * square_size
    
    total_error = 0
    total_points = 0

    print("\nCalculating Reprojection Error per image:")

    for fname in image_files:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, board_size, None)

        if ret:
            corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            
            # Project object points to image plane
            imgpoints2, _ = cv2.projectPoints(objp, np.zeros(3), np.zeros(3), camera_matrix, dist_coeffs)
            
            # We need the rvecs and tvecs for each image to project correctly. 
            # Since we don't have them from the loaded yaml, we must solvePnP first.
            ret_pnp, rvec, tvec = cv2.solvePnP(objp, corners2, camera_matrix, dist_coeffs)
            
            if ret_pnp:
                imgpoints_proj, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
                error = cv2.norm(corners2, imgpoints_proj, cv2.NORM_L2)/len(imgpoints_proj)
                print(f"{fname}: {error:.4f}")
                total_error += error
                total_points += 1
        else:
            print(f"{fname}: Corners not found")

    if total_points > 0:
        print(f"\nAverage Reprojection Error: {total_error/total_points:.4f}")

if __name__ == "__main__":
    yaml_file = "calibration.yaml"
    images = glob.glob('frame_*.png')
    images.sort()
    
    # Same board parameters as before
    board_size = (7, 9)
    square_size = 0.015

    if os.path.exists(yaml_file):
        mtx, dist = load_calibration(yaml_file)
        
        # 1. Visual Inspection via Undistortion
        verify_calibration(images, mtx, dist)
        
        # 2. Quantitative Inspection via Reprojection Error
        calculate_reprojection_error(images, mtx, dist, board_size, square_size)
    else:
        print("calibration.yaml not found. Run calibration first.")
