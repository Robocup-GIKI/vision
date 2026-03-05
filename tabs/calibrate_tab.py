import cv2
import numpy as np
import os
import glob
import json
from datetime import datetime

from PySide6.QtWidgets import (QWidget, QVBoxLayout, QPushButton, QLabel, 
                               QProgressBar, QTextEdit, QMessageBox)
from PySide6.QtCore import QThread, Signal, Qt

class CalibrationWorker(QThread):
    progress_signal = Signal(int)
    log_signal = Signal(str)
    result_signal = Signal(bool, str)

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.chessboard_size = tuple(self.config.get('calibration', {}).get('chessboard_size', [12, 8]))
        self.square_size = self.config.get('calibration', {}).get('square_size', 40.0)
        self.images_folder = "images"
        self.output_file = "calib/calibration.json"
        
    def run(self):
        try:
            self.log_signal.emit(f"Starting calibration using {self.chessboard_size} chessboard...")
            
            image_files = glob.glob(os.path.join(self.images_folder, "*.jpg"))
            if not image_files:
                self.result_signal.emit(False, f"No images found in {self.images_folder}")
                return
                
            self.log_signal.emit(f"Found {len(image_files)} images.")

            objp = np.zeros((self.chessboard_size[0] * self.chessboard_size[1], 3), np.float32)
            objp[:, :2] = np.mgrid[0:self.chessboard_size[0], 0:self.chessboard_size[1]].T.reshape(-1, 2)
            objp *= self.square_size
            
            obj_points = []
            img_points = []
            img_size = None
            successful_images = []
            
            for i, pth in enumerate(image_files):
                img = cv2.imread(pth)
                if img is None: continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if img_size is None:
                    img_size = gray.shape[::-1]
                
                #builtin func to detect internal corners
                ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
                if ret:
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

                    #refine corner locations
                    corners_ref = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                    obj_points.append(objp)
                    img_points.append(corners_ref)
                    successful_images.append(os.path.basename(pth))
                    self.log_signal.emit(f"Found corners in: {os.path.basename(pth)}")
                
                # Update progress perfectly mapped to total images
                progress = int(((i + 1) / len(image_files)) * 80) # 80% is point finding
                self.progress_signal.emit(progress)
                
            if len(successful_images) < 3:
                self.result_signal.emit(False, f"Only found clean corners in {len(successful_images)} images. Need at least 3.")
                return
                
            self.log_signal.emit("Calculating camera matrix and distortion coefficients...")
            self.progress_signal.emit(85)
            
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
            
            if ret:
                self.progress_signal.emit(95)
                # Calculate re-projection error
                total_error = 0
                for i in range(len(obj_points)):
                    imgpoints2, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], mtx, dist)
                    error = cv2.norm(img_points[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                    total_error += error
                
                mean_error = total_error / len(obj_points)
                
                calib_data = {
                    'timestamp': datetime.now().isoformat(),
                    'images_used': len(successful_images),
                    'reprojection_error': float(mean_error),
                    'camera_matrix': mtx.tolist(),
                    'distortion_coefficients': dist.ravel().tolist()
                }
                
                with open(self.output_file, 'w') as f:
                    json.dump(calib_data, f, indent=4)
                    
                self.progress_signal.emit(100)
                self.result_signal.emit(True, f"Calibration complete! Reprojection error: {mean_error:.4f} pixels.")
            else:
                self.result_signal.emit(False, "cv2.calibrateCamera failed.")
                
        except Exception as e:
            self.result_signal.emit(False, f"Exception occurred: {str(e)}")


class CalibrateTab(QWidget):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        info = QLabel(
            "<h3>Camera Calibration Engine</h3>"
            "<p>This tab processes all images in the <code>images/</code> folder to compute the intrinsic camera matrix.<br/>"
            "This fixes lens distortion. Ensure you have captured at least 15-20 images from different angles.</p>"
        )
        layout.addWidget(info)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        
        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        layout.addWidget(self.log_output)
        
        self.start_btn = QPushButton("Run Calibration")
        self.start_btn.setMinimumHeight(60)
        self.start_btn.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.start_btn.clicked.connect(self.run_calibration)
        layout.addWidget(self.start_btn)
        
    def run_calibration(self):
        self.log_output.clear()
        self.progress_bar.setValue(0)
        self.start_btn.setEnabled(False)
        
        self.worker = CalibrationWorker(self.config)
        self.worker.progress_signal.connect(self.progress_bar.setValue)
        self.worker.log_signal.connect(self.log_output.append)
        self.worker.result_signal.connect(self.on_calibration_done)
        self.worker.start()
        
    def on_calibration_done(self, success, summary):
        self.start_btn.setEnabled(True)
        if success:
            QMessageBox.information(self, "Success", summary)
            self.log_output.append(f"\n[SUCCESS] {summary}")
        else:
            QMessageBox.critical(self, "Calibration Failed", summary)
            self.log_output.append(f"\n[ERROR] {summary}")
