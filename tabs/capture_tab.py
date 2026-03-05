import sys
import cv2
import numpy as np
import os
from datetime import datetime

from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, 
            QPushButton, QLabel, QSpinBox, QGroupBox, QComboBox, QMessageBox)
from PySide6.QtGui import QPixmap, QFont
from PySide6.QtCore import Qt, QTimer

#separate QThread
from video_thread import VideoThread


class CaptureTab(QWidget):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.output_folder = "images"
        self.video_thread = None
        
        self.chessboard_size = tuple(self.config.get('calibration', {}).get('chessboard_size', [12, 8]))
        
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
            
        self.image_counter = self.find_next_image_number()
        self.current_raw_frame = None
        self.corners_found = False
        
        self.setup_ui()
    
    
    def find_next_image_number(self):
        # check for existing images
        existing_files = [f for f in os.listdir(self.output_folder) if f.endswith('.jpg')]
        if not existing_files:
            return 1
        numbers = []
        for f in existing_files:
            try:
                numbers.append(int(f.split('.')[0]))
            except ValueError:
                pass
        return max(numbers) + 1 if numbers else 1

    #lot of pyside6 code (and ui features)
    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        
        # Camera controls
        camera_group = QGroupBox("Camera Settings")
        camera_layout = QHBoxLayout(camera_group)
        
        camera_layout.addWidget(QLabel("Camera Index:"))
        self.camera_combo = QComboBox()
        self.populate_cameras()
        camera_layout.addWidget(self.camera_combo)
        
        self.start_btn = QPushButton("Start Camera")
        self.start_btn.clicked.connect(self.toggle_camera)
        camera_layout.addWidget(self.start_btn)
        
        main_layout.addWidget(camera_group)
        
        # Video
        self.video_label = QLabel("Camera Feed Setup...")
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setStyleSheet("border: 2px solid black; background-color: #f0f0f0;")
        self.video_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.video_label)
        
        # Capture controls
        capture_group = QGroupBox("Capture Controls")
        capture_layout = QHBoxLayout(capture_group)
        
        capture_layout.addWidget(QLabel("Image Counter:"))
        self.counter_spinbox = QSpinBox()
        self.counter_spinbox.setMinimum(1)
        self.counter_spinbox.setMaximum(9999)
        self.counter_spinbox.setValue(self.image_counter)
        capture_layout.addWidget(self.counter_spinbox)
        
        self.status_label = QLabel("Checkerboard Status: Not Detected")
        self.status_label.setStyleSheet("color: red; font-weight: bold;")
        capture_layout.addWidget(self.status_label)
        
        capture_layout.addStretch()
        
        self.capture_btn = QPushButton("Auto-Capture")
        self.capture_btn.setMinimumHeight(50)
        self.capture_btn.setEnabled(False)
        self.capture_btn.clicked.connect(self.capture_image)
        capture_layout.addWidget(self.capture_btn)
        
        main_layout.addWidget(capture_group)

    def populate_cameras(self):
        for i in range(4):
            self.camera_combo.addItem(f"Camera {i}")

    def toggle_camera(self):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.start_btn.setText("Start Camera")
            self.capture_btn.setEnabled(False)
        else:
            cam_idx = self.camera_combo.currentIndex()
            self.video_thread = VideoThread(cam_idx, detect_corners=True, chessboard_size=self.chessboard_size)
            self.video_thread.change_pixmap_signal.connect(self.update_image)
            self.video_thread.corners_signal.connect(self.on_corners_detected)
            self.video_thread.start()
            self.start_btn.setText("Stop Camera")
            self.capture_btn.setEnabled(True)

    def update_image(self, qt_image):
        pixmap = QPixmap.fromImage(qt_image)
        scaled = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled)

    def on_corners_detected(self, found, raw_frame):
        self.corners_found = found
        self.current_raw_frame = raw_frame
        
        if found:
            self.status_label.setText("Checkerboard Status: DETECTED (Ready to Capture)")
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
            self.capture_btn.setStyleSheet("background-color: #4CAF50; color: white;")
        else:
            self.status_label.setText("Checkerboard Status: Not Detected")
            self.status_label.setStyleSheet("color: red; font-weight: bold;")
            self.capture_btn.setStyleSheet("")

    def capture_image(self):
        if not self.corners_found or self.current_raw_frame is None:
            QMessageBox.warning(self, "Hold On", "Cannot auto-capture. Checkerboard is not clearly visible!")
            return
            
        counter = self.counter_spinbox.value()
        filepath = os.path.join(self.output_folder, f"{counter}.jpg")
        
        success = cv2.imwrite(filepath, self.current_raw_frame)
        if success:
            self.counter_spinbox.setValue(counter + 1)
            self.capture_btn.setText("Captured!")
            QTimer.singleShot(1000, lambda: self.capture_btn.setText("Auto-Capture"))
        else:
            QMessageBox.critical(self, "Error", f"Failed to save image: {filepath}")
