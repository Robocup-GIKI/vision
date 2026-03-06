import sys
import json
import os
from PySide6.QtWidgets import (QApplication, QMainWindow, QTabWidget, QWidget, 
                               QVBoxLayout, QHBoxLayout, QMessageBox)
from PySide6.QtGui import QIcon

from tabs.capture_tab import CaptureTab
from tabs.calibrate_tab import CalibrateTab
from tabs.pose_tab import PoseTab


class VisionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision Calibration & Pose Estimation")
        self.setGeometry(100, 100, 1200, 800)

        # Load config
        self.config = self.load_config()

        self.setup_ui()

    def load_config(self):
        config_path = "config.json"
        if not os.path.exists(config_path):
            QMessageBox.critical(self, "Error", "config.json not found!")
            sys.exit(1)
            
        with open(config_path, 'r') as f:
            return json.load(f)

    def setup_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # Create tabs
        self.capture_tab = CaptureTab(self.config)
        self.calibrate_tab = CalibrateTab(self.config)
        self.pose_tab = PoseTab(self.config)

        # Add tabs
        self.tabs.addTab(self.capture_tab, "Capture")
        self.tabs.addTab(self.calibrate_tab, "Calibrate")
        self.tabs.addTab(self.pose_tab, "Pose Estimation")


def main():
    app = QApplication(sys.argv)
    
    # Check dependencies
    try:
        import cv2
        import numpy as np
import utils.transport
import utils.session
    except ImportError as e:
        QMessageBox.critical(None, "Dependencies Missing", 
                           f"Required library not found: {e}\n"
                           "Install via: pip install opencv-python numpy PySide6")
        sys.exit(1)

    window = VisionApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
