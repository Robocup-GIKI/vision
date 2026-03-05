import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage

#separate QThread, no ui freeze

class VideoThread(QThread):
    change_pixmap_signal = Signal(QImage)
    corners_signal = Signal(bool, object)  # True/False if corners found, and the corners

    def __init__(self, camera_index=0, detect_corners=False, chessboard_size=(12, 8)):
        super().__init__()
        self.camera_index = camera_index
        self._run_flag = True
        self.detect_corners = detect_corners
        self.chessboard_size = chessboard_size

    def run(self):
        # Initialize camera
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"Failed to open camera {self.camera_index}")
            self._run_flag = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)

        while self._run_flag:
            ret, frame = cap.read()
            if ret:
                display_frame = frame.copy()
                found = False
                corners = None

                if self.detect_corners:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    found, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
                    if found:
                        cv2.drawChessboardCorners(display_frame, self.chessboard_size, corners, found)
                        # Add a green border for visual feedback
                        cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1]-1, display_frame.shape[0]-1), (0, 255, 0), 10)
                    
                    self.corners_signal.emit(found, frame if found else None)

                # Convert to Qt format for display
                rgb_image = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.change_pixmap_signal.emit(qt_image)
            
            # Simple sleep to roughly limit framerate if taking too long, read() usually blocks
            self.msleep(10)

        # Shut down camera
        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()
