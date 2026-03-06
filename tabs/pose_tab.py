import cv2
import numpy as np
import json
import os
from datetime import datetime

from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                               QLabel, QListWidget, QListWidgetItem, QGroupBox, 
                               QMessageBox, QComboBox, QTextEdit)
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PySide6.QtCore import Qt, Signal, QPoint

from video_thread import VideoThread

class ClickableVideoLabel(QLabel):
    point_clicked = Signal(QPoint)
    mouse_moved = Signal(QPoint)
    
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(640, 480)
        self.setStyleSheet("border: 2px solid #333; background-color: #f0f0f0;")
        self.setAlignment(Qt.AlignCenter)
        self.current_pixmap = None
        
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.current_pixmap:
            img_pos = self.get_image_coordinates(event.position().toPoint())
            if img_pos:
                self.point_clicked.emit(img_pos)
                
    def mouseMoveEvent(self, event):
        if self.current_pixmap:
            img_pos = self.get_image_coordinates(event.position().toPoint())
            if img_pos:
                self.mouse_moved.emit(img_pos)

    def get_image_coordinates(self, widget_pos):
        if not self.current_pixmap: return None
        
        l_size = self.size()
        p_size = self.current_pixmap.size()
        
        scale = max(p_size.width() / l_size.width(), p_size.height() / l_size.height())
        d_width = int(p_size.width() / scale)
        d_height = int(p_size.height() / scale)
        
        off_x = (l_size.width() - d_width) // 2
        off_y = (l_size.height() - d_height) // 2
        
        if (widget_pos.x() < off_x or widget_pos.x() > off_x + d_width or
            widget_pos.y() < off_y or widget_pos.y() > off_y + d_height):
            return None
            
        return QPoint(int((widget_pos.x() - off_x) * scale), int((widget_pos.y() - off_y) * scale))


class PoseTab(QWidget):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Field dimensions in meters
        self.field_length = self.config.get('field', {}).get('length', 3.527)
        self.field_width = self.config.get('field', {}).get('width', 2.351)
        
        fl, fw = self.field_length, self.field_width
        self.world_points = np.array([
            [-fl/2, fw/2, 0],   # TL
            [fl/2, fw/2, 0],    # TR
            [-fl/2, -fw/2, 0],  # BL
            [fl/2, -fw/2, 0],   # BR
            [0, fw/2, 0],       # CT
            [0, -fw/2, 0],      # CB
            [-fl/2, 0, 0],      # CL
            [fl/2, 0, 0]        # CR
        ], dtype=np.float32)
        
        self.point_labels = [
            "Top Left Corner", "Top Right Corner", 
            "Bottom Left Corner", "Bottom Right Corner",
            "Center Top", "Center Bottom", "Center Left", "Center Right"
        ]
        
        self.video_thread = None
        self.image_points = []
        self.calib_data = None
        self.raw_frame = None
        
        self.setup_ui()
        self.load_calibration()
        self.populate_point_list()

    def load_calibration(self):
        calib_file = "calib/calibration.json"
        if os.path.exists(calib_file):
            try:
                with open(calib_file, 'r') as f:
                    self.calib_data = json.load(f)
            except Exception as e:
                pass
                
    def check_calibration(self):
        if not self.calib_data:
            QMessageBox.warning(self, "No Calibration", 
                              "Run calibration on Tab 2 before opening pose estimation.")
            return False
        return True

    #again lot of pyside6 code
    def setup_ui(self):
        main_layout = QHBoxLayout(self)
        left_panel = QVBoxLayout()
        right_panel = QVBoxLayout()
        
        # Left Panel Configuration
        camera_layout = QHBoxLayout()
        camera_layout.addWidget(QLabel("Camera:"))
        self.camera_combo = QComboBox()
        for i in range(4): self.camera_combo.addItem(f"Camera {i}")
        camera_layout.addWidget(self.camera_combo)
        
        self.start_btn = QPushButton("Start Camera")
        self.start_btn.clicked.connect(self.toggle_camera)
        camera_layout.addWidget(self.start_btn)
        left_panel.addLayout(camera_layout)
        
        self.video_label = ClickableVideoLabel()
        self.video_label.point_clicked.connect(self.on_point_clicked)
        self.video_label.mouse_moved.connect(self.update_zoom_preview)
        left_panel.addWidget(self.video_label)
        
        # Magnifying glass layout
        zoom_layout = QHBoxLayout()
        self.zoom_label = QLabel()
        self.zoom_label.setFixedSize(160, 160)
        self.zoom_label.setStyleSheet("border: 2px solid orange; background-color: black;")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        
        zoom_info = QLabel("<b>Zoom Preview</b><br/>Hover over main feed<br/>to click precisely.")
        zoom_layout.addWidget(zoom_info)
        zoom_layout.addWidget(self.zoom_label)
        zoom_layout.addStretch()
        left_panel.addLayout(zoom_layout)
        
        controls = QHBoxLayout()
        self.reset_btn = QPushButton("Reset Points")
        self.reset_btn.clicked.connect(self.reset_points)
        controls.addWidget(self.reset_btn)
        
        self.undo_btn = QPushButton("Undo Last Point")
        self.undo_btn.clicked.connect(self.undo_last_point)
        controls.addWidget(self.undo_btn)
        
        self.calc_btn = QPushButton("Calculate Pose & Draw Grid")
        self.calc_btn.clicked.connect(self.calculate_pose)
        self.calc_btn.setEnabled(False)
        self.calc_btn.setStyleSheet("font-weight: bold;")
        controls.addWidget(self.calc_btn)
        left_panel.addLayout(controls)
        
        # Right Panel Configuration
        inst_lbl = QLabel("<b>Directions:</b><br/>Click the specified points on the field boundary.")
        right_panel.addWidget(inst_lbl)
        
        self.point_list = QListWidget()
        right_panel.addWidget(self.point_list)
        
        self.results_txt = QTextEdit()
        self.results_txt.setReadOnly(True)
        right_panel.addWidget(self.results_txt)
        
        main_layout.addLayout(left_panel, 2)
        main_layout.addLayout(right_panel, 1)

    def populate_point_list(self):
        self.point_list.clear()
        for i, lbl in enumerate(self.point_labels):
            w = self.world_points[i]
            item = QListWidgetItem(f"{i+1}. {lbl} ({w[0]:.2f}, {w[1]:.2f})m")
            if i == len(self.image_points):
                item.setBackground(QColor(255, 255, 0, 100))
            elif i < len(self.image_points):
                item.setBackground(QColor(0, 255, 0, 100))
            self.point_list.addItem(item)
            
        if len(self.image_points) >= len(self.point_labels):
            self.calc_btn.setEnabled(True)
            self.calc_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")

    def reset_points(self):
        self.image_points.clear()
        self.calc_btn.setEnabled(False)
        self.calc_btn.setStyleSheet("font-weight: bold;")
        self.populate_point_list()

    def undo_last_point(self):
        if self.image_points:
            self.image_points.pop()
            self.calc_btn.setEnabled(False)
            self.calc_btn.setStyleSheet("font-weight: bold;")
            if hasattr(self, 'projection_overlay'):
                del self.projection_overlay
            self.populate_point_list()

    def toggle_camera(self):
        if not self.check_calibration(): return
        
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.start_btn.setText("Start Camera")
        else:
            self.video_thread = VideoThread(self.camera_combo.currentIndex(), False)
            self.video_thread.change_pixmap_signal.connect(self.update_frame)
            self.video_thread.start()
            self.start_btn.setText("Stop Camera")

    def update_frame(self, qt_image):
        # We save a cv2 compatible copy for pose projection drawing
        w, h = qt_image.width(), qt_image.height()
        ptr = qt_image.bits()
        # ptr is a memoryview, copy array
        arr = np.array(ptr).reshape(h, w, 3) 
        self.raw_frame = arr.copy()
        
        pixmap = QPixmap.fromImage(qt_image)
        self.video_label.current_pixmap = pixmap.copy()
        
        # Draw current points
        painter = QPainter(pixmap)
        for i, pt in enumerate(self.image_points):
            painter.setPen(QPen(QColor(0, 255, 0) if i < len(self.image_points)-1 else QColor(255, 0, 0), 3))
            painter.drawEllipse(pt[0]-5, pt[1]-5, 10, 10)
            painter.drawText(pt[0]+10, pt[1]-10, str(i+1))
            
        # Draw overlay if calculated
        if hasattr(self, 'projection_overlay') and self.projection_overlay:
            painter.setPen(QPen(QColor(255, 165, 0), 2)) # Orange lines
            lines = self.projection_overlay
            for p1, p2 in lines:
                painter.drawLine(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
                
        painter.end()
        self.video_label.setPixmap(pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def update_zoom_preview(self, pos):
        if self.raw_frame is None: return
        
        x, y = pos.x(), pos.y()
        z_size = 40 # 2*z_size is the bounding box
        
        # Ensure bounds
        y1, y2 = max(0, y-z_size), min(self.raw_frame.shape[0], y+z_size)
        x1, x2 = max(0, x-z_size), min(self.raw_frame.shape[1], x+z_size)
        
        crop = self.raw_frame[y1:y2, x1:x2].copy()
        if crop.size == 0: return
        
        # Draw reticle on crop
        cy, cx = y - y1, x - x1
        cv2.line(crop, (cx-5, cy), (cx+5, cy), (255,0,0), 1)
        cv2.line(crop, (cx, cy-5), (cx, cy+5), (255,0,0), 1)
        
        h, w, ch = crop.shape
        qt_img = QImage(crop.data, w, h, ch*w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(self.zoom_label.size(), Qt.KeepAspectRatio)
        self.zoom_label.setPixmap(pixmap)

    def on_point_clicked(self, point):
        if len(self.image_points) < len(self.point_labels):
            self.image_points.append([point.x(), point.y()])
            if hasattr(self, 'projection_overlay'):
                del self.projection_overlay # clear old overlay
            self.populate_point_list()

    def calculate_pose(self):
        try:
            cam_mtx = np.array(self.calib_data['camera_matrix'], dtype=np.float32)
            dist_cfs = np.array(self.calib_data['distortion_coefficients'], dtype=np.float32)
            img_pts = np.array(self.image_points, dtype=np.float32)

            ret, rvec, tvec = cv2.solvePnP(self.world_points, img_pts, cam_mtx, dist_cfs)
            
            if ret:
                rmat, _ = cv2.Rodrigues(rvec)
                cam_pos = -rmat.T @ tvec
                
                res = "<b>Extrinsics Solved!</b><hr/>"
                res += f"<b>Camera XYZ (m):</b><br/>X: {cam_pos[0][0]:.3f}<br/>Y: {cam_pos[1][0]:.3f}<br/>Z: {cam_pos[2][0]:.3f}<br/>"
                
                # Math for drawing 3D field grid onto 2D image
                fl, fw = self.field_length, self.field_width
                # Outer grid
                grid_3d = np.array([
                    [-fl/2, fw/2, 0], [fl/2, fw/2, 0],
                    [fl/2, fw/2, 0], [fl/2, -fw/2, 0],
                    [fl/2, -fw/2, 0], [-fl/2, -fw/2, 0],
                    [-fl/2, -fw/2, 0], [-fl/2, fw/2, 0],
                    # Center line
                    [0, fw/2, 0], [0, -fw/2, 0]
                ], dtype=np.float32)
                
                proj_pts, _ = cv2.projectPoints(grid_3d, rvec, tvec, cam_mtx, dist_cfs)
                proj_pts = proj_pts.reshape(-1, 2)
                
                self.projection_overlay = []
                for i in range(0, len(proj_pts), 2):
                    self.projection_overlay.append((proj_pts[i], proj_pts[i+1]))
                    
                self.results_txt.setHtml(res)
                
                # Save Pose
                pose_data = {
                    'timestamp': datetime.now().isoformat(),
                    'camera_position': cam_pos.ravel().tolist(),
                    'rotation_vector': rvec.ravel().tolist(),
                    'translation_vector': tvec.ravel().tolist()
                }
                
                out_path = os.path.join("pose_results", f"camera_pose_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
                with open(out_path, 'w') as f:
                    json.dump(pose_data, f, indent=4)
                    
                QMessageBox.information(self, "Success", f"Pose saved to {out_path}.\nThe calculated 3D field will be drawn as an orange grid onto your camera feed if the calibration is correct!")
                
            else:
                QMessageBox.critical(self, "Error", "PnP solver failed.")
        except Exception as e:
            QMessageBox.critical(self, "Exception", str(e))
