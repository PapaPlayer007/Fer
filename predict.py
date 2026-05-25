#!/usr/bin/env python3
"""
predict_qt.py – Polished Emotion HUD using PyQt5
Modern Dark Theme, rounded UI, area-chart timeline, custom progress bars,
and a dedicated control bar for overlays.
"""
import os
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = "/home/devansh/miniconda3/envs/emotion/lib/python3.11/site-packages/PyQt5/Qt5/plugins"
import sys
import time
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN
from PIL import Image
from torchvision import transforms

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont, QLinearGradient, QPolygonF
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QDialog,
                             QPushButton, QVBoxLayout, QHBoxLayout, QSlider, QFrame,
                             QCheckBox, QGraphicsDropShadowEffect, QSizePolicy)

from data_loader import EMOTION_CLASSES, IMAGENET_MEAN, IMAGENET_STD
from gradcam import GradCAM, get_target_layer
from model import get_model

# ––––––––––––––––––––––––––––––––––––––––––––––––––––
# CONFIG
# ––––––––––––––––––––––––––––––––––––––––––––––––––––
CONFIG = {
    "weights": "checkpoints/best.pt",
    "camera_index": 0,
    "cam_width": 1280,
    "cam_height": 720,
    "face_conf_thresh": 0.90,
    "min_face_size": 60,
    "detect_every": 3,
    "track_max_dist": 100,
    "track_max_missing": 15,
    "infer_every": 2,
    "smooth_window": 10,
    "gradcam_every": 5,
}

# ––––––––––––––––––––––––––––––––––––––––––––––––––––
# COLOUR PALETTE & QSS
# ––––––––––––––––––––––––––––––––––––––––––––––––––––
C_BG          = "#0B0C10" # Deep dark background
C_PANEL       = "#1F2833" # Slightly lighter panel
C_CARD        = "#26323D" # Cards inside panel
C_ACCENT      = "#66FCF1" # Cyan accent
C_ACCENT2     = "#45A29E" # Muted cyan
C_TEXT        = "#C5C6C7"
C_TEXT_DIM    = "#8C8C91"

EMOTION_COLORS = {
    "angry":    "#EF476F", # Red/Pink
    "disgust":  "#06D6A0", # Mint green
    "fear":     "#B5179E", # Purple
    "happy":    "#FFD166", # Yellow
    "neutral":  "#A0A0A0", # Gray
    "sad":      "#118AB2", # Blue
    "surprise": "#F78C6B", # Orange
}

RECOMMENDATIONS = {
    "angry": {
        "activities": ["Take a 10‑minute walk", "Deep breathing exercise", "Journal your thoughts"],
        "quotes": ["'For every minute you remain angry, you lose sixty seconds of peace.'",
                   "'Speak when you are angry and you'll make the best speech you'll ever regret.'"],
        "songs": ["'Breathe (2 AM)' — Anna Nalick", "'Fix You' — Coldplay"],
    },
    "disgust": {
        "activities": ["Fresh air walk", "Aromatherapy", "Tidy your workspace"],
        "quotes": ["'Every experience is a valuable lesson.'",
                   "'The only way out is through.'"],
        "songs": ["'Don't Worry Be Happy' — Bobby McFerrin", "'Good as Hell' — Lizzo"],
    },
    "fear": {
        "activities": ["5‑4‑3‑2‑1 grounding", "Call a friend", "Progressive muscle relaxation"],
        "quotes": ["'Everything you want is on the other side of fear.'",
                   "'Courage is not the absence of fear.'"],
        "songs": ["'Brave' — Sara Bareilles", "'Fight Song' — Rachel Platten"],
    },
    "happy": {
        "activities": ["Share your joy", "Start a creative project", "Dance!"],
        "quotes": ["'Happiness is not something ready‑made. It comes from your actions.'",
                   "'The secret of being happy is accepting where you are.'"],
        "songs": ["'Happy' — Pharrell Williams", "'Good Day Sunshine' — The Beatles"],
    },
    "neutral": {
        "activities": ["Mindfulness meditation", "Read a chapter", "Stretch"],
        "quotes": ["'In the middle of difficulty lies opportunity.'",
                   "'Peace comes from within.'"],
        "songs": ["'Here Comes the Sun' — The Beatles", "'Vienna' — Billy Joel"],
    },
    "sad": {
        "activities": ["Call a friend", "Watch a comfort show", "Gratitude journal"],
        "quotes": ["'This too shall pass.'",
                   "'Even the darkest night will end and the sun will rise.'"],
        "songs": ["'Lean On Me' — Bill Withers", "'Here For You' — Kygo & Troye Sivan"],
    },
    "surprise": {
        "activities": ["Explore the unexpected", "Try something new", "Capture the moment"],
        "quotes": ["'Life is full of surprises.'",
                   "'The unexpected brings the unbelievable.'"],
        "songs": ["'Surprise Yourself' — Jack Garratt", "'Unexpected' — Alex Aiono"],
    },
}

rec_idx = {}

def cycle_recommendation(emotion):
    rec_idx[emotion] = (rec_idx.get(emotion, 0) + 1) % len(RECOMMENDATIONS[emotion]["activities"])

def get_recommendation(emotion):
    i = rec_idx.get(emotion, 0)
    rec = RECOMMENDATIONS.get(emotion, RECOMMENDATIONS["neutral"])
    return (rec["activities"][i], rec["quotes"][i], rec["songs"][i])

# ––––––––––––––––––––––––––––––––––––––––––––––––––––
# MODEL & INFERENCE (Unchanged Logic)
# ––––––––––––––––––––––––––––––––––––––––––––––––––––
def load_model(weights, device):
    ckpt = torch.load(weights, map_location=device)
    model_name = ckpt.get("model_name", "efficientnet_b0")
    classes = ckpt.get("classes", EMOTION_CLASSES)
    img_size = ckpt.get("img_size", 224)
    model = get_model(model_name, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return model, tf, classes

def crop_face(bgr, box, pad=10):
    h, w = bgr.shape[:2]
    return bgr[max(0,box[1]-pad):min(h,box[3]+pad),
               max(0,box[0]-pad):min(w,box[2]+pad)]

def face_probs(face_bgr, model, tf, device):
    pil = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    tensor = tf(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        return F.softmax(model(tensor), dim=1).squeeze().cpu().numpy()

class FaceTracker:
    def __init__(self, max_dist=100, max_missing=15):
        self.max_dist = max_dist
        self.max_missing = max_missing
        self._next_id = 0
        self._centroids = {}
        self._missing = {}

    def update(self, boxes: List[List[int]]) -> Dict[int, List[int]]:
        new_c = np.array([[(b[0]+b[2])/2, (b[1]+b[3])/2] for b in boxes], dtype=float) if boxes else np.empty((0,2))
        if len(new_c) == 0:
            for fid in list(self._centroids):
                self._missing[fid] = self._missing.get(fid,0)+1
                if self._missing[fid] > self.max_missing:
                    del self._centroids[fid], self._missing[fid]
            return {}
        if not self._centroids:
            result = {}
            for i, box in enumerate(boxes):
                fid = self._next_id; self._next_id += 1
                self._centroids[fid] = new_c[i]; result[fid] = box
            return result
        old_ids = list(self._centroids)
        old_c = np.array([self._centroids[i] for i in old_ids])
        dists = np.linalg.norm(old_c[:,None] - new_c[None], axis=2)
        assigned_old, assigned_new = set(), set()
        result = {}
        for _ in range(min(len(old_ids), len(boxes))):
            m, n = np.unravel_index(dists.argmin(), dists.shape)
            if dists[m,n] > self.max_dist: break
            fid = old_ids[m]
            self._centroids[fid] = new_c[n]
            self._missing.pop(fid, None)
            result[fid] = boxes[n]
            assigned_old.add(m); assigned_new.add(n)
            dists[m,:] = dists[:,n] = np.inf
        for m, fid in enumerate(old_ids):
            if m not in assigned_old:
                self._missing[fid] = self._missing.get(fid,0)+1
                if self._missing[fid] > self.max_missing:
                    del self._centroids[fid], self._missing[fid]
        for n, box in enumerate(boxes):
            if n not in assigned_new:
                fid = self._next_id; self._next_id += 1
                self._centroids[fid] = new_c[n]; result[fid] = box
        return result

# ––––––––––––––––––––––––––––––––––––––––––––––––––––
# TIMELINE GRAPH WIDGET (Upgraded to Area Chart)
# ––––––––––––––––––––––––––––––––––––––––––––––––––––
class TimelineGraph(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.history = deque(maxlen=150)
        self.setMinimumSize(200, 120)
        self.setStyleSheet(f"background-color: {C_CARD}; border-radius: 8px;")

    def add_point(self, value, emotion):
        color = QColor(EMOTION_COLORS.get(emotion, C_ACCENT2))
        self.history.append((value, color))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        
        # Base Card Background
        painter.fillRect(rect, QColor(C_CARD))

        if len(self.history) < 2:
            return

        # Grid lines
        pen = QPen(QColor(255, 255, 255, 15), 1)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        for i in range(1, 4):
            y = rect.top() + int(rect.height() * i / 4)
            painter.drawLine(rect.left() + 5, y, rect.right() - 5, y)

        pts = list(self.history)
        n = len(pts)
        w = rect.width()
        h = rect.height()
        y_baseline = rect.bottom()
        
        path = QtGui.QPainterPath()
        poly = QPolygonF()
        
        first = True
        poly.append(QPointF(rect.left(), y_baseline)) # Start polygon at bottom-left

        for i, (val, color) in enumerate(pts):
            px = rect.left() + (i * w / (n-1))
            py = y_baseline - (val * (h - 10)) # 10px padding top
            
            poly.append(QPointF(px, py))
            if first:
                path.moveTo(px, py)
                first = False
            else:
                path.lineTo(px, py)
                
        poly.append(QPointF(rect.right(), y_baseline)) # End polygon at bottom-right
        
        # Draw gradient fill under the line
        last_color = pts[-1][1]
        grad = QLinearGradient(0, rect.top(), 0, rect.bottom())
        grad.setColorAt(0, QColor(last_color.red(), last_color.green(), last_color.blue(), 100))
        grad.setColorAt(1, QColor(last_color.red(), last_color.green(), last_color.blue(), 0))
        
        painter.setBrush(grad)
        painter.setPen(Qt.NoPen)
        painter.drawPolygon(poly)

        # Draw the main line
        pen = QPen(last_color, 2)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)

        # Last dot indicator
        last_x = rect.left() + w
        last_y = y_baseline - (pts[-1][0] * (h - 10))
        painter.setBrush(last_color)
        painter.setPen(QPen(QColor(C_CARD), 2)) # Stroke around dot
        painter.drawEllipse(QtCore.QPointF(last_x, last_y), 5, 5)

# ––––––––––––––––––––––––––––––––––––––––––––––––––––
# EMOTION BAR WIDGET (Upgraded with Rounded Tracks)
# ––––––––––––––––––––––––––––––––––––––––––––––––––––
class EmotionBar(QWidget):
    def __init__(self, label, color, parent=None):
        super().__init__(parent)
        self.label = label.capitalize()
        self.color = QColor(color)
        self.prob = 0.0
        self.setFixedHeight(24)

    def set_prob(self, prob):
        self.prob = prob
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()

        # Label Text
        painter.setPen(QColor(C_TEXT))
        font = QFont("Segoe UI", 9, QFont.Bold)
        painter.setFont(font)
        painter.drawText(QRectF(0, 0, 70, rect.height()), Qt.AlignVCenter | Qt.AlignLeft, self.label)

        # Background Track
        bar_x = 75
        bar_width = rect.width() - bar_x - 45
        bar_height = 8
        bar_y = (rect.height() - bar_height) / 2
        
        track_rect = QRectF(bar_x, bar_y, bar_width, bar_height)
        painter.setBrush(QColor(15, 20, 25)) # Dark inset
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(track_rect, 4, 4)

        # Fill Bar
        if self.prob > 0.02: # Only draw if slightly visible
            filled_width = bar_width * self.prob
            fill_rect = QRectF(bar_x, bar_y, filled_width, bar_height)
            painter.setBrush(self.color)
            painter.drawRoundedRect(fill_rect, 4, 4)

        # Probability Text
        painter.setPen(QColor(C_TEXT_DIM))
        painter.drawText(QRectF(rect.right() - 40, 0, 40, rect.height()),
                         Qt.AlignVCenter | Qt.AlignRight, f"{self.prob:.0%}")


# ––––––––––––––––––––––––––––––––––––––––––––––––––––
# MAIN WINDOW
# ––––––––––––––––––––––––––––––––––––––––––––––––––––
class EmotionHUD(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Emotion HUD")
        self.setStyleSheet(f"background-color: {C_BG};")
        self.setMinimumSize(1280, 720)

        # Inference state
        self.smooth_buf = defaultdict(lambda: deque(maxlen=CONFIG["smooth_window"]))
        self.cam_cache = {}
        self.show_gradcam = True
        self.show_ids = True
        self.show_conf = True
        self.confidence_history = deque(maxlen=150)
        self.dominant_emotion = "neutral"
        self.dominant_conf = 0.0

        # Model loading
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[device] {self.device}")
        self.model, self.tf, self.classes = load_model(CONFIG["weights"], self.device)
        self.grad_cam = GradCAM(self.model, get_target_layer(self.model))
        self.mtcnn = MTCNN(keep_all=True, min_face_size=CONFIG["min_face_size"],
                           thresholds=[0.6, 0.7, CONFIG["face_conf_thresh"]],
                           device=self.device, post_process=False)
        self.tracker = FaceTracker(CONFIG["track_max_dist"], CONFIG["track_max_missing"])

        # Webcam
        self.cap = cv2.VideoCapture(CONFIG["camera_index"])
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["cam_width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["cam_height"])
        self.frame_idx = 0
        self.last_boxes = []

        # UI setup
        self._setup_ui()

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(30)  # ~33 fps

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # ==========================================
        # LEFT AREA: Video & Controls
        # ==========================================
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        # Video Frame
        video_frame = QFrame()
        video_frame.setStyleSheet(f"background-color: #000; border: 2px solid {C_PANEL}; border-radius: 12px;")
        video_layout = QVBoxLayout(video_frame)
        video_layout.setContentsMargins(2, 2, 2, 2)
        
        self.camera_label = QLabel()
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        video_layout.addWidget(self.camera_label)
        
        left_layout.addWidget(video_frame, 1)

        # Bottom Control Bar
        control_bar = QFrame()
        control_bar.setFixedHeight(50)
        control_bar.setStyleSheet(f"background-color: {C_PANEL}; border-radius: 8px;")
        control_layout = QHBoxLayout(control_bar)
        control_layout.setContentsMargins(20, 0, 20, 0)
        
        # Checkboxes for toggles
        self.cb_gradcam = self._create_checkbox("Enable Grad-CAM", True)
        self.cb_ids = self._create_checkbox("Show Face IDs", True)
        self.cb_conf = self._create_checkbox("Show Confidence", True)
        
        self.cb_gradcam.toggled.connect(self._toggle_gradcam)
        self.cb_ids.toggled.connect(self._toggle_ids)
        self.cb_conf.toggled.connect(self._toggle_conf)

        control_layout.addWidget(self.cb_gradcam)
        control_layout.addWidget(self.cb_ids)
        control_layout.addWidget(self.cb_conf)
        control_layout.addStretch()

        left_layout.addWidget(control_bar)
        main_layout.addWidget(left_widget, 7) # Stretch factor 7

        # ==========================================
        # RIGHT AREA: Dashboard Panel
        # ==========================================
        right_panel = QFrame()
        right_panel.setFixedWidth(340) # Fixed nice width for sidebar
        right_panel.setStyleSheet(f"background-color: {C_PANEL}; border-radius: 12px;")
        
        # Drop shadow for right panel
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(0, 0, 0, 100))
        shadow.setOffset(0, 4)
        right_panel.setGraphicsEffect(shadow)

        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(20, 20, 20, 20)
        right_layout.setSpacing(15)

        # Header Area
        header_layout = QHBoxLayout()
        title = QLabel("LIVE ANALYSIS")
        title.setStyleSheet(f"color: {C_TEXT}; font-size: 16px; font-weight: bold; letter-spacing: 1px;")
        
        settings_btn = QPushButton("⚙")
        settings_btn.setFixedSize(30, 30)
        settings_btn.setStyleSheet(f"""
            QPushButton {{ background-color: {C_CARD}; color: {C_TEXT}; border-radius: 15px; font-size: 16px; }}
            QPushButton:hover {{ background-color: {C_ACCENT2}; color: #fff; }}
        """)
        settings_btn.clicked.connect(self._show_settings)
        
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(settings_btn)
        right_layout.addLayout(header_layout)

        # Emotion Bars container
        bars_container = QWidget()
        bars_layout = QVBoxLayout(bars_container)
        bars_layout.setContentsMargins(0, 0, 0, 0)
        bars_layout.setSpacing(6)
        
        self.bars = []
        for emotion in self.classes:
            bar = EmotionBar(emotion, EMOTION_COLORS.get(emotion, C_ACCENT))
            self.bars.append(bar)
            bars_layout.addWidget(bar)
            
        right_layout.addWidget(bars_container)

        # Timeline Title
        line = QFrame(); line.setFrameShape(QFrame.HLine); line.setStyleSheet(f"color: {C_CARD};")
        right_layout.addWidget(line)
        
        timeline_lbl = QLabel("CONFIDENCE TREND")
        timeline_lbl.setStyleSheet(f"color: {C_TEXT_DIM}; font-size: 11px; font-weight: bold;")
        right_layout.addWidget(timeline_lbl)

        self.timeline = TimelineGraph()
        right_layout.addWidget(self.timeline)

        # Recommendation Card
        rec_card = QFrame()
        rec_card.setStyleSheet(f"background-color: {C_CARD}; border-radius: 8px;")
        rec_layout = QVBoxLayout(rec_card)
        rec_layout.setContentsMargins(15, 15, 15, 15)
        
        rec_title = QLabel("RECOMMENDATION")
        rec_title.setStyleSheet(f"color: {C_ACCENT}; font-size: 12px; font-weight: bold;")
        rec_layout.addWidget(rec_title)

        self.rec_text = QLabel()
        self.rec_text.setStyleSheet(f"color: {C_TEXT}; font-size: 13px; line-height: 1.4;")
        self.rec_text.setWordWrap(True)
        rec_layout.addWidget(self.rec_text)
        
        next_btn = QPushButton("Next Suggestion →")
        next_btn.setCursor(Qt.PointingHandCursor)
        next_btn.setStyleSheet(f"""
            QPushButton {{ background-color: transparent; color: {C_ACCENT}; border: 1px solid {C_ACCENT}; 
                           padding: 6px; border-radius: 4px; font-weight: bold; margin-top: 5px; }}
            QPushButton:hover {{ background-color: {C_ACCENT}; color: {C_BG}; }}
        """)
        next_btn.clicked.connect(lambda: cycle_recommendation(self.dominant_emotion))
        rec_layout.addWidget(next_btn, alignment=Qt.AlignCenter)

        right_layout.addWidget(rec_card)
        right_layout.addStretch() # Push everything up
        
        main_layout.addWidget(right_panel)

    def _create_checkbox(self, text, checked):
        cb = QCheckBox(text)
        cb.setChecked(checked)
        cb.setCursor(Qt.PointingHandCursor)
        cb.setStyleSheet(f"""
            QCheckBox {{ color: {C_TEXT}; font-size: 13px; font-weight: bold; }}
            QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 4px; border: 2px solid {C_TEXT_DIM}; }}
            QCheckBox::indicator:checked {{ background-color: {C_ACCENT}; border: 2px solid {C_ACCENT}; }}
        """)
        return cb

    def _toggle_gradcam(self, state): self.show_gradcam = state
    def _toggle_ids(self, state): self.show_ids = state
    def _toggle_conf(self, state): self.show_conf = state

    def _show_settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Engine Settings")
        dialog.setStyleSheet(f"background-color: {C_PANEL}; color: {C_TEXT}; font-family: 'Segoe UI';")
        dialog.setFixedSize(300, 200)
        layout = QVBoxLayout(dialog)

        lbl1 = QLabel("Face Detection Threshold")
        slider1 = QSlider(Qt.Horizontal)
        slider1.setRange(60, 100)
        slider1.setValue(int(CONFIG["face_conf_thresh"] * 100))
        slider1.setStyleSheet(f"QSlider::handle:horizontal {{ background: {C_ACCENT}; border-radius: 5px; width: 10px; }}")
        
        layout.addWidget(lbl1)
        layout.addWidget(slider1)

        lbl2 = QLabel("Smoothing Window (Frames)")
        slider2 = QSlider(Qt.Horizontal)
        slider2.setRange(1, 30)
        slider2.setValue(CONFIG["smooth_window"])
        slider2.setStyleSheet(f"QSlider::handle:horizontal {{ background: {C_ACCENT2}; border-radius: 5px; width: 10px; }}")
        
        layout.addWidget(lbl2)
        layout.addWidget(slider2)

        apply_btn = QPushButton("Apply Changes")
        apply_btn.setStyleSheet(f"""
            QPushButton {{ background-color: {C_ACCENT}; color: {C_BG}; border-radius: 4px; padding: 8px; font-weight: bold; }}
            QPushButton:hover {{ background-color: #7BFFF5; }}
        """)
        apply_btn.clicked.connect(lambda: [self._apply_settings(slider1.value()/100, slider2.value()), dialog.accept()])
        layout.addStretch()
        layout.addWidget(apply_btn)

        dialog.exec_()

    def _apply_settings(self, thresh, smooth):
        CONFIG["face_conf_thresh"] = thresh
        CONFIG["smooth_window"] = smooth
        for fid in list(self.smooth_buf.keys()):
            old = self.smooth_buf[fid]
            new = deque(old, maxlen=smooth)
            self.smooth_buf[fid] = new
        self.smooth_buf.default_factory = lambda: deque(maxlen=smooth)
        print(f"Settings applied: threshold={thresh:.2f}, smoothing={smooth}")

    def _update_frame(self):
        ret, frame = self.cap.read()
        if not ret: return
        self.frame_idx += 1

        # Face detection
        if self.frame_idx % CONFIG["detect_every"] == 0:
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            boxes_raw, probs = self.mtcnn.detect(pil)
            self.last_boxes = []
            if boxes_raw is not None:
                for box, prob in zip(boxes_raw, probs):
                    if prob and prob >= CONFIG["face_conf_thresh"]:
                        self.last_boxes.append([int(v) for v in box])

        tracked = self.tracker.update(self.last_boxes)

        # Inference
        for fid, box in tracked.items():
            face_bgr = crop_face(frame, box)
            if face_bgr.size == 0: continue
            if self.frame_idx % CONFIG["infer_every"] == 0:
                self.smooth_buf[fid].append(face_probs(face_bgr, self.model, self.tf, self.device))
            if self.show_gradcam and fid in self.smooth_buf and len(self.smooth_buf[fid]) > 0:
                if self.frame_idx % CONFIG["gradcam_every"] == 0:
                    avg = np.mean(self.smooth_buf[fid], axis=0)
                    emo_idx = int(avg.argmax())
                    pil_face = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
                    inp = self.tf(pil_face).unsqueeze(0).to(self.device).requires_grad_(True)
                    self.cam_cache[fid] = self.grad_cam(inp, class_idx=emo_idx)

        # Overlay on frame
        display_frame = frame.copy()
        for fid, box in tracked.items():
            if fid in self.smooth_buf and len(self.smooth_buf[fid]) > 0:
                avg = np.mean(self.smooth_buf[fid], axis=0)
                emo_idx = int(avg.argmax())
                emotion = self.classes[emo_idx]
                conf = float(avg[emo_idx])
                color = EMOTION_COLORS.get(emotion, C_TEXT)

                x1, y1, x2, y2 = box
                if self.show_gradcam and fid in self.cam_cache:
                    roi = display_frame[y1:y2, x1:x2]
                    rh, rw = roi.shape[:2]
                    if rh > 0 and rw > 0:
                        heat = cv2.resize(self.cam_cache[fid], (rw, rh))
                        heat_color = cv2.applyColorMap((heat*255).astype(np.uint8), cv2.COLORMAP_JET)
                        display_frame[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.55, heat_color, 0.45, 0)

                # Draw corner brackets
                self._draw_corner_brackets(display_frame, x1, y1, x2, y2, color)
                if self.show_ids:
                    cv2.putText(display_frame, f"ID {fid:02d}", (x1, y2+20),
                                cv2.FONT_HERSHEY_DUPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)
                if self.show_conf and conf > 0:
                    cv2.putText(display_frame, f"{conf:.0%}", (x2-45, y1-10),
                                cv2.FONT_HERSHEY_DUPLEX, 0.5, self._hex_to_bgr(color), 1, cv2.LINE_AA)

        # Dominant emotion update
        if tracked:
            probs_sum = np.zeros(len(self.classes))
            count = 0
            for fid in tracked:
                if fid in self.smooth_buf and len(self.smooth_buf[fid]) > 0:
                    avg = np.mean(self.smooth_buf[fid], axis=0)
                    probs_sum += avg
                    count += 1
            if count > 0:
                probs_avg = probs_sum / count
                self.dominant_conf = float(probs_avg.max())
                self.dominant_emotion = self.classes[int(probs_avg.argmax())]
        else:
            self.dominant_conf = 0.0
            self.dominant_emotion = "neutral"

        self.confidence_history.append(self.dominant_conf)
        self.timeline.add_point(self.dominant_conf, self.dominant_emotion)

        # Update bars
        for i, emotion in enumerate(self.classes):
            prob = probs_avg[i] if tracked and count > 0 else 0.0
            self.bars[i].set_prob(prob)

        # Update recommendation text format
        rec = get_recommendation(self.dominant_emotion)
        self.rec_text.setText(f"<b>Activity:</b> {rec[0]}<br><br><b>Quote:</b> {rec[1]}<br><br><b>Song:</b> {rec[2]}")

        # Convert to QImage and display
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(
            self.camera_label.width(), self.camera_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.camera_label.setPixmap(pixmap)

    def _draw_corner_brackets(self, img, x1, y1, x2, y2, color_hex, arm=20, thick=3):
        color = self._hex_to_bgr(color_hex)
        cv2.line(img, (x1, y1), (x1+arm, y1), color, thick)
        cv2.line(img, (x1, y1), (x1, y1+arm), color, thick)
        cv2.line(img, (x2, y1), (x2-arm, y1), color, thick)
        cv2.line(img, (x2, y1), (x2, y1+arm), color, thick)
        cv2.line(img, (x1, y2), (x1+arm, y2), color, thick)
        cv2.line(img, (x1, y2), (x1, y2-arm), color, thick)
        cv2.line(img, (x2, y2), (x2-arm, y2), color, thick)
        cv2.line(img, (x2, y2), (x2, y2-arm), color, thick)

    @staticmethod
    def _hex_to_bgr(hex_str):
        hex_str = hex_str.lstrip('#')
        r, g, b = int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)
        return (b, g, r)

    def closeEvent(self, event):
        self.cap.release()
        try:
            self.grad_cam.remove_hooks()
        except:
            pass
        event.accept()

if __name__ == "__main__":
    # Enable High DPI scaling
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)
    app.setStyle("Fusion") # Best base style for custom QSS
    window = EmotionHUD()
    window.show()
    sys.exit(app.exec_())