
# utilities.py
"""
Utilities: SharedDataManager, SQLiteStore, Toast widget, StatusCard (UI helper),
NotificationManager, and ChatMessageWidget for the improved UI.
"""
import sqlite3
import json
from datetime import datetime
from collections import deque
from PyQt5.QtWidgets import QLabel, QWidget, QFrame, QVBoxLayout, QHBoxLayout, QApplication
from PyQt5.QtCore import Qt, QTimer, QEasingCurve, QPropertyAnimation, pyqtProperty, QPoint, QRect, QRectF, QSize # QRectF is added here
from PyQt5.QtGui import QFont, QPainter, QColor, QPen, QBrush, QPainterPath


class SharedDataManager:
    """Lightweight buffer for recent sensor data (deque)."""
    def __init__(self, max_size=300):
        self.max_size = max_size
        self.data_buffer = deque(maxlen=max_size)

    def add_data_point(self, data_point):
        self.data_buffer.append(data_point)

    def get_latest_data(self):
        return self.data_buffer[-1] if self.data_buffer else None

    def get_all_data(self):
        return list(self.data_buffer)

    def clear(self):
        self.data_buffer.clear()


class SQLiteStore:
    """Simple SQLite persistence for timeseries sensor payloads."""
    def __init__(self, db_path="farm_data.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._ensure_table()

    def _ensure_table(self):
        cur = self.conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS sensor_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER,
            payload TEXT,
            created_at TEXT
        )""")
        self.conn.commit()

    def insert(self, timestamp, payload: dict):
        cur = self.conn.cursor()
        cur.execute("INSERT INTO sensor_data (ts, payload, created_at) VALUES (?, ?, ?)",
                    (int(timestamp), json.dumps(payload), datetime.utcnow().isoformat()))
        self.conn.commit()

    def fetch_last_n(self, n=200):
        cur = self.conn.cursor()
        cur.execute("SELECT ts, payload FROM sensor_data ORDER BY id DESC LIMIT ?", (n,))
        rows = cur.fetchall()
        return [(r[0], json.loads(r[1])) for r in reversed(rows)]


class Toast(QWidget):
    """Transient toast message (top-left inside app)."""
    def __init__(self, text, parent=None, duration=3000):
        super().__init__(parent, Qt.Tool | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.label = QLabel(text, self)
        self.label.setStyleSheet("background: rgba(0,0,0,0.85); color: white; padding: 10px; border-radius: 6px;")
        self.label.adjustSize()
        self.resize(self.label.size())
        if parent:
            geo = parent.geometry()
            self.move(geo.x() + 20, geo.y() + 20)
        self.duration = duration
        QTimer.singleShot(self.duration, self.close)

    def show(self):
        super().show()
        return self


class StatusCard(QFrame):
    """Small UI status card with animated pulse when critical."""
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setLineWidth(1)
        self.setFixedWidth(220)
        self.setFixedHeight(80)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("font-weight: bold;")
        self.value_lbl = QLabel("—")
        self.value_lbl.setStyleSheet("font-size:16px;")
        layout.addWidget(self.title_lbl)
        layout.addWidget(self.value_lbl)
        self._pulse_anim = QPropertyAnimation(self, b"pos")
        self._pulse_anim.setDuration(600)
        self._pulse_anim.setEasingCurve(QEasingCurve.InOutQuad)
        self._pulse_anim.setLoopCount(2)
        self._default_style = "QFrame { background: #ffffff; border-radius:6px; }"

    def set_value(self, text, severity="ok"):
        self.value_lbl.setText(text)
        if severity == "ok":
            self.setStyleSheet(self._default_style + "QFrame { border: 1px solid #cfcfcf; }")
        elif severity == "warn":
            self.setStyleSheet(self._default_style + "QFrame { background:#fff4e5; border:1px solid #f0a500; }")
        else:  # critical
            self.setStyleSheet(self._default_style + "QFrame { background:#ffecec; border:1px solid #ff5a5a; }")
            self._do_pulse()

    def _do_pulse(self):
        orig = self.pos()
        self._pulse_anim.stop()
        self._pulse_anim.setStartValue(orig)
        self._pulse_anim.setKeyValueAt(0.5, orig + QPoint(4, 0))
        self._pulse_anim.setEndValue(orig)
        self. _pulse_anim.start()
        
# --- New Advanced Notification System ---
class NotificationWidget(QWidget):
    def __init__(self, title, message, parent=None, severity="info"):
        super().__init__(parent, Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(320, 100)
        self.title = title
        self.message = message
        self.opacity = 0.0
        
        severity_colors = {
            "info": ("#e6f7ff", "#91d5ff"),
            "warn": ("#fffbe6", "#ffe58f"),
            "critical": ("#fff1f0", "#ffa39e")
        }
        self.bg_color, self.border_color = severity_colors.get(severity, severity_colors["info"])
        
        self.animation = QPropertyAnimation(self, b"opacity_prop")
        self.animation.setDuration(500)
        self.animation.setEasingCurve(QEasingCurve.InOutQuad)
        
        self.show_timer = QTimer(self)
        self.show_timer.setSingleShot(True)
        self.show_timer.timeout.connect(self.hide_notification)
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setOpacity(self.opacity)

        path = QPainterPath()
        # FIX: Use QRectF instead of QRect for floating point precision required by the function
        path.addRoundedRect(QRectF(0, 0, self.width(), self.height()), 8, 8)
        
        painter.fillPath(path, QBrush(QColor(self.bg_color)))
        painter.setPen(QPen(QColor(self.border_color), 2))
        painter.drawPath(path)
        
        painter.setPen(Qt.black)
        font = QFont("Arial", 10, QFont.Bold)
        painter.setFont(font)
        painter.drawText(15, 25, self.title)
        
        font.setBold(False)
        painter.setFont(font)
        rect = QRect(15, 30, self.width() - 30, self.height() - 45)
        painter.drawText(rect, Qt.TextWordWrap, self.message)

    def get_opacity_prop(self):
        return self.opacity

    def set_opacity_prop(self, value):
        self.opacity = value
        self.update()
        
    opacity_prop = pyqtProperty(float, get_opacity_prop, set_opacity_prop)

    def show_notification(self):
        self.show()
        self.animation.setDirection(QPropertyAnimation.Forward)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.start()
        self.show_timer.start(7000)

    def hide_notification(self):
        self.animation.setDirection(QPropertyAnimation.Backward)
        self.animation.setStartValue(1.0)
        self.animation.setEndValue(0.0)
        self.animation.finished.connect(self.close)
        self.animation.start()
        
class NotificationManager:
    def __init__(self, parent_window):
        self.parent = parent_window
        self.notifications = []
        self.padding = 10

    def show_notification(self, title, message, severity="info"):
        notif = NotificationWidget(title, message, self.parent, severity)
        self.notifications.append(notif)
        self.update_positions()
        notif.show_notification()
        notif.animation.finished.connect(lambda: self.remove_notification(notif))

    def remove_notification(self, notif):
        if notif in self.notifications and notif.opacity < 0.1:
            self.notifications.remove(notif)
            self.update_positions()

    def update_positions(self):
        parent_rect = self.parent.geometry()
        x = parent_rect.width() - 320 - self.padding
        y = parent_rect.height() - self.padding
        
        for notif in reversed(self.notifications):
            y -= (notif.height() + self.padding)
            notif.move(x, y)


# --- New Modern Chat Bubble Widget ---
class ChatMessageWidget(QWidget):
    def __init__(self, text, is_user, is_html=False):
        super().__init__()
        self.is_user = is_user
        
        layout = QHBoxLayout(self)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.RichText if is_html else Qt.PlainText)
        self.label.setFont(QFont("Arial", 11))
        
        if is_user:
            self.label.setStyleSheet("""
                background-color: #dcf8c6;
                color: black;
                padding: 10px;
                border-radius: 10px;
                border-bottom-right-radius: 0;
            """)
            layout.addStretch(1)
            layout.addWidget(self.label, 8)
        else:
            self.label.setStyleSheet("""
                background-color: white;
                color: black;
                padding: 10px;
                border-radius: 10px;
                border-bottom-left-radius: 0;
            """)
            layout.addWidget(self.label, 8)
            layout.addStretch(1)
            
        self.setLayout(layout)

    def set_text(self, text, is_html=False):
        self.label.setTextFormat(Qt.RichText if is_html else Qt.PlainText)
        self.label.setText(text)
        # Adjust the size hint after text change
        self.parentWidget().updateGeometry()

