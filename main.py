
# main.py
"""
Main application: improved dashboard, decision support, anomaly integration,
animated status cards, and a Chat UI (Ollama if installed, otherwise fallback).
"""
import sys
import json
import random
import time

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QCheckBox, QLabel, QDoubleSpinBox, QPushButton, QFormLayout,
    QGroupBox, QLineEdit, QTextBrowser, QScrollArea, QSpinBox,
    QStackedWidget, QListWidget, QSplitter, QGridLayout, QSizePolicy,
    QListWidgetItem, QStatusBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QObject
from PyQt5.QtGui import QFont, QColor

import pyqtgraph as pg

from utilities import (
    SharedDataManager, SQLiteStore, Toast, StatusCard, NotificationManager,
    ChatMessageWidget
)
from anomaly_detector import AnomalyDetectorThread

# Try to import ollama for optional LLM integration
try:
    import ollama
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False

# --- Sensor config ---
SENSOR_CONFIG = {
    "Soil Health": {
        "pH": {"min": 0, "max": 14, "default_min": 6.0, "default_max": 7.5, "unit": ""},
        "Moisture": {"min": 0, "max": 100, "default_min": 35.0, "default_max": 65.0, "unit": "%"},
        "Nitrogen (N)": {"min": 0, "max": 250, "default_min": 80.0, "default_max": 150.0, "unit": "ppm"},
        "Potassium (K)": {"min": 0, "max": 250, "default_min": 120.0, "default_max": 180.0, "unit": "ppm"},
    },
    "Weather": {
        "Temperature": {"min": -20, "max": 50, "default_min": 18.0, "default_max": 28.0, "unit": "°C"},
        "Humidity": {"min": 0, "max": 100, "default_min": 50.0, "default_max": 80.0, "unit": "%"},
        "Rainfall": {"min": 0, "max": 50, "default_min": 0.0, "default_max": 5.0, "unit": "mm/h"},
    },
    "Crop Health": {
        "NDVI": {"min": -1, "max": 1, "default_min": 0.6, "default_max": 0.9, "unit": ""},
    }
}

# -------------------------
# Sensor control widget (same as before, but kept compact)
# -------------------------
class SensorControlWidget(QWidget):
    outlier_requested = pyqtSignal(int)
    def __init__(self, sensor_name, config):
        super().__init__()
        self.sensor_name = sensor_name
        self.unit = config.get("unit", "")
        self.global_min = config.get("min", 0)
        self.global_max = config.get("max", 100)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6,2,6,2)

        self.checkbox = QCheckBox(self.sensor_name)
        self.checkbox.setChecked(True)
        self.value_label = QLabel("Value: --")
        self.value_label.setFixedWidth(160)

        self.min_spinbox = QDoubleSpinBox()
        self.min_spinbox.setRange(self.global_min, self.global_max)
        self.min_spinbox.setValue(config.get("default_min", self.global_min))
        self.min_spinbox.setDecimals(2)
        self.min_spinbox.setSuffix(f" {self.unit}")

        self.max_spinbox = QDoubleSpinBox()
        self.max_spinbox.setRange(self.global_min, self.global_max)
        self.max_spinbox.setValue(config.get("default_max", self.global_max))
        self.max_spinbox.setDecimals(2)
        self.max_spinbox.setSuffix(f" {self.unit}")

        self.outlier_count_spinbox = QSpinBox()
        self.outlier_count_spinbox.setRange(1, 10)
        self.outlier_count_spinbox.setValue(3)
        self.outlier_button = QPushButton("Inject Outlier")
        self.outlier_button.clicked.connect(lambda: self.outlier_requested.emit(self.outlier_count_spinbox.value()))

        layout.addWidget(self.checkbox, 2)
        layout.addWidget(self.value_label, 1)
        layout.addWidget(QLabel("Min:"))
        layout.addWidget(self.min_spinbox, 1)
        layout.addWidget(QLabel("Max:"))
        layout.addWidget(self.max_spinbox, 1)
        layout.addSpacing(8)
        layout.addWidget(self.outlier_button)

    def set_current_value(self, value, is_outlier=False):
        style = "color: red; font-weight: bold;" if is_outlier else "color: black;"
        self.value_label.setStyleSheet(style)
        try:
            self.value_label.setText(f"Value: {value:.2f} {self.unit}")
        except Exception:
            self.value_label.setText(f"Value: {value} {self.unit}")

# -------------------------
# Data generator (simulator)
# -------------------------
class DataGeneratorThread(QThread):
    data_generated = pyqtSignal(dict, dict)
    def __init__(self, sensor_widgets, interval=1.0):
        super().__init__()
        self.sensor_widgets = sensor_widgets
        self._is_running = False
        self.outlier_state = {}
        self.interval = interval

    def inject_outlier(self, category, sensor_name, count):
        self.outlier_state[(category, sensor_name)] = self.outlier_state.get((category, sensor_name), 0) + count

    def run(self):
        self._is_running = True
        ts = int(time.time())
        while self._is_running:
            data = {'timestamp': ts}
            outlier_flags = {}
            for category, sensors in self.sensor_widgets.items():
                cat_data = {}
                cat_outlier = {}
                for name, widget in sensors.items():
                    if not widget.checkbox.isChecked():
                        continue
                    key = (category, name)
                    is_out = False
                    if self.outlier_state.get(key, 0) > 0:
                        is_out = True
                        self.outlier_state[key] -= 1
                    minv, maxv = widget.min_spinbox.value(), widget.max_spinbox.value()
                    if is_out:
                        value = random.uniform(widget.global_max * 1.02, widget.global_max * 1.6)
                    else:
                        value = random.uniform(minv, maxv)
                    cat_data[name] = float(value)
                    cat_outlier[name] = bool(is_out)
                if cat_data:
                    data[category.replace(" ", "_")] = cat_data
                    outlier_flags[category] = cat_outlier
            if len(data) > 1:
                self.data_generated.emit(data, outlier_flags)
                ts += 1
            time.sleep(self.interval)

    def stop(self):
        self._is_running = False
        self.wait()

# --------------------------------
# Automated Decision Support Thread (IMPROVED)
# --------------------------------
class DecisionSupportThread(QThread):
    recommendation_signal = pyqtSignal(str, str)  # title, message

    def __init__(self, data_manager, main_window_ref):
        super().__init__()
        self.data_manager = data_manager
        self.main_window = main_window_ref
        self._is_running = False
        self.last_recommendations = set()

    def run(self):
        self._is_running = True
        while self._is_running:
            time.sleep(5)  # Run analysis every 5 seconds
            latest = self.data_manager.get_latest_data()
            if not latest:
                continue
            
            recs = self.run_analysis(latest)

            new_recs = set(f"{r[0]}:{r[1]}" for r in recs)
            if new_recs and new_recs != self.last_recommendations:
                for sev, msg in recs:
                    self.recommendation_signal.emit(sev, msg)
                self.last_recommendations = new_recs
            elif not new_recs:
                 self.last_recommendations.clear()


    def run_analysis(self, data):
        recs = []
        soil = data.get("Soil_Health", {})
        weather = data.get("Weather", {})
        crop = data.get("Crop_Health", {})
        
        moisture = soil.get("Moisture")
        nitrogen = soil.get("Nitrogen (N)")
        ndvi = crop.get("NDVI")

        # Cross-reference NDVI with other factors
        if ndvi is not None and ndvi < 0.48:
            if moisture is not None and moisture < 35:
                recs.append(("[ALERT]", "Low NDVI with low soil moisture suggests severe water stress. Urgent irrigation needed."))
            elif nitrogen is not None and nitrogen < 70:
                recs.append(("[WARN]", "Low NDVI and low nitrogen detected. This indicates a likely nutrient deficiency."))
            else:
                recs.append(("[WARN]", "Low NDVI detected. Inspect crops for pests, disease, or other stressors."))
        
        # Moisture specific alerts
        if moisture is not None:
            if moisture < 30:
                recs.append(("[CRITICAL]", f"Soil moisture is critical at {moisture:.1f}%. Immediate irrigation required."))
            elif moisture < 40:
                recs.append(("[WARN]", f"Soil moisture is low ({moisture:.1f}%). Plan to irrigate soon."))

        # Nitrogen specific alerts
        if nitrogen is not None and nitrogen < 60:
            recs.append(("[WARN]", f"Nitrogen levels are very low ({nitrogen:.1f} ppm). Consider applying nitrogen-rich fertilizer."))

        # High temperature alerts
        if weather.get("Temperature", 20) > 35:
            recs.append(("[INFO]", "High temperatures detected. Ensure crops are well hydrated to prevent heat stress."))

        # Anomaly alerts
        if hasattr(self.main_window, 'last_anomaly') and self.main_window.last_anomaly:
            a = self.main_window.last_anomaly
            if a.get('is_global_anomaly'):
                recs.append(("[ALERT]", f"A global sensor anomaly was detected (score {a.get('global_score',0):.3f}). This may indicate a systemic issue."))

        return recs


    def stop(self):
        self._is_running = False
        self.wait()

# -------------------------
# Pages: Home, Simulator, Dashboard, Decision, AI Chat
# -------------------------
class HomePage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        title = QLabel("AI-Driven Precision Agriculture")
        title.setFont(QFont('Arial', 22, QFont.Bold))
        desc = QLabel("Start simulator → monitor dashboard → get real-time decision support.\nUse AI Chat to ask about crops and sensor data.")
        desc.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(desc)


class SimulatorPage(QWidget):
    def __init__(self):
        super().__init__()
        self.sensor_widgets = {}
        layout = QVBoxLayout(self)
        ctl = QGroupBox("Controls")
        cl = QHBoxLayout(ctl)
        self.start_btn = QPushButton("Start Simulation")
        reset_btn = QPushButton("Reset Defaults")
        cl.addWidget(self.start_btn)
        cl.addWidget(reset_btn)
        reset_btn.clicked.connect(self.reset_defaults)
        layout.addWidget(ctl)

        sensors_box = QGroupBox("Sensors")
        sb_layout = QVBoxLayout(sensors_box)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        scroll.setWidget(content)

        for category, items in SENSOR_CONFIG.items():
            cat_group = QGroupBox(category)
            form = QFormLayout(cat_group)
            self.sensor_widgets[category] = {}
            for name, cfg in items.items():
                w = SensorControlWidget(name, cfg)
                w.outlier_requested.connect(lambda cnt, c=category, n=name: self.request_outlier(c, n, cnt))
                self.sensor_widgets[category][name] = w
                form.addRow(w)
            content_layout.addWidget(cat_group)

        sb_layout.addWidget(scroll)
        layout.addWidget(sensors_box)

    def reset_defaults(self):
        for c, sensors in SENSOR_CONFIG.items():
            for name, cfg in sensors.items():
                w = self.sensor_widgets[c][name]
                w.min_spinbox.setValue(cfg["default_min"])
                w.max_spinbox.setValue(cfg["default_max"])

    def request_outlier(self, cat, sen, count):
        # overwritten by MainWindow
        pass


class DashboardPage(QWidget):
    def __init__(self, data_manager: SharedDataManager):
        super().__init__()
        pg.setConfigOption('background', 'w')
        pg.setConfigOption('foreground', 'k')
        self.data_manager = data_manager
        layout = QVBoxLayout(self)
        # Top status cards
        self.cards_container = QWidget()
        g = QGridLayout(self.cards_container)
        g.setSpacing(10)
        self.cards = {}
        titles = ["Soil Moisture", "Soil pH", "NDVI", "Temperature"]
        for i, t in enumerate(titles):
            c = StatusCard(t)
            g.addWidget(c, 0, i)
            self.cards[t] = c
        layout.addWidget(self.cards_container)

        # Plots area
        self.plot_area = QWidget()
        ph = QVBoxLayout(self.plot_area)
        self.plots = {}
        self.curves = {}
        plot_defs = {
            "Soil": ["Moisture", "pH", "Nitrogen (N)", "Potassium (K)"],
            "Weather": ["Temperature", "Humidity", "Rainfall"],
            "Crop": ["NDVI"]
        }
        for title, keys in plot_defs.items():
            pw = pg.PlotWidget(title=title)
            pw.setMinimumHeight(200)
            pw.addLegend()
            ph.addWidget(pw)
            self.plots[title] = pw
            self.curves[title] = {}
            pens = [pg.mkPen(color) for color in ['b', 'g', 'r', 'm', 'c', 'y']]
            for i, k in enumerate(keys):
                self.curves[title][k] = pw.plot([], [], pen=pens[i % len(pens)], name=k)
        layout.addWidget(self.plot_area)

    def update_ui_from_data(self):
        all_data = self.data_manager.get_all_data()
        if not all_data:
            return
        ts = [int(d['timestamp']) for d in all_data]
        def collect(cat_key, key):
            arr = []
            for d in all_data:
                arr.append(d.get(cat_key, {}).get(key, 0))
            return arr

        try:
            # update plots
            self.curves["Soil"]["Moisture"].setData(ts, collect("Soil_Health", "Moisture"))
            self.curves["Soil"]["pH"].setData(ts, collect("Soil_Health", "pH"))
            self.curves["Soil"]["Nitrogen (N)"].setData(ts, collect("Soil_Health", "Nitrogen (N)"))
            self.curves["Soil"]["Potassium (K)"].setData(ts, collect("Soil_Health", "Potassium (K)"))

            self.curves["Weather"]["Temperature"].setData(ts, collect("Weather", "Temperature"))
            self.curves["Weather"]["Humidity"].setData(ts, collect("Weather", "Humidity"))
            self.curves["Weather"]["Rainfall"].setData(ts, collect("Weather", "Rainfall"))

            self.curves["Crop"]["NDVI"].setData(ts, collect("Crop_Health", "NDVI"))

            latest = self.data_manager.get_latest_data()
            if latest:
                # update status cards with severity heuristics
                moisture = latest.get("Soil_Health", {}).get("Moisture", None)
                if moisture is not None:
                    sev = "ok"
                    if moisture < 30: sev = "critical"
                    elif moisture < 40: sev = "warn"
                    self.cards["Soil Moisture"].set_value(f"{moisture:.1f} %", severity=sev)

                phv = latest.get("Soil_Health", {}).get("pH", None)
                if phv is not None:
                    sev = "ok" if 5.5 <= phv <= 8 else "warn"
                    self.cards["Soil pH"].set_value(f"{phv:.2f}", severity=sev)

                ndvi = latest.get("Crop_Health", {}).get("NDVI", None)
                if ndvi is not None:
                    sev = "ok" if ndvi >= 0.5 else "warn"
                    self.cards["NDVI"].set_value(f"{ndvi:.2f}", severity=sev)

                tmp = latest.get("Weather", {}).get("Temperature", None)
                if tmp is not None:
                    sev = "warn" if tmp > 33 else "ok"
                    self.cards["Temperature"].set_value(f"{tmp:.1f} °C", severity=sev)

        except Exception as e:
            print("Dashboard update error:", e)


class ManualDecisionSupportPage(QWidget):
    def __init__(self, data_manager: SharedDataManager):
        super().__init__()
        self.data_manager = data_manager
        layout = QVBoxLayout(self)
        
        info_label = QLabel("Automated decision support is now active and will show pop-up alerts.\n"
                            "This page provides a manual snapshot and historical context.")
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        self.run_btn = QPushButton("Run Manual Analysis")
        self.run_btn.clicked.connect(self.run_analysis)
        layout.addWidget(self.run_btn)
        
        self.out = QTextBrowser()
        self.out.setFont(QFont('Courier New', 11))
        layout.addWidget(self.out)

    def run_analysis(self):
        latest = self.data_manager.get_latest_data()
        if not latest:
            self.out.setText("No data available. Start the simulator.")
            return

        recs = []
        soil = latest.get("Soil_Health", {})
        if soil.get("Moisture", 50) < 30:
            recs.append("[CRITICAL] Soil moisture very low — immediate irrigation required.")
        elif soil.get("Moisture", 50) < 40:
            recs.append("[WARN] Soil moisture below optimal. Schedule irrigation soon.")

        if soil.get("Nitrogen (N)", 100) < 60:
            recs.append("[WARN] Nitrogen levels low — consider nitrogen-rich fertilizer.")

        ndvi = latest.get("Crop_Health", {}).get("NDVI", None)
        if ndvi is not None and ndvi < 0.48:
            recs.append("[WARN] Low NDVI detected — check pests, disease, or water stress.")

        weather = latest.get("Weather", {})
        if weather.get("Temperature", 20) > 35:
            recs.append("[INFO] High temperature — ensure hydration and consider shade.")

        parent = self.window()
        if hasattr(parent, 'last_anomaly') and parent.last_anomaly:
            a = parent.last_anomaly
            if a.get('is_global_anomaly'):
                recs.append(f"[ALERT] Global anomaly detected (score {a.get('global_score',0):.3f}). Inspect sensors/environment.")
            per = a.get('per_sensor', {})
            top = sorted(per.items(), key=lambda x: abs(x[1].get('zscore',0)), reverse=True)[:3]
            if top:
                recs.append("[INFO] Sensors with largest deviations:")
                for k,v in top:
                    recs.append(f"  - {k}: z={v.get('zscore',0):.2f} anomaly={v.get('is_anomaly',0)}")

        if not recs:
            recs = ["[OK] All parameters within normal ranges. Continue monitoring."]

        out = "--- Manual Decision Support Analysis ---\n\nLatest Data Snapshot:\n"
        out += json.dumps(latest, indent=2)
        out += "\n\nRecommendations:\n"
        out += "\n".join(f"- {r}" for r in recs)
        self.out.setText(out)


# --- Ollama Streaming Worker ---
class OllamaWorker(QObject):
    chunk_received = pyqtSignal(str)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, model, messages):
        super().__init__()
        self.model = model
        self.messages = messages

    def run(self):
        try:
            stream = ollama.chat(
                model=self.model,
                messages=self.messages,
                stream=True
            )
            for chunk in stream:
                content = chunk['message']['content']
                self.chunk_received.emit(content)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished.emit()


class AIChatPage(QWidget):
    """Chat interface with streaming support for Ollama."""
    def __init__(self, data_manager: SharedDataManager):
        super().__init__()
        self.data_manager = data_manager
        self.ollama_thread = None
        self.ollama_worker = None
        self.current_response_bubble = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        
        self.chat_history_list = QListWidget()
        self.chat_history_list.setSpacing(5)
        self.chat_history_list.setStyleSheet("QListWidget { background-color: #f0f0f0; border: none; }")
        layout.addWidget(self.chat_history_list)

        h = QHBoxLayout()
        self.user_input = QLineEdit()
        self.user_input.setPlaceholderText("Ask: e.g. 'Is moisture OK?' or 'Should I fertilize?'")
        self.user_input.setFont(QFont('Arial', 11))
        self.user_input.setStyleSheet("padding: 8px; border: 1px solid #ccc; border-radius: 4px;")
        self.send_btn = QPushButton("Send")
        self.send_btn.setStyleSheet("padding: 8px 12px; background-color: #007bff; color: white; border: none; border-radius: 4px;")
        self.send_btn.clicked.connect(self.send_message)
        self.user_input.returnPressed.connect(self.send_message)

        h.addWidget(self.user_input)
        h.addWidget(self.send_btn) # FIX: Was 'send_btn' which caused the NameError
        layout.addLayout(h)
        
        if not OLLAMA_AVAILABLE:
            self.add_message("<i>Ollama not available — using local assistant.</i>", is_user=False, is_html=True)

    def add_message(self, text, is_user, is_html=False):
        item = QListWidgetItem(self.chat_history_list)
        bubble = ChatMessageWidget(text, is_user, is_html=is_html)
        item.setSizeHint(bubble.sizeHint())
        self.chat_history_list.addItem(item)
        self.chat_history_list.setItemWidget(item, bubble)
        self.chat_history_list.scrollToBottom()
        return bubble

    def send_message(self):
        text = self.user_input.text().strip()
        if not text:
            return
        
        self.add_message(text, is_user=True)
        self.user_input.clear()
        
        latest = self.data_manager.get_latest_data()
        if not latest:
            self.add_message("No sensor data available yet. Start the simulator.", is_user=False)
            return

        if OLLAMA_AVAILABLE:
            self.start_ollama_stream(text, latest)
        else:
            answer = self._rule_based_answer(text.lower(), latest)
            self.add_message(answer, is_user=False)

    def start_ollama_stream(self, text, latest_data):
        self.send_btn.setEnabled(False)
        self.current_response_bubble = self.add_message("<i>Assistant is typing...</i>", is_user=False, is_html=True)
        
        full_prompt = f"You are an expert agricultural assistant. Based on this sensor data snapshot:\n{json.dumps(latest_data, indent=2)}\n\nAnswer the user's question: {text}"
        messages = [{'role': 'user', 'content': full_prompt}]

        self.ollama_thread = QThread()
        self.ollama_worker = OllamaWorker(model='phi3:mini', messages=messages)
        self.ollama_worker.moveToThread(self.ollama_thread)

        self.ollama_worker.chunk_received.connect(self.append_to_response)
        self.ollama_worker.finished.connect(self.finish_streaming)
        self.ollama_worker.error.connect(self.handle_ollama_error)
        self.ollama_thread.started.connect(self.ollama_worker.run)
        
        self.ollama_thread.start()

    def append_to_response(self, chunk):
        if self.current_response_bubble:
            current_text = self.current_response_bubble.label.text()
            if "<i>Assistant is typing...</i>" in current_text:
                current_text = ""
            
            self.current_response_bubble.set_text(current_text + chunk)
            self.chat_history_list.scrollToBottom()

    def finish_streaming(self):
        self.send_btn.setEnabled(True)
        if self.ollama_thread is not None:
            self.ollama_thread.quit()
            self.ollama_thread.wait()
            self.ollama_thread = None

    def handle_ollama_error(self, error_msg):
        if self.current_response_bubble:
            self.current_response_bubble.set_text(f"Error from Ollama: {error_msg}")
        self.finish_streaming()


    def _rule_based_answer(self, q, data):
        soil = data.get("Soil_Health", {})
        weather = data.get("Weather", {})
        crop = data.get("Crop_Health", {})

        if "moist" in q or "water" in q or "irrig" in q:
            m = soil.get("Moisture")
            if m is None: return "No moisture reading available."
            if m < 30: return f"Moisture is {m:.1f}%. Critically low — irrigate immediately."
            if m < 45: return f"Moisture is {m:.1f}%. Below optimal, schedule irrigation soon."
            return f"Moisture is {m:.1f}%. Currently adequate."

        if "ph" in q:
            p = soil.get("pH")
            if p is None: return "No pH reading available."
            if p < 5.5 or p > 8.0: return f"pH is {p:.2f}. Outside optimal range — consider soil amendments."
            return f"pH is {p:.2f}. Within good range."

        if "ndvi" in q or "health" in q or "stress" in q:
            n = crop.get("NDVI")
            if n is None: return "No NDVI data available."
            if n < 0.5: return f"NDVI {n:.2f} suggests possible crop stress — inspect for pests/disease or irrigation issues."
            return f"NDVI {n:.2f} looks healthy."

        if "fert" in q or "nitrogen" in q or "n level" in q:
            n = soil.get("Nitrogen (N)")
            if n is None: return "No nitrogen reading available."
            if n < 60: return f"Nitrogen {n:.1f} ppm is low — consider nitrogen fertilizer."
            return f"Nitrogen {n:.1f} ppm is adequate."

        summary = [f"Moisture: {soil.get('Moisture', 'N/A'):.1f}%", f"pH: {soil.get('pH', 'N/A'):.2f}", f"NDVI: {crop.get('NDVI', 'N/A'):.2f}", f"Temp: {weather.get('Temperature', 'N/A'):.1f}°C"]
        return "Snapshot: " + ", ".join(summary)

# -------------------------
# Main window
# -------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Precision Agriculture - Advanced Dashboard")
        self.setGeometry(80, 60, 1300, 820)
        self.setStatusBar(QStatusBar(self))

        # services & threads
        self.data_manager = SharedDataManager(max_size=400)
        self.store = SQLiteStore("farm_data.db")
        self.data_thread = None
        self.anomaly_thread = None
        self.decision_thread = None
        self.last_anomaly = None
        self.notification_manager = NotificationManager(self)

        # UI
        main = QWidget()
        self.setCentralWidget(main)
        main_l = QHBoxLayout(main)

        nav = QListWidget()
        nav.addItems(["Home", "Simulator", "Dashboard", "Decision Support", "AI Chat"])
        nav.setMaximumWidth(180)

        self.pages = QStackedWidget()
        self.home = HomePage()
        self.sim = SimulatorPage()
        self.dashboard = DashboardPage(self.data_manager)
        self.decision = ManualDecisionSupportPage(self.data_manager)
        self.chat = AIChatPage(self.data_manager)

        for p in [self.home, self.sim, self.dashboard, self.decision, self.chat]:
            self.pages.addWidget(p)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(nav)
        splitter.addWidget(self.pages)
        main_l.addWidget(splitter)

        nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.sim.start_btn.clicked.connect(self.toggle_simulation)
        self.sim.request_outlier = self.inject_outlier

        self.ui_timer = QTimer()
        self.ui_timer.setInterval(1000)
        self.ui_timer.timeout.connect(self._refresh_ui)
        self.ui_timer.start()

    def toggle_simulation(self):
        btn = self.sim.start_btn
        if btn.text() == "Start Simulation":
            self.data_thread = DataGeneratorThread(self.sim.sensor_widgets, interval=1.0)
            self.data_thread.data_generated.connect(self.on_data_generated)
            self.data_thread.start()

            self.anomaly_thread = AnomalyDetectorThread(self.data_manager, retrain_every_seconds=60*5)
            self.anomaly_thread.anomaly_signal.connect(self.handle_anomaly)
            self.anomaly_thread.start()
            
            self.decision_thread = DecisionSupportThread(self.data_manager, self)
            self.decision_thread.recommendation_signal.connect(self.show_recommendation)
            self.decision_thread.start()

            btn.setText("Stop Simulation")
            self.statusBar().showMessage("Simulation and monitoring systems started.", 5000)
        else:
            if self.data_thread: self.data_thread.stop()
            if self.anomaly_thread: self.anomaly_thread.stop()
            if self.decision_thread: self.decision_thread.stop()
            self.data_thread = self.anomaly_thread = self.decision_thread = None
            btn.setText("Start Simulation")
            self.statusBar().showMessage("Simulation stopped.", 5000)
            
    def show_recommendation(self, title, message):
        severity_map = {"[CRITICAL]": "critical", "[WARN]": "warn", "[ALERT]": "critical"}
        severity = "info"
        for key, val in severity_map.items():
            if title.startswith(key):
                severity = val
                break
        self.notification_manager.show_notification(title, message, severity=severity)


    def on_data_generated(self, data_point, outlier_flags):
        try:
            self.data_manager.add_data_point(data_point)
            self.store.insert(int(data_point['timestamp']), data_point)
        except Exception as e:
            print("Insert error:", e)

        for category, sensors in outlier_flags.items():
            for name, is_out in sensors.items():
                v = data_point.get(category.replace(" ", "_"), {}).get(name)
                if v is not None:
                    self.sim.sensor_widgets[category][name].set_current_value(v, is_out)

        self.dashboard.update_ui_from_data()

    def inject_outlier(self, cat, sensor, count):
        if self.data_thread and self.data_thread.isRunning():
            self.data_thread.inject_outlier(cat, sensor, count)
            Toast(f"Injected {count} outliers to {sensor}", parent=self).show()

    def handle_anomaly(self, result):
        self.last_anomaly = result
        if result.get('is_global_anomaly'):
            Toast(f"Global anomaly! score={result.get('global_score',0):.3f}", parent=self).show()
        else:
            per = result.get('per_sensor', {})
            flagged = [k for k,v in per.items() if v.get('is_anomaly')]
            if flagged:
                Toast(f"Sensor anomalies: {', '.join(flagged[:3])}", parent=self).show()

    def _refresh_ui(self):
        self.dashboard.update_ui_from_data()

    def closeEvent(self, event):
        if self.data_thread: self.data_thread.stop()
        if self.anomaly_thread: self.anomaly_thread.stop()
        if self.decision_thread: self.decision_thread.stop()
        event.accept()
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'notification_manager'):
            self.notification_manager.update_positions()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
