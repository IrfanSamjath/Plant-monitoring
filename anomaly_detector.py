
# anomaly_detector.py
"""
Anomaly detection thread combining IsolationForest (global) and
per-sensor z-score checks (local). Emits both global anomaly score and
per-sensor flags for UI granularity.
"""
import os
import time
import joblib
import numpy as np
import pandas as pd
from PyQt5.QtCore import QThread, pyqtSignal
from sklearn.ensemble import IsolationForest

MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "iforest.joblib")

class AnomalyDetectorThread(QThread):
    """
    Signals:
      anomaly_signal -> dict with keys:
         'timestamp', 'global_score', 'is_global_anomaly' (0/1),
         'per_sensor' -> { "Soil_Health.pH": { 'zscore':.., 'is_anomaly':0/1 }, ... }
    """
    anomaly_signal = pyqtSignal(dict)

    def __init__(self, data_manager, retrain_every_seconds=60*10, model_path=MODEL_FILE):
        super().__init__()
        self.data_manager = data_manager
        self.retrain_every = retrain_every_seconds
        self.model_path = model_path
        self._running = True
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.model = None
        self.training_columns = None
        self.last_retrain = 0
        self.z_threshold = 3.0  # z-score threshold for per-sensor anomaly

        # try load existing model
        self._load_model()

    def _load_model(self):
        try:
            if os.path.exists(self.model_path):
                obj = joblib.load(self.model_path)
                # model saved may be tuple (model, columns)
                if isinstance(obj, dict) and 'model' in obj:
                    self.model = obj['model']
                    self.training_columns = obj.get('columns')
                else:
                    self.model = obj
                # print("Loaded anomaly model")
        except Exception as e:
            print("Failed loading model:", e)
            self.model = None

    def _save_model(self):
        try:
            joblib.dump({'model': self.model, 'columns': self.training_columns}, self.model_path)
            return True
        except Exception as e:
            print("Failed saving model:", e)
            return False

    def _build_training_df(self):
        all_data = self.data_manager.get_all_data()
        if not all_data or len(all_data) < 30:
            return None
        rows = []
        for d in all_data:
            row = {}
            for k, v in d.items():
                if k == 'timestamp': continue
                for sk, sv in v.items():
                    key = f"{k}.{sk}"
                    row[key] = sv
            rows.append(row)
        df = pd.DataFrame(rows).fillna(0)
        df = df.reindex(sorted(df.columns), axis=1).fillna(0)
        return df

    def _train_iforest(self):
        df = self._build_training_df()
        if df is None or len(df) < 30:
            return False
        model = IsolationForest(n_estimators=200, contamination='auto', random_state=42)
        model.fit(df.values)
        self.model = model
        self.training_columns = list(df.columns)
        self._save_model()
        return True

    def _compute_zscores(self, series):
        # series: pd.Series
        if series.std() == 0:
            return (series - series.mean()).apply(lambda x: 0.0)
        return (series - series.mean()) / series.std()

    def run(self):
        while self._running:
            try:
                now = time.time()
                if (now - self.last_retrain) > self.retrain_every:
                    trained = self._train_iforest()
                    if trained:
                        self.last_retrain = now

                latest = self.data_manager.get_latest_data()
                if latest:
                    # Flatten latest to vector according to training_columns if possible
                    flattened = {}
                    for k, v in latest.items():
                        if k == 'timestamp': continue
                        for sk, sv in v.items():
                            flattened[f"{k}.{sk}"] = sv

                    # prepare vector aligned with training columns
                    if self.training_columns:
                        vec = np.array([flattened.get(c, 0.0) for c in self.training_columns]).reshape(1, -1)
                    else:
                        # fallback: sorted keys
                        keys = sorted(flattened.keys())
                        vec = np.array([flattened[k] for k in keys]).reshape(1, -1)

                    global_score = 0.0
                    is_global_anomaly = 0
                    if self.model is not None:
                        try:
                            global_score = float(self.model.decision_function(vec)[0])
                            is_global_anomaly = int(self.model.predict(vec)[0] == -1)
                        except Exception:
                            global_score = 0.0
                            is_global_anomaly = 0

                    # compute per-sensor z-scores using in-memory window
                    per_sensor = {}
                    all_df = self._build_training_df()
                    if all_df is not None:
                        for col in sorted(all_df.columns):
                            s = all_df[col]
                            # zscore of latest value in that series
                            latest_val = flattened.get(col, 0.0)
                            z = (latest_val - s.mean()) / (s.std() if s.std() != 0 else 1.0)
                            per_sensor[col] = {'zscore': float(z), 'is_anomaly': int(abs(z) > self.z_threshold)}
                    else:
                        # fallback: use single-sample/no historical - mark none
                        for k, val in flattened.items():
                            per_sensor[k] = {'zscore': 0.0, 'is_anomaly': 0}

                    out = {
                        'timestamp': latest.get('timestamp'),
                        'global_score': global_score,
                        'is_global_anomaly': is_global_anomaly,
                        'per_sensor': per_sensor
                    }
                    self.anomaly_signal.emit(out)
                time.sleep(1.2)
            except Exception as e:
                print("AnomalyDetectorThread error:", e)
                time.sleep(2)

    def stop(self):
        self._running = False
        self.wait()
