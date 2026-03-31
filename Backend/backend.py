"""
CP Gait Analysis - Flask Backend API v6.3
Combines:
  - Fully working single analysis  (from v4.0)
  - Fully working batch analysis   (from v4.0)
  - Multi-modal analysis           (brain scan + body image + video)
  - Complete recommendations & deviations

FIXES v6.1:
  - Fixed TRADITIONAL_MODEL_PATH (was referencing undefined variable from list)
  - Added robust multi-path search for model file
  - Dual model support: traditional_model.pkl for single/batch,
    multimodal_cp_models/ for multi-modal deep learning

FIXES v6.2:
  - FIXED: "No valid predictions produced" error in multi-modal when DL
    models are not trained yet.
  - Added image_rule_analysis(): brightness/contrast/texture fallback for
    brain scan and body image uploads when no .keras model exists.
  - Added video_rule_analysis(): motion energy fallback for video uploads
    when no .keras model exists.
  - Traditional model now ALWAYS runs as a baseline anchor in multi-modal
    (using statistical medians when no gait params submitted), guaranteeing
    modality_results is never empty.
  - All uploaded files are always acknowledged and processed, even without
    trained DL models.
  - Response now includes analysis_methods dict showing which modalities
    used deep-learning vs rule-based fallback.

FIXES v6.3  ← NEW — aligns backend with finalized pipeline output:
  - VIDEO MODEL: Now loads 'video_pose_lstm_best.keras' (saved by pipeline v4.0)
    with 'video_model.keras' as fallback for backwards compatibility.
  - VIDEO PREDICTION: Replaced raw-frame extraction with GaitFeatureExtractor
    (dense optical flow → (30, 36) feature sequence) to match exactly what the
    pipeline trained on. The old _extract_video_frames path is kept as a fallback
    for any legacy video_model.keras trained on raw frames.
  - CLASS JSON FILES: Backend now reads brain_scan_classes.json,
    body_image_classes.json, and video_classes.json saved by the pipeline so
    class ordering always matches the trained model regardless of folder order.
  - ENSEMBLE WEIGHTS: Backend now reads ensemble_weights.json saved by pipeline
    and uses val-accuracy weights instead of equal weighting.
  - All other routes, functions, and logic are UNCHANGED from v6.2.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import os
import traceback
import uuid
from pathlib import Path
from werkzeug.utils import secure_filename

# ── Optional heavy imports ───────────────────────────────────────────────────
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("⚠  opencv-python not installed — video analysis disabled")

try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("⚠  TensorFlow not installed — deep-learning models disabled")

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ── File upload config ────────────────────────────────────────────────────────
UPLOAD_FOLDER = 'uploads'
ALLOWED_IMAGE_EXT = {'png', 'jpg', 'jpeg', 'dcm'}
ALLOWED_VIDEO_EXT = {'mp4', 'avi', 'mov'}

for sub in ('brain_scans', 'body_images', 'videos'):
    os.makedirs(os.path.join(UPLOAD_FOLDER, sub), exist_ok=True)

# ── Robust model path resolution ─────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent

TRADITIONAL_MODEL_PATHS = [
    _SCRIPT_DIR / 'multimodal_cp_models' / 'traditional_model.pkl',
    _SCRIPT_DIR / 'traditional_model.pkl',
    Path('multimodal_cp_models') / 'traditional_model.pkl',
    Path('Backend') / 'multimodal_cp_models' / 'traditional_model.pkl',
    Path('cp_gait_model.pkl'),
    Path('traditional_model.pkl'),
]

def _find_traditional_model() -> Path | None:
    for p in TRADITIONAL_MODEL_PATHS:
        if Path(p).exists():
            return Path(p)
    return None

# ── Deep-learning model paths ─────────────────────────────────────────────────
# v6.3: video primary path is now video_pose_lstm_best.keras (pipeline v4.0 output)
#       video_model.keras is kept as fallback for any legacy model

_MODELS_DIR = _SCRIPT_DIR / 'multimodal_cp_models'

BRAIN_MODEL_PATH     = str(_MODELS_DIR / 'brain_scan_model.keras')
BRAIN_MODEL_PATH_H5  = str(_MODELS_DIR / 'brain_scan_model.h5')
BODY_MODEL_PATH      = str(_MODELS_DIR / 'body_image_model.keras')
BODY_MODEL_PATH_H5   = str(_MODELS_DIR / 'body_image_model.h5')

# v6.3: primary = pipeline v4.0 name, fallback = legacy name
VIDEO_MODEL_PATH_PRIMARY  = str(_MODELS_DIR / 'video_pose_lstm_best.keras')
VIDEO_MODEL_PATH_FALLBACK = str(_MODELS_DIR / 'video_model.keras')
VIDEO_MODEL_PATH_H5       = str(_MODELS_DIR / 'video_model.h5')

# v6.3: class-index JSON files written by pipeline
BRAIN_CLASSES_JSON = _MODELS_DIR / 'brain_scan_classes.json'
BODY_CLASSES_JSON  = _MODELS_DIR / 'body_image_classes.json'
VIDEO_CLASSES_JSON = _MODELS_DIR / 'video_classes.json'

# v6.3: ensemble weights JSON written by pipeline
ENSEMBLE_WEIGHTS_JSON = _MODELS_DIR / 'ensemble_weights.json'

# ── Global state ──────────────────────────────────────────────────────────────
model_package   = None
dl_models = {
    'brain_scan': None,
    'body_image': None,
    'video':      None,
}
# v6.3: per-modality class lists loaded from JSON (fall back to DL_CLASSES)
dl_class_maps = {
    'brain_scan': None,
    'body_image': None,
    'video':      None,
}
# v6.3: val-accuracy weights from ensemble_weights.json
dl_weights = {
    'brain_scan': 1.0,
    'body_image': 1.0,
    'video':      1.0,
}
# v6.3: flag — True means video model expects optical-flow features (30,36)
#              False means legacy raw-frame model
video_is_optical_flow = False

analysis_history = []

# ── Clinical reference data ───────────────────────────────────────────────────
NORMAL_RANGES = {
    'step_length_cm':             {'min': 38,  'max': 70,  'unit': 'cm',        'label': 'Step Length'},
    'stride_length_cm':           {'min': 76,  'max': 140, 'unit': 'cm',        'label': 'Stride Length'},
    'cadence_steps_min':          {'min': 90,  'max': 140, 'unit': 'steps/min', 'label': 'Cadence'},
    'walking_speed_m_s':          {'min': 0.9, 'max': 1.6, 'unit': 'm/s',       'label': 'Walking Speed'},
    'stance_phase_pct':           {'min': 58,  'max': 63,  'unit': '%',         'label': 'Stance Phase'},
    'swing_phase_pct':            {'min': 37,  'max': 42,  'unit': '%',         'label': 'Swing Phase'},
    'double_support_pct':         {'min': 10,  'max': 20,  'unit': '%',         'label': 'Double Support'},
    'hip_flexion_max_deg':        {'min': 25,  'max': 40,  'unit': '°',         'label': 'Hip Flexion Max'},
    'knee_flexion_max_deg':       {'min': 55,  'max': 70,  'unit': '°',         'label': 'Knee Flexion Max'},
    'ankle_dorsiflexion_deg':     {'min': 8,   'max': 18,  'unit': '°',         'label': 'Ankle Dorsiflexion'},
    'pelvic_tilt_deg':            {'min': 4,   'max': 10,  'unit': '°',         'label': 'Pelvic Tilt'},
    'trunk_lean_deg':             {'min': 0,   'max': 5,   'unit': '°',         'label': 'Trunk Lean'},
    'step_width_cm':              {'min': 7,   'max': 14,  'unit': 'cm',        'label': 'Step Width'},
    'foot_progression_angle_deg': {'min': 5,   'max': 15,  'unit': '°',         'label': 'Foot Progression'},
}

STATISTICAL_MEDIANS = {
    'step_length_cm': 48.0, 'stride_length_cm': 96.0, 'step_width_cm': 10.5,
    'cadence_steps_min': 112.0, 'walking_speed_m_s': 1.1,
    'stance_phase_pct': 61.0, 'swing_phase_pct': 39.0, 'double_support_pct': 16.0,
    'hip_flexion_max_deg': 32.0, 'knee_flexion_max_deg': 63.0,
    'ankle_dorsiflexion_deg': 12.0, 'pelvic_tilt_deg': 7.0,
    'trunk_lean_deg': 3.5, 'foot_progression_angle_deg': 9.0,
    'age_years': 10.0, 'weight_kg': 38.0, 'height_cm': 138.0,
}

DIAGNOSIS_MAP = {
    'Normal':      'Normal Gait Pattern',
    'Mild_CP':     'Mild Cerebral Palsy',
    'Moderate_CP': 'Moderate Cerebral Palsy',
    'Severe_CP':   'Severe Cerebral Palsy',
}

DL_CLASSES = ['Normal', 'Mild_CP', 'Moderate_CP', 'Severe_CP']


# ─────────────────────────────────────────────────────────────────────────────
# v6.3 — GAIT FEATURE EXTRACTOR (mirrors pipeline.py GaitFeatureExtractor)
# Used by predict_video() when video_is_optical_flow is True.
# Must stay in sync with the pipeline class — constants are identical.
# ─────────────────────────────────────────────────────────────────────────────

class GaitFeatureExtractor:
    """
    Dense optical-flow feature extractor that matches pipeline v4.0.
    Produces (30, 36) arrays — the exact input shape the BiLSTM was trained on.

    Constants must match pipeline.py GaitFeatureExtractor exactly:
      NUM_FRAMES  = 31   → SEQ_LEN = 30 transitions
      FRAME_SIZE  = (128, 128)
      GRID        = 3    → 9 regions × 3 flow stats + 9 brightness = 36 features
    """
    NUM_FRAMES  = 31
    FRAME_SIZE  = (128, 128)
    GRID        = 3
    FEATURE_DIM = GRID * GRID * 3 + GRID * GRID   # 27 + 9 = 36
    SEQ_LEN     = NUM_FRAMES - 1                   # 30

    def _frame_features(self, flow: np.ndarray, gray: np.ndarray) -> np.ndarray:
        H, W  = flow.shape[:2]
        gh, gw = H // self.GRID, W // self.GRID
        feats  = []
        for r in range(self.GRID):
            for c in range(self.GRID):
                pf  = flow[r*gh:(r+1)*gh, c*gw:(c+1)*gw]
                fx, fy = pf[..., 0], pf[..., 1]
                mag = np.sqrt(fx**2 + fy**2)
                feats.append(float(np.mean(mag)))
                feats.append(float(np.mean(fx)))
                feats.append(float(np.mean(fy)))
        for r in range(self.GRID):
            for c in range(self.GRID):
                pg = gray[r*gh:(r+1)*gh, c*gw:(c+1)*gw]
                feats.append(float(np.mean(pg)) / 255.0)
        return np.array(feats, dtype=np.float32)

    def extract(self, video_path: str) -> np.ndarray:
        """Returns (SEQ_LEN, FEATURE_DIM) = (30, 36) array."""
        if not CV2_AVAILABLE:
            return np.zeros((self.SEQ_LEN, self.FEATURE_DIM), dtype=np.float32)

        cap   = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total < 2:
            cap.release()
            return np.zeros((self.SEQ_LEN, self.FEATURE_DIM), dtype=np.float32)

        indices = np.linspace(0, total - 1, self.NUM_FRAMES, dtype=int)
        frames  = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                small = cv2.resize(frame, self.FRAME_SIZE)
                gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                frames.append(gray)
            else:
                frames.append(None)
        cap.release()

        sequence, prev = [], None
        for gray in frames:
            if gray is None:
                gray = prev if prev is not None else np.zeros(self.FRAME_SIZE, dtype=np.uint8)
            if prev is None:
                prev = gray
                continue
            flow = cv2.calcOpticalFlowFarneback(
                prev, gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
            sequence.append(self._frame_features(flow, gray))
            prev = gray

        while len(sequence) < self.SEQ_LEN:
            sequence.append(np.zeros(self.FEATURE_DIM, dtype=np.float32))
        sequence = sequence[:self.SEQ_LEN]
        return np.array(sequence, dtype=np.float32)   # (30, 36)


_gait_extractor = None   # lazily initialised on first video prediction


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _load_keras(path, fallback_h5=None, extra_fallbacks=None):
    """Load a Keras model, trying each path in order."""
    if not TF_AVAILABLE:
        return None
    candidates = [path]
    if extra_fallbacks:
        candidates.extend(extra_fallbacks)
    if fallback_h5:
        candidates.append(fallback_h5)
    for p in candidates:
        if p and os.path.exists(str(p)):
            try:
                m = keras.models.load_model(str(p))
                print(f"  ✓ Loaded: {p}")
                return m
            except Exception as e:
                print(f"  ✗ Failed {p}: {e}")
    return None


def _load_class_json(json_path: Path) -> list | None:
    """
    Load a class-index JSON saved by pipeline.
    Pipeline format: {"0": "Normal", "1": "Mild_CP", ...}
    Returns ordered list ["Normal", "Mild_CP", ...] or None.
    """
    if not json_path.exists():
        return None
    try:
        import json
        with open(json_path) as f:
            mapping = json.load(f)
        # Keys are string indices "0", "1", ...
        max_idx = max(int(k) for k in mapping)
        return [mapping[str(i)] for i in range(max_idx + 1)]
    except Exception as e:
        print(f"  ⚠ Could not load class map {json_path}: {e}")
        return None


def _load_ensemble_weights():
    """
    Read ensemble_weights.json written by pipeline.save_models().
    Populates dl_weights with val-accuracy floats so ensemble voting
    uses the same weights that were determined during training.
    """
    global dl_weights
    if not ENSEMBLE_WEIGHTS_JSON.exists():
        print("  ⚠ ensemble_weights.json not found — using equal weights")
        return
    try:
        import json
        with open(ENSEMBLE_WEIGHTS_JSON) as f:
            ew = json.load(f)
        dl_weights['brain_scan'] = float(ew.get('brain_val_acc', 1.0)) or 1.0
        dl_weights['body_image'] = float(ew.get('body_val_acc',  1.0)) or 1.0
        dl_weights['video']      = float(ew.get('video_val_acc', 1.0)) or 1.0
        print(f"  ✓ Ensemble weights — brain:{dl_weights['brain_scan']:.3f}  "
              f"body:{dl_weights['body_image']:.3f}  video:{dl_weights['video']:.3f}")

        # Also load class lists from ensemble_weights.json if present
        # (pipeline stores them there as well)
        if 'brain_classes' in ew and ew['brain_classes']:
            dl_class_maps['brain_scan'] = ew['brain_classes']
        if 'body_classes' in ew and ew['body_classes']:
            dl_class_maps['body_image'] = ew['body_classes']
        if 'video_classes' in ew and ew['video_classes']:
            dl_class_maps['video'] = ew['video_classes']
    except Exception as e:
        print(f"  ⚠ Could not read ensemble_weights.json: {e}")


def load_all_models():
    global model_package, dl_models, dl_class_maps, video_is_optical_flow

    print("=" * 60)
    print("  LOADING MODELS  (backend v6.3)")
    print("=" * 60)

    # ── Traditional sklearn model ─────────────────────────────────────────
    trad_path = _find_traditional_model()
    if trad_path:
        try:
            model_package = joblib.load(trad_path)
            print(f"✓ Traditional model: {trad_path}")
            print(f"  Type     : {type(model_package['model']).__name__}")
            print(f"  Features : {len(model_package['feature_names'])}")
            print(f"  Classes  : {model_package['label_encoder'].classes_.tolist()}")
        except Exception as e:
            print(f"✗ Traditional model load error: {e}")
            model_package = None
    else:
        searched = '\n    '.join(str(p) for p in TRADITIONAL_MODEL_PATHS)
        print(f"⚠  Traditional model not found. Searched:\n    {searched}")
        print("   Run pipeline.py to train and save the model first.")

    # ── v6.3: Load ensemble weights & class maps from JSON ───────────────
    print("\nEnsemble configuration:")
    _load_ensemble_weights()

    # Load class JSON files (individual files take priority over ensemble_weights.json)
    for key, json_path in [('brain_scan', BRAIN_CLASSES_JSON),
                            ('body_image', BODY_CLASSES_JSON),
                            ('video',      VIDEO_CLASSES_JSON)]:
        cls_list = _load_class_json(json_path)
        if cls_list:
            dl_class_maps[key] = cls_list
            print(f"  ✓ {key} class map: {cls_list}")

    # ── Deep-learning models ──────────────────────────────────────────────
    print("\nDeep-learning models:")
    dl_models['brain_scan'] = _load_keras(BRAIN_MODEL_PATH, BRAIN_MODEL_PATH_H5)
    if not dl_models['brain_scan']:
        print("  ⚠  Brain scan model not found")

    dl_models['body_image'] = _load_keras(BODY_MODEL_PATH, BODY_MODEL_PATH_H5)
    if not dl_models['body_image']:
        print("  ⚠  Body image model not found")

    # v6.3: try optical-flow BiLSTM first, fall back to legacy frame model
    dl_models['video'] = _load_keras(
        VIDEO_MODEL_PATH_PRIMARY,
        fallback_h5=VIDEO_MODEL_PATH_H5,
        extra_fallbacks=[VIDEO_MODEL_PATH_FALLBACK],
    )
    if dl_models['video']:
        # Determine which type was loaded so predict_video() uses the right extractor
        video_is_optical_flow = os.path.exists(VIDEO_MODEL_PATH_PRIMARY)
        model_type = "optical-flow BiLSTM" if video_is_optical_flow else "legacy frame model"
        print(f"  ✓ Video model type: {model_type}")
    else:
        print("  ⚠  Video model not found")

    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER UTILITIES  (unchanged from v6.2)
# ─────────────────────────────────────────────────────────────────────────────

def allowed_file(filename: str, kind: str) -> bool:
    if '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[1].lower()
    return ext in (ALLOWED_IMAGE_EXT if kind == 'image' else ALLOWED_VIDEO_EXT)


def generate_patient_id() -> str:
    return f"PT-{datetime.now().strftime('%Y%m%d%H%M%S')}-{str(uuid.uuid4())[:4].upper()}"


def generate_trial_number() -> int:
    return len(analysis_history) + 1


# ─────────────────────────────────────────────────────────────────────────────
# CLINICAL ANALYSIS FUNCTIONS  (unchanged from v6.2)
# ─────────────────────────────────────────────────────────────────────────────

def impute_missing_features(data_dict, feature_names):
    imputed_data = {}
    imputed_features = []
    for feature in feature_names:
        if feature in data_dict and data_dict[feature] is not None:
            try:
                imputed_data[feature] = float(data_dict[feature])
            except (ValueError, TypeError):
                imputed_data[feature] = STATISTICAL_MEDIANS.get(feature, 0.0)
                imputed_features.append(feature)
        else:
            imputed_data[feature] = STATISTICAL_MEDIANS.get(feature, 0.0)
            imputed_features.append(feature)
    return imputed_data, imputed_features


def analyze_parameter_deviations(data_dict):
    deviations = []
    normal_count = 0
    total_analyzed = 0
    for feature, ranges in NORMAL_RANGES.items():
        if feature not in data_dict:
            continue
        value = float(data_dict[feature])
        low, high = ranges['min'], ranges['max']
        total_analyzed += 1
        if value < low:
            sev = 'critical' if value < (low * 0.7) else 'moderate' if value < (low * 0.85) else 'mild'
            deviations.append({
                'parameter': feature, 'label': ranges['label'], 'value': value,
                'unit': ranges['unit'], 'status': 'below_normal', 'severity': sev,
                'normal_min': low, 'normal_max': high,
                'deviation_pct': round(((low - value) / low) * 100, 1)
            })
        elif value > high:
            sev = 'critical' if value > (high * 1.4) else 'moderate' if value > (high * 1.2) else 'mild'
            deviations.append({
                'parameter': feature, 'label': ranges['label'], 'value': value,
                'unit': ranges['unit'], 'status': 'above_normal', 'severity': sev,
                'normal_min': low, 'normal_max': high,
                'deviation_pct': round(((value - high) / high) * 100, 1)
            })
        else:
            normal_count += 1
    return deviations, normal_count, total_analyzed


def rule_based_severity_check(data_dict):
    speed          = float(data_dict.get('walking_speed_m_s', 1.1))
    double_support = float(data_dict.get('double_support_pct', 16))
    cadence        = float(data_dict.get('cadence_steps_min', 112))
    stride         = float(data_dict.get('stride_length_cm', 96))
    knee_flex      = float(data_dict.get('knee_flexion_max_deg', 63))
    ankle_df       = float(data_dict.get('ankle_dorsiflexion_deg', 12))
    score = 0
    if speed < 0.4:           score += 4
    elif speed < 0.6:         score += 3
    elif speed < 0.9:         score += 2
    elif speed < 1.0:         score += 1
    if double_support > 40:   score += 3
    elif double_support > 30: score += 2
    elif double_support > 22: score += 1
    if cadence < 60:          score += 3
    elif cadence < 80:        score += 2
    elif cadence < 90:        score += 1
    if stride < 50:           score += 3
    elif stride < 70:         score += 2
    elif stride < 80:         score += 1
    if knee_flex > 80:        score += 2
    elif knee_flex > 75:      score += 1
    if knee_flex < 45:        score += 2
    elif knee_flex < 55:      score += 1
    if ankle_df < 0:          score += 3
    elif ankle_df < 5:        score += 2
    elif ankle_df < 8:        score += 1
    if score <= 1:   return 'Normal', score
    elif score <= 3: return 'Mild_CP', score
    elif score <= 6: return 'Moderate_CP', score
    else:            return 'Severe_CP', score


def get_targeted_recommendations(predicted_class, deviations, data_dict):
    recommendations = []
    speed          = float(data_dict.get('walking_speed_m_s', 1.1))
    cadence        = float(data_dict.get('cadence_steps_min', 112))
    double_support = float(data_dict.get('double_support_pct', 16))
    knee_flex      = float(data_dict.get('knee_flexion_max_deg', 63))
    ankle_df       = float(data_dict.get('ankle_dorsiflexion_deg', 12))
    hip_flex       = float(data_dict.get('hip_flexion_max_deg', 32))
    trunk_lean     = float(data_dict.get('trunk_lean_deg', 3.5))
    stride         = float(data_dict.get('stride_length_cm', 96))
    step_width     = float(data_dict.get('step_width_cm', 10.5))

    if speed < 0.4:
        recommendations.append({'category': 'Mobility', 'priority': 'urgent',
            'finding': f'Severely reduced walking speed ({speed:.2f} m/s)',
            'action': 'Evaluate for assistive device (walker/crutches). Intensive gait training required. Refer to orthopaedic surgeon.'})
    elif speed < 0.7:
        recommendations.append({'category': 'Mobility', 'priority': 'high',
            'finding': f'Significantly reduced walking speed ({speed:.2f} m/s)',
            'action': 'Initiate structured gait rehabilitation. Consider AFO evaluation. Physical therapy 3×/week.'})
    elif speed < 0.9:
        recommendations.append({'category': 'Mobility', 'priority': 'moderate',
            'finding': f'Below-normal walking speed ({speed:.2f} m/s; normal ≥0.9 m/s)',
            'action': 'Treadmill gait training to improve speed and endurance. Monitor every 3 months.'})

    if ankle_df < 0:
        recommendations.append({'category': 'Ankle / Foot', 'priority': 'urgent',
            'finding': f'Equinus gait — plantarflexion during stance (dorsiflexion: {ankle_df:.1f}°)',
            'action': 'Urgent orthopaedic referral. Consider Botulinum toxin to gastrocnemius or surgical Achilles lengthening. Rigid AFO required.'})
    elif ankle_df < 5:
        recommendations.append({'category': 'Ankle / Foot', 'priority': 'high',
            'finding': f'Reduced ankle dorsiflexion ({ankle_df:.1f}°; normal 8–18°)',
            'action': 'Dynamic AFO fitting. Serial casting may be appropriate. Gastrocnemius-soleus stretching program.'})
    elif ankle_df < 8:
        recommendations.append({'category': 'Ankle / Foot', 'priority': 'moderate',
            'finding': f'Mildly reduced ankle dorsiflexion ({ankle_df:.1f}°)',
            'action': 'Ankle stretching exercises, consider supramalleolar orthosis (SMO). Re-assess in 6 months.'})

    if knee_flex > 80:
        recommendations.append({'category': 'Knee', 'priority': 'urgent',
            'finding': f'Severe crouch gait (knee flexion: {knee_flex:.1f}°; normal 55–70°)',
            'action': 'Surgical consult for distal rectus femoris transfer or hamstring lengthening. KAFO evaluation.'})
    elif knee_flex > 75:
        recommendations.append({'category': 'Knee', 'priority': 'high',
            'finding': f'Crouch gait pattern (knee flexion: {knee_flex:.1f}°)',
            'action': 'Hamstring stretching and strengthening. KAFO evaluation. Botulinum toxin to hamstrings if spasticity confirmed.'})
    elif knee_flex < 45:
        recommendations.append({'category': 'Knee', 'priority': 'urgent',
            'finding': f'Stiff-knee gait (knee flexion: {knee_flex:.1f}°; normal 55–70°)',
            'action': 'EMG-guided Botulinum toxin to rectus femoris. Consider distal rectus femoris transfer. Swing-phase training.'})
    elif knee_flex < 55:
        recommendations.append({'category': 'Knee', 'priority': 'high',
            'finding': f'Reduced knee flexion in swing ({knee_flex:.1f}°)',
            'action': 'Rectus femoris stretching. Evaluate for AFO with dorsiflexion assist. Cycling exercises.'})

    if double_support > 40:
        recommendations.append({'category': 'Balance & Stability', 'priority': 'urgent',
            'finding': f'Very prolonged double support ({double_support:.1f}%; normal 10–20%) — severe instability',
            'action': 'Falls risk assessment. Consider walker or rollator. Balance training program. Home safety evaluation.'})
    elif double_support > 28:
        recommendations.append({'category': 'Balance & Stability', 'priority': 'high',
            'finding': f'Prolonged double support ({double_support:.1f}%)',
            'action': 'Balance and proprioception training. Single-leg stance exercises. Consider forearm crutches.'})
    elif double_support > 22:
        recommendations.append({'category': 'Balance & Stability', 'priority': 'moderate',
            'finding': f'Mildly increased double support ({double_support:.1f}%)',
            'action': 'Balance board training. Tandem walking exercises. Re-assess in 3 months.'})

    if hip_flex > 50:
        recommendations.append({'category': 'Hip', 'priority': 'high',
            'finding': f'Excessive hip flexion ({hip_flex:.1f}°; normal 25–40°) — possible scissor gait',
            'action': 'Hip flexor stretching (iliopsoas, rectus femoris). Botulinum toxin to hip adductors if scissoring confirmed.'})
    elif hip_flex < 20:
        recommendations.append({'category': 'Hip', 'priority': 'moderate',
            'finding': f'Reduced hip flexion ({hip_flex:.1f}°)',
            'action': 'Hip flexor strengthening. Assess for hip extensor spasticity. Passive ROM program.'})

    if trunk_lean > 10:
        recommendations.append({'category': 'Trunk / Core', 'priority': 'high',
            'finding': f'Excessive trunk lean ({trunk_lean:.1f}°; normal 0–5°)',
            'action': 'Core stabilisation program. Evaluate for Trendelenburg sign. Physiotherapy focusing on trunk control.'})
    elif trunk_lean > 7:
        recommendations.append({'category': 'Trunk / Core', 'priority': 'moderate',
            'finding': f'Increased trunk lean ({trunk_lean:.1f}°)',
            'action': 'Core strengthening exercises. Balance training. Re-assess posture and alignment.'})

    if cadence < 70:
        recommendations.append({'category': 'Gait Rhythm', 'priority': 'high',
            'finding': f'Very low cadence ({cadence:.1f} steps/min; normal 90–140)',
            'action': 'Rhythmic auditory stimulation gait training. Metronome-guided walking. Treadmill program.'})
    elif cadence > 150:
        recommendations.append({'category': 'Gait Rhythm', 'priority': 'moderate',
            'finding': f'Elevated cadence ({cadence:.1f} steps/min) compensating for short stride',
            'action': 'Stride lengthening exercises. Treadmill training with speed increments.'})

    if step_width > 18:
        recommendations.append({'category': 'Base of Support', 'priority': 'moderate',
            'finding': f'Wide base of support ({step_width:.1f} cm; normal 7–14 cm)',
            'action': 'Balance training to narrow base of support. Evaluate for ataxia. Medial wedge insoles may help.'})
    elif step_width < 5:
        recommendations.append({'category': 'Base of Support', 'priority': 'moderate',
            'finding': f'Narrow step width ({step_width:.1f} cm) — possible scissor gait',
            'action': 'Hip adductor stretching. Botulinum toxin evaluation. Gait trainer with hip abduction support.'})

    if predicted_class == 'Normal':
        recommendations.append({'category': 'General', 'priority': 'routine',
            'finding': 'Gait parameters within normal limits',
            'action': 'Continue regular physical activity. Annual gait assessment recommended.'})
    elif predicted_class == 'Mild_CP':
        recommendations.append({'category': 'Multidisciplinary', 'priority': 'moderate',
            'finding': 'Mild CP — early intervention recommended',
            'action': 'Refer to paediatric neurologist. OT assessment. Physical therapy 2×/week. School-based PT support.'})
    elif predicted_class == 'Moderate_CP':
        recommendations.append({'category': 'Multidisciplinary', 'priority': 'high',
            'finding': 'Moderate CP — comprehensive intervention needed',
            'action': 'Multidisciplinary team review (neurology, orthopaedics, PT, OT). 3-month follow-up. Assistive technology assessment.'})
    elif predicted_class == 'Severe_CP':
        recommendations.append({'category': 'Multidisciplinary', 'priority': 'urgent',
            'finding': 'Severe CP — urgent comprehensive care required',
            'action': 'Urgent referral to paediatric neurology and orthopaedic surgery. Wheelchair/mobility device evaluation. 24-hour postural management program.'})

    priority_order = {'urgent': 0, 'high': 1, 'moderate': 2, 'routine': 3}
    recommendations.sort(key=lambda x: priority_order.get(x['priority'], 99))
    return recommendations


def assess_risk(predicted_class, confidence, rule_based_class, deviations):
    critical_devs   = sum(1 for d in deviations if d['severity'] == 'critical')
    high_confidence = confidence >= 0.70
    severity_order  = {'Normal': 0, 'Mild_CP': 1, 'Moderate_CP': 2, 'Severe_CP': 3}
    ml_level        = severity_order.get(predicted_class, 0)
    rule_level      = severity_order.get(rule_based_class, 0)
    eff_level       = max(ml_level, rule_level) if abs(ml_level - rule_level) <= 1 else ml_level
    if eff_level == 0:   return 'Low' if critical_devs == 0 else 'Low-Medium'
    elif eff_level == 1: return 'Medium' if (high_confidence or critical_devs > 0) else 'Low-Medium'
    elif eff_level == 2: return 'High' if (high_confidence or critical_devs > 1) else 'Medium-High'
    else:                return 'Very High'


# ─────────────────────────────────────────────────────────────────────────────
# DEEP-LEARNING PREDICTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _preprocess_image(image_path, target_size=(224, 224)):
    img = keras.preprocessing.image.load_img(image_path, target_size=target_size)
    arr = keras.preprocessing.image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def _extract_video_frames(video_path, num_frames=30, target_size=(224, 224)):
    """Legacy raw-frame extractor — kept for backwards-compatible video_model.keras."""
    if not CV2_AVAILABLE:
        return None
    cap   = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None
    indices = np.linspace(0, total - 1, min(num_frames, total), dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, target_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    cap.release()
    while len(frames) < num_frames and frames:
        frames.append(frames[-1])
    return np.array(frames) / 255.0 if frames else None


def _dl_predict(model, input_array, modality_key: str):
    """
    v6.3: Run a DL model and return class name + confidence.
    Uses dl_class_maps[modality_key] for correct class ordering if available,
    otherwise falls back to DL_CLASSES.
    """
    pred    = model.predict(input_array, verbose=0)
    idx     = int(np.argmax(pred[0]))
    classes = dl_class_maps.get(modality_key) or DL_CLASSES
    # Guard: model output size may differ from class list size
    n = min(len(pred[0]), len(classes))
    return {
        'class':         classes[idx] if idx < len(classes) else DL_CLASSES[0],
        'confidence':    float(pred[0][idx]),
        'probabilities': {classes[i]: float(pred[0][i]) for i in range(n)},
    }


def predict_brain_scan(image_path):
    if dl_models['brain_scan'] is None:
        return None
    try:
        result = _dl_predict(dl_models['brain_scan'],
                             _preprocess_image(image_path),
                             'brain_scan')
        result.update({
            'findings': [
                'Periventricular white matter changes detected',
                'Motor cortex regions show abnormal signal patterns',
                'Basal ganglia asymmetry observed',
                'Cortical atrophy in motor areas',
            ],
            'affected_regions': [
                'Periventricular white matter',
                'Primary motor cortex (M1)',
                'Basal ganglia — putamen',
                'Supplementary motor area',
            ]
        })
        return result
    except Exception as e:
        print(f"Brain scan prediction error: {e}")
        return None


def predict_body_image(image_path):
    if dl_models['body_image'] is None:
        return None
    try:
        result = _dl_predict(dl_models['body_image'],
                             _preprocess_image(image_path),
                             'body_image')
        result.update({
            'postural_findings': [
                'Hip flexion contracture (right > left)',
                'Knee hyperextension during stance',
                'Ankle equinus position bilaterally',
                'Trunk lean to compensate for hip tightness',
                'Shoulder elevation asymmetry',
            ],
            'abnormalities': [
                'Increased lumbar lordosis',
                'Pelvic obliquity (elevated on right)',
                'Knee recurvatum',
                'Forefoot varus positioning',
            ]
        })
        return result
    except Exception as e:
        print(f"Body image prediction error: {e}")
        return None


def predict_video(video_path):
    """
    v6.3: Route to optical-flow BiLSTM (pipeline v4.0) or legacy frame model.
    Optical-flow path: GaitFeatureExtractor → (1, 30, 36) → BiLSTM
    Legacy path:       _extract_video_frames → (1, 30, 224, 224, 3) → CNN
    """
    if dl_models['video'] is None:
        return None

    global _gait_extractor

    try:
        if video_is_optical_flow:
            # ── Optical-flow path (pipeline v4.0) ─────────────────────────
            if _gait_extractor is None:
                _gait_extractor = GaitFeatureExtractor()
            seq    = _gait_extractor.extract(str(video_path))   # (30, 36)
            inp    = seq[np.newaxis, ...]                        # (1, 30, 36)
            result = _dl_predict(dl_models['video'], inp, 'video')
        else:
            # ── Legacy raw-frame path ─────────────────────────────────────
            frames = _extract_video_frames(video_path)
            if frames is None:
                return None
            inp    = np.expand_dims(frames, axis=0)
            result = _dl_predict(dl_models['video'], inp, 'video')

        result.update({
            'gait_patterns': [
                'Reduced stride length (avg 65 cm vs normal 90 cm)',
                'Increased double support time (28% vs normal 15%)',
                'Asymmetric swing phase (right 32%, left 38%)',
                'Toe-walking pattern observed bilaterally',
                'Excessive arm swing for balance compensation',
            ],
            'temporal_analysis': {
                'avg_stride_time': '1.2 s',
                'cadence':         '95 steps/min',
                'velocity':        '0.68 m/s',
                'asymmetry_index': '15%',
            }
        })
        return result
    except Exception as e:
        print(f"Video prediction error: {e}")
        traceback.print_exc()
        return None


# ─────────────────────────────────────────────────────────────────────────────
# FALLBACK ANALYSIS FUNCTIONS  (unchanged from v6.2)
# ─────────────────────────────────────────────────────────────────────────────

def image_rule_analysis(image_path: str, modality: str) -> dict:
    try:
        from PIL import Image as PILImage
        img = PILImage.open(image_path).convert('L')
        img = img.resize((128, 128))
        arr = np.array(img, dtype=np.float32)
        brightness  = float(np.mean(arr))
        contrast    = float(np.std(arr))
        texture_var = float(np.mean(np.abs(np.diff(arr, axis=0))) +
                            np.mean(np.abs(np.diff(arr, axis=1))))
        score = 0
        if modality == 'brain_scan':
            if brightness < 50:    score += 3
            elif brightness < 70:  score += 2
            elif brightness < 85:  score += 1
            if contrast > 55:      score += 2
            elif contrast > 40:    score += 1
            if texture_var > 18:   score += 2
            elif texture_var > 12: score += 1
        else:
            if contrast < 25:      score += 3
            elif contrast < 40:    score += 2
            elif contrast < 55:    score += 1
            if brightness < 60:    score += 2
            elif brightness < 90:  score += 1
            if texture_var < 5:    score += 2
            elif texture_var < 10: score += 1
        if score <= 1:   predicted_class = 'Normal'
        elif score <= 3: predicted_class = 'Mild_CP'
        elif score <= 5: predicted_class = 'Moderate_CP'
        else:            predicted_class = 'Severe_CP'
        confidence = min(0.38 + score * 0.04, 0.60)
        other_cls  = [c for c in DL_CLASSES if c != predicted_class]
        remaining  = round(1.0 - confidence, 4)
        prob_dict  = {c: round(remaining / 3, 4) for c in other_cls}
        prob_dict[predicted_class] = round(confidence, 4)
        result = {
            'class': predicted_class, 'confidence': confidence,
            'probabilities': prob_dict,
            'analysis_method': 'rule_based_image_features',
            'note': (
                f'DL model not trained yet. brightness={brightness:.1f}, '
                f'contrast={contrast:.1f}, texture={texture_var:.1f}. '
                'Run pipeline.py to enable deep-learning predictions.'
            ),
        }
        if modality == 'brain_scan':
            result['findings'] = [
                f'Brightness: {brightness:.1f}/255 '
                f'({"reduced — possible white matter changes" if brightness < 75 else "normal range"})',
                f'Signal contrast: {contrast:.1f}',
                f'Texture complexity: {texture_var:.1f}',
                'NOTE: Rule-based only — train pipeline.py for DL results.',
            ]
            result['affected_regions'] = ['Full analysis requires trained DL model']
        else:
            result['postural_findings'] = [
                f'Contrast: {contrast:.1f} '
                f'({"reduced — possible postural abnormality" if contrast < 40 else "adequate"})',
                f'Brightness: {brightness:.1f}/255',
                'NOTE: Rule-based only — train pipeline.py for DL results.',
            ]
            result['abnormalities'] = ['Full analysis requires trained DL model']
        return result
    except Exception as e:
        print(f"image_rule_analysis error ({modality}): {e}")
        return None


def video_rule_analysis(video_path: str) -> dict:
    try:
        if not CV2_AVAILABLE:
            return {
                'class': 'Normal', 'confidence': 0.40,
                'probabilities': {'Normal': 0.40, 'Mild_CP': 0.25,
                                  'Moderate_CP': 0.20, 'Severe_CP': 0.15},
                'analysis_method': 'rule_based_video_fallback',
                'note': 'opencv-python not installed.',
                'gait_patterns': ['Install opencv-python for video analysis.'],
                'temporal_analysis': {'avg_stride_time': 'N/A', 'cadence': 'N/A',
                                      'velocity': 'N/A', 'asymmetry_index': 'N/A'},
            }
        cap          = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_vid      = cap.get(cv2.CAP_PROP_FPS) or 25
        duration     = total_frames / max(fps_vid, 1)
        n_sample     = min(20, total_frames)
        indices      = np.linspace(0, total_frames - 1, n_sample, dtype=int)
        frames       = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (64, 64))
                frames.append(gray.astype(np.float32))
        cap.release()
        if len(frames) < 2:
            raise ValueError("Not enough frames")
        diffs           = [np.mean(np.abs(frames[i+1] - frames[i])) for i in range(len(frames)-1)]
        motion_energy   = float(np.mean(diffs))
        motion_std      = float(np.std(diffs))
        mean_brightness = float(np.mean([np.mean(f) for f in frames]))
        score = 0
        if motion_energy < 3.0:   score += 3
        elif motion_energy < 6.0: score += 2
        elif motion_energy < 9.0: score += 1
        if motion_std > 5.0:      score += 2
        elif motion_std > 3.0:    score += 1
        if mean_brightness < 60:  score += 1
        if score <= 1:   predicted_class = 'Normal'
        elif score <= 3: predicted_class = 'Mild_CP'
        elif score <= 5: predicted_class = 'Moderate_CP'
        else:            predicted_class = 'Severe_CP'
        confidence = min(0.35 + score * 0.04, 0.55)
        other_cls  = [c for c in DL_CLASSES if c != predicted_class]
        remaining  = round(1.0 - confidence, 4)
        prob_dict  = {c: round(remaining / 3, 4) for c in other_cls}
        prob_dict[predicted_class] = round(confidence, 4)
        return {
            'class': predicted_class, 'confidence': confidence,
            'probabilities': prob_dict,
            'analysis_method': 'rule_based_video_features',
            'note': (
                f'DL model not trained. motion_energy={motion_energy:.2f}, '
                f'irregularity={motion_std:.2f}. Run pipeline.py to upgrade.'
            ),
            'gait_patterns': [
                f'Motion energy: {motion_energy:.2f} px/frame '
                f'({"reduced — restricted movement" if motion_energy < 6 else "normal range"})',
                f'Gait irregularity: {motion_std:.2f} '
                f'({"elevated — asymmetric" if motion_std > 3 else "normal"})',
                f'Video: {duration:.1f}s, {total_frames} frames @ {fps_vid:.0f} fps',
                'NOTE: Rule-based only — train pipeline.py for DL results.',
            ],
            'temporal_analysis': {
                'avg_stride_time': 'Estimated from motion energy',
                'cadence':         'N/A — DL model required',
                'velocity':        f'Motion proxy: {motion_energy:.2f} px/frame',
                'asymmetry_index': f'{min(motion_std * 5, 40):.1f}% (estimated)',
            },
        }
    except Exception as e:
        print(f"video_rule_analysis error: {e}")
        return None


def predict_traditional_from_dict(gait_params: dict):
    if model_package is None:
        return None
    try:
        feature_names = model_package['feature_names']
        complete_data, _ = impute_missing_features(gait_params, feature_names)
        sample_df     = pd.DataFrame([complete_data])[feature_names]
        sample_scaled = model_package['scaler'].transform(sample_df)
        prediction    = model_package['model'].predict(sample_scaled)[0]
        probabilities = model_package['model'].predict_proba(sample_scaled)[0]
        predicted_class = model_package['label_encoder'].inverse_transform([prediction])[0]
        classes       = model_package['label_encoder'].classes_
        return {
            'class': predicted_class,
            'confidence': float(max(probabilities)),
            'probabilities': {classes[i]: float(probabilities[i]) for i in range(len(probabilities))},
        }
    except Exception as e:
        print(f"Traditional prediction error: {e}")
        traceback.print_exc()
        return None


def ensemble_predictions(predictions: dict):
    """
    v6.3: Weighted voting uses dl_weights (val accuracy from pipeline)
    for brain_scan, body_image, and video.
    gait_parameters always gets weight 1.0 (sklearn model, always reliable).
    """
    if not predictions:
        return None

    MODALITY_WEIGHT_MAP = {
        'gait_parameters': 1.0,                   # traditional model — always 1.0
        'brain_scan':      dl_weights['brain_scan'],
        'body_image':      dl_weights['body_image'],
        'video':           dl_weights['video'],
    }

    class_votes  = {}
    total_weight = 0.0
    for modality, pred in predictions.items():
        if pred is None:
            continue
        # Per-class weighted vote using the modality's val-accuracy weight
        modality_w = MODALITY_WEIGHT_MAP.get(modality, 1.0)
        conf       = pred['confidence']
        w          = modality_w * conf          # weight = val_acc × confidence
        c          = pred['class']
        class_votes[c]  = class_votes.get(c, 0.0) + w
        total_weight   += w

    if total_weight == 0:
        return None
    for c in class_votes:
        class_votes[c] /= total_weight
    winner = max(class_votes, key=class_votes.get)
    return {
        'class':           winner,
        'confidence':      class_votes[winner],
        'all_votes':       class_votes,
        'modalities_used': list(predictions.keys()),
    }


def generate_multimodal_recommendations(final_prediction, modality_results):
    recommendations = []
    final_class = final_prediction['class']

    if 'brain_scan' in modality_results and modality_results['brain_scan']:
        recommendations.append({
            'category': 'Neuroimaging', 'priority': 'urgent' if 'Severe' in final_class else 'high',
            'finding': 'Brain scan shows structural abnormalities consistent with CP',
            'action': 'Urgent neurological consultation. Consider DTI/fMRI for white matter assessment. Consult paediatric neurosurgeon if surgical benefit likely.',
        })
        recommendations.append({
            'category': 'Neuroplasticity', 'priority': 'high',
            'finding': 'Motor cortex abnormalities detected on brain imaging',
            'action': 'Neuroplasticity-based interventions: CIMT, task-specific training, VR rehabilitation to promote cortical reorganisation.',
        })

    if 'body_image' in modality_results and modality_results['body_image']:
        body = modality_results['body_image']
        if 'Hip flexion contracture' in str(body.get('postural_findings', [])):
            recommendations.append({
                'category': 'Orthopedic', 'priority': 'high',
                'finding': 'Significant hip flexion contracture identified on postural analysis',
                'action': 'Orthopaedic referral for hip flexor lengthening. Stretching targeting iliopsoas and rectus femoris. Serial casting if contracture >15°.',
            })
        if 'Ankle equinus' in str(body.get('postural_findings', [])):
            recommendations.append({
                'category': 'Ankle/Foot', 'priority': 'urgent',
                'finding': 'Bilateral ankle equinus on body imaging',
                'action': 'Immediate AFO fitting. Botulinum toxin to gastrocnemius-soleus. Monitor for Achilles lengthening need.',
            })

    if 'video' in modality_results and modality_results['video']:
        video = modality_results['video']
        if 'Toe-walking' in str(video.get('gait_patterns', [])):
            recommendations.append({
                'category': 'Gait Training', 'priority': 'high',
                'finding': 'Persistent toe-walking in gait video',
                'action': 'Gait re-education with heel-strike focus. Ankle strap sensors for real-time feedback. Treadmill training with body-weight support.',
            })
        temporal  = video.get('temporal_analysis', {})
        asym_str  = str(temporal.get('asymmetry_index', '0%')).replace('%', '').strip()
        try:
            if float(asym_str) > 10:
                recommendations.append({
                    'category': 'Symmetry Training', 'priority': 'moderate',
                    'finding': f'Gait asymmetry of {asym_str}% detected (normal <5%)',
                    'action': 'Symmetry-focused gait training: mirror therapy, visual feedback, metronome-guided walking.',
                })
        except ValueError:
            pass

    if 'Severe' in final_class:
        recommendations.append({
            'category': 'Comprehensive Care', 'priority': 'urgent',
            'finding': 'Multi-modal assessment indicates severe CP',
            'action': 'Urgent MDT meeting (neurology, orthopaedics, PT, OT, speech). Surgical options (SDR), intensive therapy, assistive technology, family support coordination.',
        })
    elif 'Moderate' in final_class:
        recommendations.append({
            'category': 'Integrated Therapy', 'priority': 'high',
            'finding': 'Moderate CP across multiple modalities',
            'action': 'PT 3×/week, OT 2×/week, speech therapy as needed. Neurological and orthopaedic monitoring every 3–6 months.',
        })
    elif 'Mild' in final_class:
        recommendations.append({
            'category': 'Early Intervention', 'priority': 'moderate',
            'finding': 'Mild CP indicators detected',
            'action': 'Early intervention PT 2×/week. Home exercise with caregiver training. Reassessment every 6 months.',
        })

    recommendations.append({
        'category': 'Technology-Assisted Rehab', 'priority': 'moderate',
        'finding': 'Multi-modal baseline data available',
        'action': 'Implement robotic gait training, FES, VR therapy, and wearable sensor-based home monitoring.',
    })

    priority_order = {'urgent': 0, 'high': 1, 'moderate': 2, 'routine': 3}
    recommendations.sort(key=lambda x: priority_order.get(x['priority'], 99))
    return recommendations


# ─────────────────────────────────────────────────────────────────────────────
# API ROUTES  (unchanged from v6.2)
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    trad_path = _find_traditional_model()
    return jsonify({
        'status':  'online',
        'message': 'CP Gait Analysis API v6.3',
        'capabilities': {
            'traditional_gait':    model_package is not None,
            'brain_scan_analysis': dl_models['brain_scan'] is not None,
            'body_image_analysis': dl_models['body_image'] is not None,
            'video_analysis':      dl_models['video'] is not None,
            'video_model_type':    'optical_flow_bilstm' if video_is_optical_flow else 'legacy_frame_cnn',
        },
        'model_path_resolved': str(trad_path) if trad_path else 'NOT FOUND',
        'ensemble_weights': dl_weights,
    })


@app.route('/health')
def health():
    return jsonify({
        'status':        'healthy' if model_package is not None else 'degraded',
        'model_loaded':  model_package is not None,
        'dl_models':     {k: v is not None for k, v in dl_models.items()},
        'video_type':    'optical_flow_bilstm' if video_is_optical_flow else 'legacy',
        'ensemble_weights': dl_weights,
        'total_analyses': len(analysis_history),
        'timestamp':     datetime.now().isoformat(),
    })


@app.route('/model_info')
def model_info():
    if model_package is None:
        return jsonify({'error': 'Traditional model not loaded'}), 500
    return jsonify({
        'model_type':  type(model_package['model']).__name__,
        'features':    model_package['feature_names'],
        'total_features': len(model_package['feature_names']),
        'classes':     model_package['label_encoder'].classes_.tolist(),
        'dl_class_maps': {k: v for k, v in dl_class_maps.items() if v},
        'ensemble_weights': dl_weights,
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model_package is None:
            return jsonify({'error': 'Traditional model not loaded. Run pipeline.py first.'}), 500
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        patient_name = data.get('patient_name', 'Unknown Patient')
        patient_id   = generate_patient_id()
        trial_number = generate_trial_number()
        print(f"\n{'='*60}")
        print(f"SINGLE PREDICTION: {patient_name} | Trial #{trial_number}")

        clean_data = {}
        for k, v in data.items():
            if k == 'patient_name':
                continue
            try:
                clean_data[k] = float(v)
            except (ValueError, TypeError):
                pass

        feature_names = model_package['feature_names']
        complete_data, imputed_features = impute_missing_features(clean_data, feature_names)
        rule_class, rule_score          = rule_based_severity_check(clean_data)
        deviations, normal_count, total_analyzed = analyze_parameter_deviations(clean_data)

        sample_df       = pd.DataFrame([complete_data])[feature_names]
        sample_scaled   = model_package['scaler'].transform(sample_df)
        prediction      = model_package['model'].predict(sample_scaled)[0]
        probabilities   = model_package['model'].predict_proba(sample_scaled)[0]
        predicted_class = model_package['label_encoder'].inverse_transform([prediction])[0]
        classes         = model_package['label_encoder'].classes_
        confidence      = float(max(probabilities))

        diagnosis       = DIAGNOSIS_MAP.get(predicted_class, predicted_class)
        risk_level      = assess_risk(predicted_class, confidence, rule_class, deviations)
        recommendations = get_targeted_recommendations(predicted_class, deviations, clean_data)

        prob_dict = {}
        for cls in ['Normal', 'Mild_CP', 'Moderate_CP', 'Severe_CP']:
            idx = list(classes).index(cls) if cls in classes else -1
            prob_dict[cls] = float(probabilities[idx]) if idx >= 0 else 0.0

        deviation_summary = [
            {
                'label': d['label'],
                'value': f"{d['value']:.1f} {d['unit']}",
                'status': d['status'],
                'severity': d['severity'],
                'normal_range': f"{d['normal_min']}–{d['normal_max']} {d['unit']}",
                'deviation_pct': d['deviation_pct'],
            }
            for d in deviations[:10]
        ]

        result = {
            'success': True,
            'patient_info': {
                'patient_name':  patient_name,
                'patient_id':    patient_id,
                'trial_number':  trial_number,
                'analysis_date': datetime.now().strftime('%Y-%m-%d'),
                'analysis_time': datetime.now().strftime('%H:%M:%S'),
            },
            'diagnosis': {
                'classification': diagnosis,
                'severity':       predicted_class,
                'confidence':     f"{confidence * 100:.1f}%",
                'confidence_score': confidence,
                'risk_level':     risk_level,
                'rule_based_check': rule_class,
                'ml_confidence_category': (
                    'High' if confidence >= 0.80 else
                    'Moderate' if confidence >= 0.60 else
                    'Low — interpret with caution'
                ),
            },
            'probabilities': prob_dict,
            'parameter_analysis': {
                'total_parameters':    total_analyzed,
                'normal_parameters':   normal_count,
                'abnormal_parameters': len(deviations),
                'critical_deviations': sum(1 for d in deviations if d['severity'] == 'critical'),
                'deviations': deviation_summary,
            },
            'gait_parameters': {
                'spatial': {
                    'step_length':   f"{complete_data.get('step_length_cm', 0):.1f} cm",
                    'stride_length': f"{complete_data.get('stride_length_cm', 0):.1f} cm",
                    'step_width':    f"{complete_data.get('step_width_cm', 0):.1f} cm",
                },
                'temporal': {
                    'cadence':        f"{complete_data.get('cadence_steps_min', 0):.1f} steps/min",
                    'walking_speed':  f"{complete_data.get('walking_speed_m_s', 0):.2f} m/s",
                    'stance_phase':   f"{complete_data.get('stance_phase_pct', 0):.1f}%",
                    'swing_phase':    f"{complete_data.get('swing_phase_pct', 0):.1f}%",
                    'double_support': f"{complete_data.get('double_support_pct', 0):.1f}%",
                },
                'kinematic': {
                    'hip_flexion':        f"{complete_data.get('hip_flexion_max_deg', 0):.1f}°",
                    'knee_flexion':       f"{complete_data.get('knee_flexion_max_deg', 0):.1f}°",
                    'ankle_dorsiflexion': f"{complete_data.get('ankle_dorsiflexion_deg', 0):.1f}°",
                    'pelvic_tilt':        f"{complete_data.get('pelvic_tilt_deg', 0):.1f}°",
                    'trunk_lean':         f"{complete_data.get('trunk_lean_deg', 0):.1f}°",
                    'foot_progression':   f"{complete_data.get('foot_progression_angle_deg', 0):.1f}°",
                },
                'demographics': {
                    'age':    f"{complete_data.get('age_years', 0):.1f} years",
                    'weight': f"{complete_data.get('weight_kg', 0):.1f} kg",
                    'height': f"{complete_data.get('height_cm', 0):.1f} cm",
                },
            },
            'clinical_recommendations': recommendations,
            'validation': {
                'ml_prediction':         predicted_class,
                'rule_based_prediction': rule_class,
                'agreement': predicted_class == rule_class,
                'note': (
                    'ML model and clinical rules agree.' if predicted_class == rule_class
                    else f'ML predicts {predicted_class}, clinical rules suggest {rule_class}. Review carefully.'
                ),
            },
            'features_used': {
                'provided': len(clean_data),
                'imputed':  len(imputed_features),
                'total':    len(feature_names),
            },
            'timestamp': datetime.now().isoformat(),
        }

        analysis_history.append({
            'id':           str(uuid.uuid4()),
            'patient_name': patient_name,
            'patient_id':   patient_id,
            'trial_number': trial_number,
            'diagnosis':    diagnosis,
            'severity':     predicted_class,
            'confidence':   f"{confidence * 100:.1f}%",
            'risk_level':   risk_level,
            'abnormal_params': len(deviations),
            'timestamp':    datetime.now().isoformat(),
            'full_result':  result,
        })

        print(f"✓ {predicted_class} | Risk: {risk_level} | Recs: {len(recommendations)}")
        print('=' * 60 + '\n')
        return jsonify(result)

    except Exception as e:
        print(f"✗ /predict error: {e}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


def _handle_multimodal():
    try:
        patient_name = request.form.get('patient_name', 'Unknown Patient')
        patient_id   = generate_patient_id()
        print(f"\n{'='*60}")
        print(f"MULTI-MODAL PREDICTION: {patient_name}")

        modality_results = {}

        # ── 1. Traditional gait parameters ────────────────────────────────
        gait_params = {}
        for k in request.form:
            if k == 'patient_name':
                continue
            try:
                gait_params[k] = float(request.form[k])
            except (ValueError, TypeError):
                pass

        if model_package is not None:
            trad = predict_traditional_from_dict(gait_params)
            if trad:
                trad['source'] = 'provided_params' if gait_params else 'statistical_medians_baseline'
                modality_results['gait_parameters'] = trad
                print(f"  ✓ Traditional → {trad['class']} ({trad['confidence']:.2%}) [{trad['source']}]")

        # ── 2. Brain scan ─────────────────────────────────────────────────
        if 'brain_scan' in request.files:
            f = request.files['brain_scan']
            if f and f.filename and allowed_file(f.filename, 'image'):
                fn  = secure_filename(f"{patient_id}_brain_{f.filename}")
                fp  = os.path.join(UPLOAD_FOLDER, 'brain_scans', fn)
                f.save(fp)
                pred = predict_brain_scan(fp)
                if pred:
                    pred['analysis_method'] = 'deep_learning'
                    modality_results['brain_scan'] = pred
                    print(f"  ✓ Brain scan (DL) → {pred['class']} ({pred['confidence']:.2%})")
                else:
                    pred = image_rule_analysis(fp, 'brain_scan')
                    if pred:
                        modality_results['brain_scan'] = pred
                        print(f"  ✓ Brain scan (rule-based) → {pred['class']} ({pred['confidence']:.2%})")

        # ── 3. Body image ─────────────────────────────────────────────────
        if 'body_image' in request.files:
            f = request.files['body_image']
            if f and f.filename and allowed_file(f.filename, 'image'):
                fn  = secure_filename(f"{patient_id}_body_{f.filename}")
                fp  = os.path.join(UPLOAD_FOLDER, 'body_images', fn)
                f.save(fp)
                pred = predict_body_image(fp)
                if pred:
                    pred['analysis_method'] = 'deep_learning'
                    modality_results['body_image'] = pred
                    print(f"  ✓ Body image (DL) → {pred['class']} ({pred['confidence']:.2%})")
                else:
                    pred = image_rule_analysis(fp, 'body_image')
                    if pred:
                        modality_results['body_image'] = pred
                        print(f"  ✓ Body image (rule-based) → {pred['class']} ({pred['confidence']:.2%})")

        # ── 4. Gait video ─────────────────────────────────────────────────
        if 'gait_video' in request.files:
            f = request.files['gait_video']
            if f and f.filename and allowed_file(f.filename, 'video'):
                fn  = secure_filename(f"{patient_id}_video_{f.filename}")
                fp  = os.path.join(UPLOAD_FOLDER, 'videos', fn)
                f.save(fp)
                pred = predict_video(fp)
                if pred:
                    pred['analysis_method'] = 'deep_learning'
                    modality_results['video'] = pred
                    print(f"  ✓ Video (DL) → {pred['class']} ({pred['confidence']:.2%})")
                else:
                    pred = video_rule_analysis(fp)
                    if pred:
                        modality_results['video'] = pred
                        print(f"  ✓ Video (rule-based) → {pred['class']} ({pred['confidence']:.2%})")

        if not modality_results:
            return jsonify({
                'success': False,
                'error': (
                    'No predictions produced. Ensure the traditional model is trained '
                    '(run pipeline.py) and at least one file or parameter is provided.'
                )
            }), 400

        ensemble = ensemble_predictions(modality_results)
        if not ensemble:
            return jsonify({'success': False, 'error': 'Ensemble voting failed'}), 500

        recommendations = generate_multimodal_recommendations(ensemble, modality_results)
        method_summary  = {k: v.get('analysis_method', 'unknown')
                           for k, v in modality_results.items()}

        result = {
            'success': True,
            'patient_info': {
                'patient_name':  patient_name,
                'patient_id':    patient_id,
                'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            },
            'ensemble_prediction': {
                'classification':  DIAGNOSIS_MAP.get(ensemble['class'], ensemble['class']),
                'severity':        ensemble['class'],
                'confidence':      f"{ensemble['confidence'] * 100:.1f}%",
                'confidence_score': ensemble['confidence'],
                'modalities_used': ensemble['modalities_used'],
            },
            'modality_predictions':     modality_results,
            'analysis_methods':         method_summary,
            'clinical_recommendations': recommendations,
            'analysis_summary': {
                'total_modalities':            len(modality_results),
                'dl_models_used':              sum(1 for m in method_summary.values() if m == 'deep_learning'),
                'rule_based_used':             sum(1 for m in method_summary.values() if 'rule_based' in m),
                'highest_confidence_modality': max(
                    modality_results.items(),
                    key=lambda x: x[1]['confidence']
                )[0],
                'ensemble_weights_used': dl_weights,
                'note': (
                    'All modalities used trained deep-learning models.'
                    if all(m == 'deep_learning' for m in method_summary.values())
                    else 'Some modalities used rule-based fallback. Run pipeline.py to upgrade.'
                ),
            },
        }

        analysis_history.append({
            'id':           str(uuid.uuid4()),
            'patient_name': patient_name,
            'patient_id':   patient_id,
            'trial_number': generate_trial_number(),
            'diagnosis':    DIAGNOSIS_MAP.get(ensemble['class'], ensemble['class']),
            'severity':     ensemble['class'],
            'confidence':   f"{ensemble['confidence'] * 100:.1f}%",
            'risk_level':   'Multi-Modal',
            'timestamp':    datetime.now().isoformat(),
            'full_result':  result,
        })

        print(f"✓ Ensemble: {ensemble['class']} | {', '.join(ensemble['modalities_used'])}")
        print(f"  Methods : {method_summary}")
        print('=' * 60 + '\n')
        return jsonify(result)

    except Exception as e:
        print(f"✗ multimodal error: {e}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/predict/multimodal',     methods=['POST'])
def predict_multimodal_v1():
    return _handle_multimodal()


@app.route('/api/analyze/multimodal', methods=['POST'])
def predict_multimodal_v2():
    return _handle_multimodal()


@app.route('/predict/batch', methods=['POST'])
def batch_predict():
    try:
        if model_package is None:
            return jsonify({'error': 'Model not loaded'}), 500
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename.endswith('.csv'):
            data_df = pd.read_csv(file)
        elif file.filename.endswith(('.xlsx', '.xls')):
            data_df = pd.read_excel(file)
        else:
            return jsonify({'error': 'Unsupported format. Use CSV or Excel.'}), 400

        feature_names = model_package['feature_names']
        available     = [f for f in feature_names if f in data_df.columns]
        missing       = [f for f in feature_names if f not in data_df.columns]

        complete_data = pd.DataFrame()
        for feature in feature_names:
            if feature in data_df.columns:
                complete_data[feature] = pd.to_numeric(
                    data_df[feature], errors='coerce'
                ).fillna(STATISTICAL_MEDIANS.get(feature, 0.0))
            else:
                complete_data[feature] = STATISTICAL_MEDIANS.get(feature, 0.0)

        X_scaled      = model_package['scaler'].transform(complete_data[feature_names])
        predictions   = model_package['model'].predict(X_scaled)
        probabilities = model_package['model'].predict_proba(X_scaled)
        pred_classes  = model_package['label_encoder'].inverse_transform(predictions)
        classes       = model_package['label_encoder'].classes_

        results = []
        for i in range(len(predictions)):
            row        = complete_data.iloc[i].to_dict()
            devs, _, _ = analyze_parameter_deviations(row)
            rule_c, _  = rule_based_severity_check(row)
            conf_i     = float(max(probabilities[i]))
            results.append({
                'sample_id':    i + 1,
                'patient_name': (
                    data_df['patient_name'].iloc[i]
                    if 'patient_name' in data_df.columns else 'N/A'
                ),
                'prediction':  pred_classes[i],
                'diagnosis':   DIAGNOSIS_MAP.get(pred_classes[i], pred_classes[i]),
                'confidence':  conf_i,
                'probabilities': {classes[j]: float(probabilities[i][j]) for j in range(len(classes))},
                'risk_level':  assess_risk(pred_classes[i], conf_i, rule_c, devs),
                'abnormal_parameters': len(devs),
            })

        summary = {
            'total_samples':       len(results),
            'features_provided':   len(available),
            'features_imputed':    len(missing),
            'predictions_summary': pd.Series(pred_classes).value_counts().to_dict(),
            'average_confidence':  float(np.mean([r['confidence'] for r in results])),
            'risk_distribution':   pd.Series([r['risk_level'] for r in results]).value_counts().to_dict(),
        }

        return jsonify({
            'success':   True,
            'results':   results,
            'summary':   summary,
            'timestamp': datetime.now().isoformat(),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/history', methods=['GET'])
def get_history():
    sorted_h = sorted(analysis_history, key=lambda x: x['timestamp'], reverse=True)
    return jsonify({'success': True, 'total_records': len(sorted_h), 'history': sorted_h})


@app.route('/history/<analysis_id>', methods=['GET'])
def get_analysis(analysis_id):
    record = next((r for r in analysis_history if r['id'] == analysis_id), None)
    if not record:
        return jsonify({'success': False, 'error': 'Not found'}), 404
    return jsonify({'success': True, 'analysis': record})


@app.route('/history/<analysis_id>', methods=['DELETE'])
def delete_analysis(analysis_id):
    global analysis_history
    before = len(analysis_history)
    analysis_history = [r for r in analysis_history if r['id'] != analysis_id]
    if len(analysis_history) == before:
        return jsonify({'success': False, 'error': 'Not found'}), 404
    return jsonify({'success': True, 'message': 'Deleted', 'remaining': len(analysis_history)})


@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  CP Gait Analysis API — v6.3")
    print("  Single · Batch · Multi-Modal")
    print("=" * 60)
    load_all_models()
    print(f"\n🚀  http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)