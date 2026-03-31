"""
Enhanced Cerebral Palsy Analysis - Multi-Modal ML Pipeline
Supports: Gait parameters + Brain scans + Body images + Video analysis

Project Structure Expected:
  CPGAITA/
    Backend/       <-- this file lives here
    Data/
      TrainingD.csv
    frontend/

FIXES v2.1:
  - save_models() now saves traditional_model.pkl to the SAME folder as
    this script (Backend/multimodal_cp_models/) so backend.py can always
    find it via _find_traditional_model() regardless of CWD.
  - Added confirmation print of the exact saved path.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)
import joblib
import warnings
import os
import sys
import urllib.request
import zipfile
import tarfile
from pathlib import Path

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PATH RESOLUTION  (works whether you run from Backend/ or from project root)
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).resolve().parent          # …/CPGAITA/Backend
PROJECT_DIR = SCRIPT_DIR.parent                         # …/CPGAITA
DATA_DIR    = PROJECT_DIR / "Data"                      # …/CPGAITA/Data
CSV_PATH    = DATA_DIR / "TrainingD.csv"                # …/CPGAITA/Data/TrainingD.csv

# Where downloaded medical-image datasets will live
DATASETS_DIR      = DATA_DIR / "medical_images"
BRAIN_SCAN_DIR    = DATASETS_DIR / "brain_scans"
BODY_IMAGE_DIR    = DATASETS_DIR / "body_images"
VIDEO_DIR         = DATASETS_DIR / "gait_videos"

# ── FIX v2.1: Model output dir is always relative to THIS script ─────────────
# This guarantees backend.py (which also uses __file__) can find the model.
MODEL_OUTPUT_DIR  = SCRIPT_DIR / "multimodal_cp_models"

# ─────────────────────────────────────────────────────────────────────────────
# PUBLICLY DOWNLOADABLE MEDICAL-IMAGE DATASETS
# ─────────────────────────────────────────────────────────────────────────────
# The links below point to open-access datasets you can freely download:
#
#  BRAIN SCANS
#   • Kaggle "Brain MRI Images for Brain Tumor Detection"
#     https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection
#     (requires Kaggle API key)  →  manual download → place in Data/medical_images/brain_scans/
#
#   • OASIS-1 structural MRI (Washington University / NITRC)
#     https://www.nitrc.org/projects/oasis_brains/
#
#  BODY / POSTURE IMAGES
#   • Leeds Sports Pose Dataset (University of Leeds, open access)
#     http://sam.johnson.io/research/lsp.html
#     Direct zip: http://sam.johnson.io/research/lsp_dataset.zip
#
#  GAIT VIDEOS
#   • CMU Graphics Lab Motion Capture (BVH / video clips)
#     http://mocap.cs.cmu.edu/
#   • HMDB51 gait/walking subset
#     https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/
#
# AUTOMATIC DOWNLOAD (Leeds Sports Pose – body images only):
#   run:  python pipeline.py --download-datasets
#
# For Kaggle datasets set env vars KAGGLE_USERNAME and KAGGLE_KEY first.
# ─────────────────────────────────────────────────────────────────────────────

LEEDS_POSE_URL = "http://sam.johnson.io/research/lsp_dataset_original.zip"


# ──────────────────────────────────────────────────────────────────────────────
# Optional heavy imports – only pulled in when needed
# ──────────────────────────────────────────────────────────────────────────────
def _import_tf():
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, models
        from tensorflow.keras.applications import ResNet50, EfficientNetB0
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        from tensorflow.keras.callbacks import (EarlyStopping,
                                                ReduceLROnPlateau,
                                                ModelCheckpoint)
        print(f"TensorFlow {tf.__version__} loaded.")
        print(f"GPU(s): {tf.config.list_physical_devices('GPU')}")
        return tf, keras, layers, models, ResNet50, EfficientNetB0, ImageDataGenerator, \
               EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    except ImportError:
        print("⚠  TensorFlow not installed. Deep-learning models unavailable.")
        print("   Install: pip install tensorflow")
        return (None,) * 10


# ──────────────────────────────────────────────────────────────────────────────
# DATASET DOWNLOADER
# ──────────────────────────────────────────────────────────────────────────────

def download_datasets():
    """
    Downloads freely available datasets for body-pose images.
    Brain scans and gait videos require manual registration – instructions
    are printed to the console.
    """
    print("\n" + "="*70)
    print("  DOWNLOADING PUBLIC MEDICAL / POSE DATASETS")
    print("="*70)

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    BRAIN_SCAN_DIR.mkdir(parents=True, exist_ok=True)
    BODY_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    # ── Body-pose images (Leeds Sports Pose) ──────────────────────────────
    lsp_zip = DATASETS_DIR / "lsp_dataset_original.zip"
    lsp_target = BODY_IMAGE_DIR / "lsp"

    if not lsp_target.exists():
        print(f"\n▶ Downloading Leeds Sports Pose Dataset …")
        print(f"  URL: {LEEDS_POSE_URL}")
        try:
            urllib.request.urlretrieve(LEEDS_POSE_URL, lsp_zip,
                reporthook=lambda b, bs, ts: print(
                    f"\r  {min(b*bs, ts)/(1024*1024):.1f} / {ts/(1024*1024):.1f} MB",
                    end="", flush=True))
            print()
            with zipfile.ZipFile(lsp_zip, 'r') as zf:
                zf.extractall(lsp_target)
            lsp_zip.unlink()
            print(f"  ✓ Leeds Pose images saved → {lsp_target}")

            # Organise into class subdirs so Keras flow_from_directory works
            _organise_lsp(lsp_target)
        except Exception as e:
            print(f"  ✗ Download failed: {e}")
            print(f"  → Download manually from {LEEDS_POSE_URL}")
            print(f"    and extract to {lsp_target}")
    else:
        print(f"  ✓ Leeds Pose dataset already present: {lsp_target}")

    # ── Brain scans – manual instructions ────────────────────────────────
    print("\n▶ Brain MRI scans – manual download required:")
    print("  1. Create a free Kaggle account → https://www.kaggle.com")
    print("  2. Go to: https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection")
    print("  3. Download 'brain_tumor_dataset.zip'")
    print(f"  4. Extract into: {BRAIN_SCAN_DIR}")
    print("     Structure should be:  brain_scans/yes/  and  brain_scans/no/")
    print("  OR use the Kaggle CLI:")
    print("    export KAGGLE_USERNAME=<you>  KAGGLE_KEY=<key>")
    print("    kaggle datasets download navoneel/brain-mri-images-for-brain-tumor-detection")
    print(f"    unzip brain-mri-images-*.zip -d {BRAIN_SCAN_DIR}")

    # ── Gait videos – manual instructions ────────────────────────────────
    print("\n▶ Gait videos – manual download required:")
    print("  Option A – CMU MoCap (free, open-access):")
    print("    https://mocap.cs.cmu.edu/  →  'walking' subjects as .c3d or .avi")
    print(f"   Extract into: {VIDEO_DIR}")
    print("  Option B – HMDB51 walking clips:")
    print("    https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/")
    print(f"   Extract 'walk' folder into: {VIDEO_DIR}")

    print("\n" + "="*70)
    print("  Once datasets are in place, re-run: python pipeline.py")
    print("="*70)


def _organise_lsp(lsp_dir: Path):
    """
    Leeds Pose doesn't have class labels – we bucket images into two groups
    (normal / abnormal) using simple heuristic index splits as a placeholder.
    Replace this logic with real CP severity labels if you have an annotation file.
    """
    images_dir = lsp_dir / "images"
    if not images_dir.exists():
        # Try to find images
        pngs = list(lsp_dir.rglob("*.png")) + list(lsp_dir.rglob("*.jpg"))
        if not pngs:
            return
        images_dir = lsp_dir

    pngs = sorted(list(images_dir.rglob("*.png")) + list(images_dir.rglob("*.jpg")))
    classes = ["Normal", "Abnormal_Posture"]
    split = len(pngs) // 2

    for cls in classes:
        (lsp_dir / cls).mkdir(exist_ok=True)

    for i, p in enumerate(pngs):
        dest_cls = classes[0] if i < split else classes[1]
        dest = lsp_dir / dest_cls / p.name
        if not dest.exists():
            p.rename(dest)

    print(f"    Organised {len(pngs)} images into {len(classes)} class folders.")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN ANALYSER CLASS
# ──────────────────────────────────────────────────────────────────────────────

class MultiModalCPAnalyzer:
    """
    Multi-Modal CP Analysis Pipeline.

    Modes
    -----
    • Traditional  – Random Forest on all numeric+categorical gait columns
    • Brain Scan   – ResNet50 transfer-learning CNN  (if images present)
    • Body Image   – EfficientNetB0 CNN              (if images present)
    • Video        – 3-D CNN + LSTM                  (if videos present)
    • Ensemble     – weighted voting across available modalities
    """

    def __init__(self, image_size=(224, 224)):
        self.image_size    = image_size
        self.data          = None
        self.feature_names = None
        self.target_column = None
        self.scaler        = StandardScaler()
        self.label_encoder = LabelEncoder()

        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.traditional_model  = None
        self.brain_scan_model   = None
        self.body_image_model   = None
        self.video_model        = None
        self.ensemble_model     = None
        self.results            = {}

    # ── 1. AUTO-LOAD DATA ─────────────────────────────────────────────────

    def load_traditional_data(self, file_path: Path = CSV_PATH):
        """
        Load gait data from CSV/Excel.
        Defaults to …/CPGAITA/Data/TrainingD.csv (auto-resolved).
        """
        print("\n" + "="*70)
        print("  LOADING TRAINING DATA")
        print("="*70)

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"\n✗ Dataset not found at: {file_path}\n"
                f"  Expected location: CPGAITA/Data/TrainingD.csv\n"
                f"  Please ensure the file exists at that path."
            )

        print(f"  Path : {file_path}")
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            self.data = pd.read_csv(file_path)
        elif suffix in (".xlsx", ".xls"):
            self.data = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        print(f"  ✓ {self.data.shape[0]} rows × {self.data.shape[1]} columns loaded")
        self._detect_target_column()
        return self.data

    def _detect_target_column(self):
        candidates = [
            'diagnosis', 'label', 'class', 'category', 'target',
            'severity', 'classification', 'cp_level', 'gait_pattern',
            'Diagnosis', 'Label', 'Class', 'Category', 'Target',
            'Severity', 'Classification', 'CP_Level', 'Gait_Pattern',
        ]
        for name in candidates:
            if name in self.data.columns:
                self.target_column = name
                print(f"  ✓ Target column : '{name}'")
                return

        # Heuristic: last column or first object column
        obj_cols = self.data.select_dtypes(include='object').columns.tolist()
        if obj_cols:
            self.target_column = obj_cols[-1]
        else:
            self.target_column = self.data.columns[-1]

        print(f"  ⚠ Auto-selected target column: '{self.target_column}'")
        print(f"    If this is wrong, change TARGET_COLUMN at the top of pipeline.py")

    # ── 2. PRE-PROCESS  (ALL columns used) ───────────────────────────────

    def preprocess_traditional_data(self, test_size=0.2, random_state=42):
        print("\n" + "="*70)
        print("  PRE-PROCESSING  (using ALL columns)")
        print("="*70)

        if self.target_column not in self.data.columns:
            raise ValueError(f"Target '{self.target_column}' not in DataFrame.")

        X = self.data.drop(columns=[self.target_column]).copy()
        y = self.data[self.target_column]

        # Encode all categorical / object columns
        non_numeric = X.select_dtypes(exclude=[np.number]).columns
        for col in non_numeric:
            n_unique = X[col].nunique()
            if n_unique > 200:
                print(f"  ⚠ Dropping high-cardinality text column: '{col}' ({n_unique} unique values)")
                X.drop(columns=[col], inplace=True)
            else:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                print(f"  → Label-encoded '{col}' ({n_unique} categories)")

        # Impute missing values
        for col in X.columns:
            if X[col].isnull().any():
                fill = X[col].mean() if X[col].dtype in [np.float64, np.int64] \
                       else X[col].mode()[0]
                X[col].fillna(fill, inplace=True)

        self.feature_names = X.columns.tolist()
        print(f"\n  ✓ Features used   : {len(self.feature_names)}")
        print(f"  ✓ Feature list    : {self.feature_names}")

        y_enc = self.label_encoder.fit_transform(y)
        print(f"  ✓ Classes         : {list(self.label_encoder.classes_)}")

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y_enc, test_size=test_size,
            random_state=random_state, stratify=y_enc
        )
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test  = self.scaler.transform(self.X_test)

        print(f"  ✓ Train / Test    : {len(self.y_train)} / {len(self.y_test)} samples")

    # ── 3. TRADITIONAL MODEL ──────────────────────────────────────────────

    def train_traditional_model(self):
        print("\n" + "="*70)
        print("  TRAINING RANDOM FOREST  (gait parameters)")
        print("="*70)

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        model.fit(self.X_train, self.y_train)
        self.traditional_model = model

        y_pred = model.predict(self.X_test)
        acc    = accuracy_score(self.y_test, y_pred)

        print(f"\n  ✓ Test Accuracy : {acc:.4f}")
        print("\n  Classification Report:")
        print(classification_report(
            self.y_test, y_pred,
            target_names=self.label_encoder.classes_
        ))

        self._plot_feature_importance()
        self._plot_confusion_matrix(y_pred)
        return model

    def _plot_feature_importance(self):
        importances = self.traditional_model.feature_importances_
        indices     = np.argsort(importances)[::-1][:20]   # top-20

        plt.figure(figsize=(12, 6))
        plt.bar(range(len(indices)),
                importances[indices], align='center')
        plt.xticks(range(len(indices)),
                   [self.feature_names[i] for i in indices],
                   rotation=45, ha='right', fontsize=9)
        plt.title("Top-20 Feature Importances")
        plt.tight_layout()
        out = SCRIPT_DIR / "feature_importance.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  ✓ Feature importance chart → {out}")

    def _plot_confusion_matrix(self, y_pred):
        cm = confusion_matrix(self.y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.label_encoder.classes_,
                    yticklabels=self.label_encoder.classes_)
        plt.title("Confusion Matrix")
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.tight_layout()
        out = SCRIPT_DIR / "confusion_matrix.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  ✓ Confusion matrix → {out}")

    # ── 4. DEEP-LEARNING MODELS (images / video) ──────────────────────────

    def build_brain_scan_model(self, num_classes=4):
        tf, keras, layers, models, ResNet50, EfficientNetB0, \
        ImageDataGenerator, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint \
            = _import_tf()
        if tf is None:
            return None

        print("\n" + "="*70)
        print("  BUILDING BRAIN SCAN MODEL  (ResNet50 transfer learning)")
        print("="*70)

        base = ResNet50(include_top=False, weights='imagenet',
                        input_shape=(*self.image_size, 3))
        base.trainable = False

        model = models.Sequential([
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer=keras.optimizers.Adam(1e-4),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        self.brain_scan_model = model
        print(f"  ✓ Brain model  params: {model.count_params():,}")
        return model

    def train_brain_scan_model(self, epochs=30, batch_size=32):
        tf, keras, layers, models, ResNet50, EfficientNetB0, \
        ImageDataGenerator, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint \
            = _import_tf()
        if tf is None:
            return None

        if not (BRAIN_SCAN_DIR.exists() and any(BRAIN_SCAN_DIR.rglob("*.png"))):
            print(f"\n  ⚠ No brain-scan images found in {BRAIN_SCAN_DIR}")
            print("  Follow the manual download instructions above (--download-datasets).")
            return None

        print("\n  Training brain scan model …")
        gen = ImageDataGenerator(rescale=1./255, rotation_range=15,
                                 horizontal_flip=True, zoom_range=0.1,
                                 validation_split=0.2)
        t_gen = gen.flow_from_directory(str(BRAIN_SCAN_DIR),
                                        target_size=self.image_size,
                                        batch_size=batch_size,
                                        class_mode='categorical',
                                        subset='training')
        v_gen = gen.flow_from_directory(str(BRAIN_SCAN_DIR),
                                        target_size=self.image_size,
                                        batch_size=batch_size,
                                        class_mode='categorical',
                                        subset='validation')
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=8,
                          restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
            ModelCheckpoint(str(MODEL_OUTPUT_DIR / 'brain_scan_best.keras'),
                            monitor='val_accuracy', save_best_only=True)
        ]
        history = self.brain_scan_model.fit(
            t_gen, validation_data=v_gen,
            epochs=epochs, callbacks=callbacks, verbose=1
        )
        print("  ✓ Brain scan model trained.")
        self._plot_training_history(history, "Brain Scan")
        return history

    def build_body_image_model(self, num_classes=4):
        tf, keras, layers, models, ResNet50, EfficientNetB0, \
        ImageDataGenerator, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint \
            = _import_tf()
        if tf is None:
            return None

        print("\n" + "="*70)
        print("  BUILDING BODY POSTURE MODEL  (EfficientNetB0)")
        print("="*70)

        base = EfficientNetB0(include_top=False, weights='imagenet',
                              input_shape=(*self.image_size, 3))
        base.trainable = False

        model = models.Sequential([
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer=keras.optimizers.Adam(1e-4),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        self.body_image_model = model
        print(f"  ✓ Body model   params: {model.count_params():,}")
        return model

    def train_body_image_model(self, epochs=30, batch_size=32):
        tf, keras, layers, models, ResNet50, EfficientNetB0, \
        ImageDataGenerator, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint \
            = _import_tf()
        if tf is None:
            return None

        body_dirs = list(BODY_IMAGE_DIR.rglob("*.png")) + \
                    list(BODY_IMAGE_DIR.rglob("*.jpg"))
        if not body_dirs:
            print(f"\n  ⚠ No body images found in {BODY_IMAGE_DIR}")
            print("  Run: python pipeline.py --download-datasets")
            return None

        print("\n  Training body posture model …")
        gen = ImageDataGenerator(rescale=1./255, rotation_range=20,
                                 horizontal_flip=True, zoom_range=0.15,
                                 validation_split=0.2)
        t_gen = gen.flow_from_directory(str(BODY_IMAGE_DIR),
                                        target_size=self.image_size,
                                        batch_size=batch_size,
                                        class_mode='categorical',
                                        subset='training')
        v_gen = gen.flow_from_directory(str(BODY_IMAGE_DIR),
                                        target_size=self.image_size,
                                        batch_size=batch_size,
                                        class_mode='categorical',
                                        subset='validation')
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=8,
                          restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
            ModelCheckpoint(str(MODEL_OUTPUT_DIR / 'body_image_best.keras'),
                            monitor='val_accuracy', save_best_only=True)
        ]
        history = self.body_image_model.fit(
            t_gen, validation_data=v_gen,
            epochs=epochs, callbacks=callbacks, verbose=1
        )
        print("  ✓ Body image model trained.")
        self._plot_training_history(history, "Body Posture")
        return history

    def build_video_model(self, num_classes=4, sequence_length=30):
        tf, keras, layers, models, *_ = _import_tf()
        if tf is None:
            return None

        print("\n" + "="*70)
        print("  BUILDING VIDEO GAIT MODEL  (3D-CNN + LSTM)")
        print("="*70)

        model = models.Sequential([
            layers.Conv3D(32, (3, 3, 3), activation='relu', padding='same',
                          input_shape=(sequence_length, *self.image_size, 3)),
            layers.MaxPooling3D((1, 2, 2)),
            layers.Conv3D(64, (3, 3, 3), activation='relu', padding='same'),
            layers.MaxPooling3D((1, 2, 2)),
            layers.Conv3D(128, (3, 3, 3), activation='relu', padding='same'),
            layers.MaxPooling3D((2, 2, 2)),
            layers.Reshape((-1, 128 * (self.image_size[0]//8) *
                            (self.image_size[1]//8))),
            layers.LSTM(128, return_sequences=False),
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer=keras.optimizers.Adam(1e-4),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        self.video_model = model
        print(f"  ✓ Video model  params: {model.count_params():,}")
        return model

    # ── 5. SAVE ALL MODELS ────────────────────────────────────────────────

    def save_models(self, base_path: Path = None):
        # ── FIX v2.1: default to MODEL_OUTPUT_DIR (always relative to this script) ──
        if base_path is None:
            base_path = MODEL_OUTPUT_DIR
        base_path = Path(base_path)
        base_path.mkdir(parents=True, exist_ok=True)

        print("\n" + "="*70)
        print("  SAVING MODELS")
        print("="*70)

        if self.traditional_model:
            pkg = {
                'model': self.traditional_model,
                'scaler': self.scaler,
                'label_encoder': self.label_encoder,
                'feature_names': self.feature_names
            }
            out_path = base_path / 'traditional_model.pkl'
            joblib.dump(pkg, out_path)
            print(f"  ✓ Traditional model → {out_path.resolve()}")
            print(f"    (backend.py will load it from this absolute path)")

        for attr, fname in [
            ('brain_scan_model', 'brain_scan_model.keras'),
            ('body_image_model', 'body_image_model.keras'),
            ('video_model',      'video_model.keras'),
            ('ensemble_model',   'ensemble_model.keras'),
        ]:
            m = getattr(self, attr)
            if m:
                m.save(base_path / fname)
                print(f"  ✓ {attr} → {base_path}/{fname}")

        print(f"\n  ✓ All saved to: {base_path.resolve()}")

    # ── 6. TRAINING HISTORY PLOT ──────────────────────────────────────────

    def _plot_training_history(self, history, title: str):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, metric, label in zip(axes,
                                     ['accuracy', 'loss'],
                                     ['Accuracy', 'Loss']):
            ax.plot(history.history[metric], label='Train')
            val_key = f'val_{metric}'
            if val_key in history.history:
                ax.plot(history.history[val_key], label='Val')
            ax.set_title(f'{title} – {label}')
            ax.set_xlabel('Epoch')
            ax.legend()
            ax.grid(alpha=0.3)
        plt.tight_layout()
        fname = title.lower().replace(' ', '_') + '_history.png'
        out = SCRIPT_DIR / fname
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  ✓ Training history → {out}")


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # Handle --download-datasets flag
    if "--download-datasets" in sys.argv:
        download_datasets()
        return

    print("="*70)
    print("  MULTI-MODAL CP ANALYSIS PIPELINE")
    print("  Gait Data  ·  Brain Scans  ·  Body Images  ·  Gait Videos")
    print("="*70)
    print(f"\n  Project root : {PROJECT_DIR}")
    print(f"  Data CSV     : {CSV_PATH}")
    print(f"  Medical imgs : {DATASETS_DIR}")
    print(f"  Model output : {MODEL_OUTPUT_DIR}")

    analyzer = MultiModalCPAnalyzer()

    # ── Step 1: Load CSV (auto-resolved path) ────────────────────────────
    analyzer.load_traditional_data()          # no path arg needed

    # ── Step 2: Pre-process ALL columns ──────────────────────────────────
    analyzer.preprocess_traditional_data()

    # ── Step 3: Train Random Forest ──────────────────────────────────────
    analyzer.train_traditional_model()

    # ── Step 4: Deep-learning models (only if image data is present) ─────
    has_brain = BRAIN_SCAN_DIR.exists() and \
                (any(BRAIN_SCAN_DIR.rglob("*.png")) or
                 any(BRAIN_SCAN_DIR.rglob("*.jpg")))
    has_body  = BODY_IMAGE_DIR.exists() and \
                (any(BODY_IMAGE_DIR.rglob("*.png")) or
                 any(BODY_IMAGE_DIR.rglob("*.jpg")))
    has_video = VIDEO_DIR.exists() and \
                any(VIDEO_DIR.rglob("*.mp4"))

    if has_brain:
        print("\n  Brain scan images detected – training CNN …")
        n_classes = len(list(BRAIN_SCAN_DIR.iterdir()))
        analyzer.build_brain_scan_model(num_classes=max(n_classes, 2))
        analyzer.train_brain_scan_model(epochs=30)
    else:
        print(f"\n  ℹ  No brain-scan images in {BRAIN_SCAN_DIR}.")
        print("    Run: python pipeline.py --download-datasets   (then add images manually)")

    if has_body:
        print("\n  Body images detected – training EfficientNet …")
        n_classes = len(list(BODY_IMAGE_DIR.iterdir()))
        analyzer.build_body_image_model(num_classes=max(n_classes, 2))
        analyzer.train_body_image_model(epochs=30)
    else:
        print(f"\n  ℹ  No body images in {BODY_IMAGE_DIR}.")
        print("    Run: python pipeline.py --download-datasets")

    if has_video:
        print("\n  Gait videos detected – building video model …")
        analyzer.build_video_model()
        print("    (Implement a custom video generator for full training)")
    else:
        print(f"\n  ℹ  No gait videos in {VIDEO_DIR}.")
        print("    Download manually from CMU MoCap or HMDB51 – see instructions above.")

    # ── Step 5: Save ─────────────────────────────────────────────────────
    analyzer.save_models()

    print("\n" + "="*70)
    print("  ✓ PIPELINE COMPLETE")
    print("="*70)
    print("\nNext steps:")
    print("  • To get medical image datasets : python pipeline.py --download-datasets")
    print("  • To serve predictions via API  : python backend.py")


if __name__ == "__main__":
    main()