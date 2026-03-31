"""
MULTI-MODAL CP ANALYSIS TRAINING DATA GUIDE
============================================

This guide provides sources and instructions for obtaining training data
for the enhanced multi-modal CP analysis system.

IMPORTANT: Always comply with ethical guidelines, patient privacy laws (HIPAA, GDPR),
and institutional review board (IRB) requirements when collecting medical data.
"""

# =============================================================================
# 1. BRAIN SCAN DATASETS (MRI/CT)
# =============================================================================

## PUBLIC MEDICAL IMAGING DATASETS

### A. ABIDE (Autism Brain Imaging Data Exchange)
- **URL**: http://fcon_1000.projects.nitrc.org/indi/abide/
- **Content**: Large-scale brain MRI dataset (includes some motor disorders)
- **Format**: NIfTI (.nii, .nii.gz) - DICOM compatible
- **Size**: 1000+ scans
- **Access**: Free registration
- **Relevance**: Some subjects have motor coordination issues

### B. OpenNeuro - Pediatric Brain Datasets
- **URL**: https://openneuro.org/
- **Search terms**: "pediatric", "motor", "movement disorders"
- **Content**: Various pediatric neuroimaging studies
- **Format**: BIDS (Brain Imaging Data Structure)
- **Notable datasets**:
  - ds000228: Developmental dataset with motor assessments
  - ds001894: Pediatric brain development

### C. The Cancer Imaging Archive (TCIA) - Pediatric Brain Tumors
- **URL**: https://www.cancerimagingarchive.net/
- **Content**: Pediatric brain MRI/CT scans
- **Format**: DICOM
- **Usage**: Can be used for training CNN to recognize brain abnormalities
- **Access**: Free, requires data usage agreement

### D. IXI Dataset (Imperial College London)
- **URL**: https://brain-development.org/ixi-dataset/
- **Content**: 600 brain MRI scans from normal subjects
- **Use**: Create "Normal" class baseline
- **Format**: NIfTI
- **Access**: Free download

### E. UK Biobank (Requires Application)
- **URL**: https://www.ukbiobank.ac.uk/
- **Content**: 100,000+ brain MRI scans
- **Access**: Requires research proposal and approval
- **Cost**: Varies by country (often free for academic research)

### F. Pediatric MRI Data Repository (NIH)
- **URL**: https://pediatricmri.nih.gov/
- **Content**: Pediatric brain development data
- **Format**: DICOM, NIfTI
- **Access**: Free registration


## SYNTHETIC DATA GENERATION

### Using GANs to Augment Brain Scans
```python
# Train a GAN to generate synthetic brain scans
from tensorflow.keras.layers import Conv2D, Conv2DTranspose, LeakyReLU
# See: https://github.com/brain-research/brain-synthesis
```

### Data Augmentation for Medical Images
```python
import albumentations as A

transform = A.Compose([
    A.Rotate(limit=10),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3)
])
```


## CLINICAL PARTNERSHIPS

### Hospital Collaborations
Contact pediatric neurology departments at:
- Children's hospitals
- University medical centers
- Rehabilitation centers

**Template Email:**
```
Subject: Research Collaboration - Cerebral Palsy Gait Analysis

Dear Dr. [Name],

I am developing an AI-powered diagnostic tool for cerebral palsy gait 
analysis using multi-modal data (brain MRI, body imaging, gait videos).

I am seeking to collaborate on a research study that would involve:
1. Anonymized retrospective brain MRI data
2. IRB approval for data sharing
3. Co-authorship on resulting publications

Our system aims to improve early CP detection and treatment planning.

Would you be interested in discussing a potential collaboration?

Best regards,
[Your Name]
```


# =============================================================================
# 2. BODY POSTURE / MOVEMENT IMAGE DATASETS
# =============================================================================

## PUBLIC DATASETS

### A. Human3.6M Dataset
- **URL**: http://vision.imar.ro/human3.6m/
- **Content**: 3.6 million human poses and actions
- **Format**: RGB images + 3D joint positions
- **Use**: Train posture recognition models
- **Access**: Free for research (registration required)

### B. MPII Human Pose Dataset
- **URL**: http://human-pose.mpi-inf.mpg.de/
- **Content**: 25,000 images with annotated body poses
- **Format**: RGB images with joint annotations
- **Use**: Body keypoint detection and posture analysis

### C. COCO Keypoints Dataset
- **URL**: https://cocodataset.org/#keypoints-2020
- **Content**: 200,000+ images with person keypoints
- **Format**: JSON annotations + images
- **Use**: Train pose estimation models

### D. Leeds Sports Pose Dataset
- **URL**: https://dbcollection.readthedocs.io/en/latest/datasets/leeds_sports_pose.html
- **Content**: Sports poses (various body positions)
- **Format**: Annotated images

### E. Cerebral Palsy-Specific (Limited Public Data)
- **EmoPain Dataset**: http://www.emo-pain.ac.uk/
  - Contains some motor impairment data
- **Search PubMed Central**: https://www.ncbi.nlm.nih.gov/pmc/
  - Many papers include supplementary data with images


## CREATING YOUR OWN DATASET

### Clinical Data Collection Protocol

**Equipment Needed:**
1. Standard digital camera (minimum 8MP)
2. Plain background (white/blue screen)
3. Proper lighting (soft, even illumination)
4. Informed consent forms

**Image Capture Protocol:**
```
Body Posture Images - Standard Views:
1. Anterior (front) view - standing
2. Posterior (back) view - standing
3. Left lateral (side) view - standing
4. Right lateral (side) view - standing
5. During walking (multiple frames if possible)

Key Points to Capture:
- Full body visible (head to feet)
- Minimal clothing to see joints
- Neutral background
- Consistent distance (2-3 meters)
- Same camera height (chest level)
```

**Annotation Requirements:**
```python
# Use tools like:
# - CVAT (Computer Vision Annotation Tool): https://cvat.org/
# - Label Studio: https://labelstud.io/
# - VGG Image Annotator: https://www.robots.ox.ac.uk/~vgg/software/via/

# Annotate:
annotation = {
    'patient_id': 'anonymous_id',
    'diagnosis': 'Mild_CP',  # Normal, Mild_CP, Moderate_CP, Severe_CP
    'visible_abnormalities': [
        'hip_flexion_contracture',
        'ankle_equinus',
        'knee_hyperextension'
    ],
    'joint_angles': {
        'hip_flexion': 35,  # degrees
        'knee_extension': -5,
        'ankle_dorsiflexion': 0
    }
}
```


# =============================================================================
# 3. GAIT VIDEO DATASETS
# =============================================================================

## PUBLIC VIDEO DATASETS

### A. Gait Recognition in the Wild (OU-ISIR)
- **URL**: http://www.am.sanken.osaka-u.ac.jp/BiometricDB/GaitMVLP.html
- **Content**: Large-scale gait videos (normal subjects)
- **Format**: Video sequences (.avi, .mp4)
- **Use**: Baseline normal gait patterns

### B. CASIA Gait Database
- **URL**: http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp
- **Content**: Multi-view gait videos
- **Format**: Video sequences
- **Access**: Free for research

### C. TUM Gait from Audio and Image (GAIT-IT)
- **URL**: https://gait.is.tue.mpg.de/
- **Content**: Gait videos with multiple subjects
- **Format**: MP4 videos

### D. Clinical Gait Analysis (Limited Public Data)
- Most clinical gait videos are not publicly available
- Check with:
  - Gait analysis labs at universities
  - Physical therapy research departments
  - Rehabilitation engineering programs


## VIDEO DATA COLLECTION PROTOCOL

### Equipment:
1. **Camera**: Minimum 30fps, 1080p
2. **Tripod**: Stable mounting
3. **Walkway**: 10-meter clear path with markers
4. **Lighting**: Bright, even illumination
5. **Safety**: Clear of obstacles

### Recording Protocol:
```
Standard Gait Video Recording:

1. Camera Setup:
   - Position perpendicular to walking path
   - Height: waist level
   - Distance: 3-4 meters from walking path
   - Ensure full body visible

2. Recording Sessions:
   - Multiple passes (minimum 3-5)
   - Both directions (left-to-right, right-to-left)
   - Natural walking speed
   - 10-15 second clips per pass

3. Capture Angles:
   - Sagittal (side view) - PRIMARY
   - Frontal (front/back view)
   - If possible: multiple synchronized cameras

4. Subject Instructions:
   - "Walk naturally at your comfortable speed"
   - "Look straight ahead"
   - "Walk from marker A to marker B"

5. Video Metadata:
   {
       'patient_id': 'PT-001',
       'date': '2024-01-15',
       'diagnosis': 'Moderate_CP',
       'walking_speed': 0.68,  # m/s
       'assistive_device': 'none',  # or 'walker', 'crutches'
       'footwear': 'barefoot',  # or 'shoes', 'AFO'
       'environment': 'indoor',
       'surface': 'flat_hard'
   }
```


## VIDEO PREPROCESSING

```python
import cv2
import numpy as np

def preprocess_gait_video(video_path, target_fps=30, target_size=(224, 224)):
    """
    Preprocess gait video for model input
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_skip = int(fps / target_fps) if fps > target_fps else 1
    
    frames = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_skip == 0:
            # Resize
            frame = cv2.resize(frame, target_size)
            # Optional: Extract skeleton/pose
            frame = extract_pose_skeleton(frame)
            frames.append(frame)
        
        frame_count += 1
    
    cap.release()
    return np.array(frames)

def extract_pose_skeleton(frame):
    """
    Use OpenPose or MediaPipe to extract skeleton
    """
    # Using MediaPipe Pose
    import mediapipe as mp
    
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()
    
    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    if results.pose_landmarks:
        # Draw skeleton on frame
        mp.solutions.drawing_utils.draw_landmarks(
            frame, 
            results.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS
        )
    
    return frame
```


# =============================================================================
# 4. DATASET ORGANIZATION STRUCTURE
# =============================================================================

```
cp_training_data/
│
├── brain_scans/
│   ├── normal/
│   │   ├── normal_001_axial.nii.gz
│   │   ├── normal_002_axial.nii.gz
│   │   └── ...
│   ├── mild_cp/
│   │   ├── mild_001_axial.nii.gz
│   │   └── ...
│   ├── moderate_cp/
│   └── severe_cp/
│
├── body_images/
│   ├── normal/
│   │   ├── normal_001_anterior.jpg
│   │   ├── normal_001_lateral.jpg
│   │   └── ...
│   ├── mild_cp/
│   ├── moderate_cp/
│   └── severe_cp/
│
├── gait_videos/
│   ├── normal/
│   │   ├── normal_001_sagittal.mp4
│   │   └── ...
│   ├── mild_cp/
│   ├── moderate_cp/
│   └── severe_cp/
│
└── metadata/
    ├── brain_scan_metadata.csv
    ├── body_image_metadata.csv
    └── gait_video_metadata.csv
```


# =============================================================================
# 5. MINIMUM DATASET SIZES (RECOMMENDATIONS)
# =============================================================================

```
For Reliable Model Training:

Brain Scans:
- Minimum per class: 100 scans
- Recommended: 500+ scans per class
- With augmentation: can work with 50+ per class

Body Images:
- Minimum per class: 200 images
- Recommended: 1000+ images per class
- With augmentation: can work with 100+ per class

Gait Videos:
- Minimum per class: 50 videos (5+ passes each)
- Recommended: 200+ videos per class
- Each video: 10-30 seconds

Traditional Gait Parameters:
- Minimum: 100 samples per class
- Current system works well with 200+ per class
```


# =============================================================================
# 6. ETHICAL & LEGAL CONSIDERATIONS
# =============================================================================

### Required Approvals:
1. **IRB (Institutional Review Board)** approval for human subjects research
2. **HIPAA compliance** for U.S. healthcare data
3. **GDPR compliance** for European data
4. **Informed consent** from patients/guardians
5. **Data anonymization** protocols

### Data Anonymization Checklist:
```python
def anonymize_medical_data(data):
    """
    Remove personally identifiable information
    """
    remove = [
        'patient_name',
        'date_of_birth',
        'address',
        'phone_number',
        'email',
        'social_security_number',
        'medical_record_number'
    ]
    
    # Replace with anonymous IDs
    data['anonymous_id'] = generate_anonymous_id()
    
    # Remove facial features from images if present
    # Blur or crop face regions
    
    return data
```


# =============================================================================
# 7. QUICK START - USING EXISTING PUBLIC DATA
# =============================================================================

```bash
# Download public datasets

# 1. Download IXI brain scans (Normal baseline)
wget https://brain-development.org/ixi-dataset/IXI-T1.tar

# 2. Download COCO pose dataset
pip install fiftyone
import fiftyone as fo
dataset = fo.zoo.load_zoo_dataset("coco-2017", split="train")

# 3. Clone Human3.6M pose data
git clone https://github.com/una-dinosauria/3d-pose-baseline

# 4. Download gait videos from YouTube (with license)
pip install youtube-dl
youtube-dl "walking compilation" --match-filter "duration < 60"

# 5. Use TensorFlow Datasets
import tensorflow_datasets as tfds
ds = tfds.load('imagenet2012', split='train')
```


# =============================================================================
# 8. CONTACT & COLLABORATION
# =============================================================================

### Professional Organizations for Collaboration:
- **AACPDM** (American Academy for Cerebral Palsy and Developmental Medicine)
  - Website: https://www.aacpdm.org/
  - Annual meetings with data sharing opportunities

- **ISPGR** (International Society for Posture and Gait Research)
  - Website: https://ispgr.org/

- **Cerebral Palsy Research Network**
  - Website: https://cpresearch.org/

### Research Groups Known for Data Sharing:
- Stanford Pediatric Neurology
- Boston Children's Hospital
- Great Ormond Street Hospital (UK)
- Gillette Children's Specialty Healthcare


# =============================================================================
# 9. SYNTHETIC DATA GENERATION (ADVANCED)
# =============================================================================

If real data is limited, generate synthetic training data:

```python
# Generate synthetic gait videos using pose estimation
import numpy as np
import cv2

def generate_synthetic_gait_pattern(severity='mild', num_frames=90):
    """
    Generate synthetic gait pattern based on CP severity
    """
    # Define gait parameters for different severities
    params = {
        'normal': {'stride': 1.0, 'cadence': 1.0, 'asymmetry': 0},
        'mild': {'stride': 0.85, 'cadence': 0.9, 'asymmetry': 0.1},
        'moderate': {'stride': 0.7, 'cadence': 0.75, 'asymmetry': 0.2},
        'severe': {'stride': 0.5, 'cadence': 0.6, 'asymmetry': 0.35}
    }
    
    # Generate skeleton keypoints with pathological patterns
    # ... (implementation)
    
    return synthetic_video_frames
```


# =============================================================================
# 10. NEXT STEPS AFTER DATA COLLECTION
# =============================================================================

1. **Data Validation**: Ensure quality and consistency
2. **Train/Val/Test Split**: 70/15/15 or 80/10/10
3. **Run Pipeline**: `python enhanced_multimodal_pipeline.py`
4. **Evaluate Models**: Check accuracy, precision, recall
5. **Deploy Backend**: `python enhanced_multimodal_backend.py`
6. **Clinical Validation**: Test with clinicians


# =============================================================================
# ADDITIONAL RESOURCES
# =============================================================================

### Papers with Publicly Available Data:
- PubMed Central: https://www.ncbi.nlm.nih.gov/pmc/
- Search: "cerebral palsy gait" + "supplementary data"

### Medical Image Processing Libraries:
- SimpleITK: https://simpleitk.org/
- NiBabel (neuroimaging): https://nipy.org/nibabel/
- PyDICOM: https://pydicom.github.io/

### Annotation Tools:
- 3D Slicer (brain scans): https://www.slicer.org/
- CVAT (images/videos): https://cvat.org/
- Labelbox: https://labelbox.com/

### Pre-trained Models to Fine-tune:
- ResNet50 (ImageNet): For brain scans
- EfficientNet: For body images
- I3D (Kinetics): For video analysis
- OpenPose: For pose estimation


---
Author: Enhanced CP Analysis System
Last Updated: 2024
Contact: [Your Research Email]
"""

if __name__ == "__main__":
    print(__doc__)
