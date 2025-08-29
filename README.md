# Object Recognition App

A comprehensive Python application suite for object detection, face detection, and biometric person identification using computer vision.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Applications

### 1. Object Recognition (`object_recognition.py`)
**Purpose:** Identifies and labels everyday objects in static images

**Usage:**
```bash
py object_recognition.py <image_path>
```

**How it works:**
- Uses YOLOv8 (You Only Look Once) pre-trained neural network
- Processes image through convolutional layers to detect 80+ object classes
- Draws bounding boxes with confidence scores around detected objects
- YOLO divides image into grid cells, each predicting bounding boxes and class probabilities

### 2. Live Object Recognition (`live_recognition.py`)
**Purpose:** Real-time object detection using webcam feed

**Usage:**
```bash
py live_recognition.py
```

**How it works:**
- Captures video frames from webcam (OpenCV VideoCapture)
- Processes each frame through YOLOv8 model in real-time
- Filters detections with confidence > 50% to reduce false positives
- Updates display with bounding boxes and labels at ~30 FPS

### 3. Face Detection (`face_recognition_app.py`)
**Purpose:** Detects human faces in images or live video

**Usage:**
```bash
py face_recognition_app.py [image_path]  # Image mode
py face_recognition_app.py              # Live webcam mode
```

**How it works:**
- Uses Haar Cascade Classifiers (pre-trained XML files)
- Frontal face cascade detects forward-facing faces
- Profile cascade detects side-view faces
- Sliding window approach scans image at multiple scales
- Combines multiple detection attempts for better accuracy

### 4. Biometric Person Identification (`biometric_system.py`)
**Purpose:** Identifies specific individuals from reference photos using advanced feature matching

**Usage:**
```bash
py biometric_system.py <reference_photo_path>
```

**How it works:**

#### Feature Extraction Process:
1. **Face Detection:** Uses Haar cascades to locate faces in reference photo
2. **Feature Detection:** ORB (Oriented FAST and Rotated BRIEF) algorithm extracts keypoints
   - FAST: Detects corner-like features in the image
   - BRIEF: Creates binary descriptors for each keypoint
   - Oriented: Makes features rotation-invariant
3. **Descriptor Storage:** Saves 500+ unique facial features as binary descriptors

#### Real-time Matching Process:
1. **Live Face Detection:** Detects faces in webcam feed
2. **Feature Extraction:** Extracts ORB features from detected faces
3. **Feature Matching:** Uses Brute Force Matcher with Hamming distance
   - Compares binary descriptors between reference and live faces
   - Hamming distance counts differing bits between descriptors
4. **Similarity Scoring:**
   - Filters matches with distance < 70 (good matches)
   - Calculates ratio of good matches to total matches
   - Combines match count and average distance for final score
5. **Decision Making:**
   - Requires minimum 8 good matches AND similarity > 0.15
   - Shows GREEN box + name for positive identification
   - Shows RED box + "Unknown" for non-matches

#### Technical Details:
- **ORB Features:** Scale and rotation invariant, robust to lighting changes
- **Binary Descriptors:** Fast matching using XOR operations
- **Multi-level Detection:** Progressive sensitivity (strict → medium → lenient)
- **Preprocessing:** 200x200 face normalization for consistent feature extraction

## Technical Architecture

### Dependencies:
- **OpenCV:** Computer vision operations, image processing, webcam access
- **Ultralytics:** YOLOv8 implementation for object detection
- **NumPy:** Numerical operations and array handling
- **Pillow:** Image format support and manipulation

### Algorithms Used:
1. **YOLO (You Only Look Once):** Single-pass object detection neural network
2. **Haar Cascades:** Machine learning-based object detection (faces)
3. **ORB (Oriented FAST and Rotated BRIEF):** Feature detection and description
4. **Brute Force Matching:** Exhaustive feature matching with Hamming distance

### Performance Optimizations:
- **Confidence Filtering:** Only displays high-confidence detections
- **Frame Resizing:** Reduces processing load for real-time applications
- **Feature Limiting:** ORB limited to 500 features for speed
- **Multi-scale Detection:** Balances accuracy vs. performance

## Supported Formats
- **Images:** JPG, JPEG, PNG, BMP, TIFF
- **Video:** Real-time webcam feed (USB/built-in cameras)

## Object Classes (80+ categories)
- **People & Animals:** person, cat, dog, bird, horse, sheep, cow, etc.
- **Vehicles:** car, truck, bus, motorcycle, bicycle, airplane, boat, etc.
- **Furniture:** chair, sofa, bed, dining table, toilet, etc.
- **Electronics:** laptop, mouse, remote, keyboard, cell phone, microwave, etc.
- **Food & Kitchen:** banana, apple, sandwich, orange, broccoli, carrot, etc.
- **Sports & Recreation:** frisbee, skis, snowboard, sports ball, kite, etc.

## Controls
- Press 'Q' to quit any live video application
- Applications automatically handle window resizing and display

## Troubleshooting
- **No face detected:** Ensure good lighting, face camera directly, try different angles
- **Poor recognition:** Use clear reference photos with single, well-lit faces
- **Webcam issues:** Check camera permissions and ensure no other apps are using camera