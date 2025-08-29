import cv2
import numpy as np
import os

class BiometricSystem:
    def __init__(self, reference_photo_path):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.person_name = os.path.splitext(os.path.basename(reference_photo_path))[0]
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.reference_features = self.load_reference_face(reference_photo_path)
        
    def load_reference_face(self, photo_path):
        img = cv2.imread(photo_path)
        if img is None:
            print(f"Could not load reference photo: {photo_path}")
            return None
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Try different detection parameters
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 6, minSize=(120, 120))
        
        # If no faces found, try more lenient settings
        if len(faces) == 0:
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(80, 80))
        
        # If still no faces, try very lenient settings
        if len(faces) == 0:
            faces = self.face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(50, 50))
        
        if len(faces) == 0:
            print("No face detected in reference photo")
            return None
            
        # Use the largest face detected
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
        face_roi = gray[y:y+h, x:x+w]
        
        # Extract features from reference face
        face_roi = cv2.resize(face_roi, (200, 200))
        keypoints, descriptors = self.orb.detectAndCompute(face_roi, None)
        
        if descriptors is None:
            print("Could not extract features from reference photo")
            return None
            
        print(f"Reference features loaded for: {self.person_name} ({len(keypoints)} features)")
        return descriptors
    
    def match_face(self, face_roi):
        if self.reference_features is None:
            return False, 0
        
        # Extract features from detected face
        face_roi = cv2.resize(face_roi, (200, 200))
        keypoints, descriptors = self.orb.detectAndCompute(face_roi, None)
        
        if descriptors is None:
            return False, 0
        
        # Match features
        matches = self.bf.match(self.reference_features, descriptors)
        matches = sorted(matches, key=lambda x: x.distance)
        
        # Calculate similarity with more lenient matching
        good_matches = [m for m in matches if m.distance < 70]  # More lenient distance
        total_matches = len(matches)
        
        if total_matches == 0:
            return False, 0
            
        good_match_ratio = len(good_matches) / total_matches
        
        # Simple but effective scoring
        if len(good_matches) > 0:
            avg_distance = sum([m.distance for m in good_matches[:min(30, len(good_matches))]]) / len(good_matches[:min(30, len(good_matches))])
            similarity = (len(good_matches) / 100.0) + ((80 - avg_distance) / 100.0)
        else:
            similarity = 0
        
        # Much more lenient thresholds
        threshold = 0.15
        is_match = similarity > threshold and len(good_matches) > 8
        
        print(f"Matches: {len(good_matches)}/{total_matches}, Similarity: {similarity:.3f}, Match: {is_match}")
        
        return is_match, similarity
    
    def run_live_detection(self):
        # Try different camera backends
        cap = None
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        
        for backend in backends:
            for i in range(3):
                cap = cv2.VideoCapture(i, backend)
                if cap.isOpened():
                    ret, test_frame = cap.read()
                    if ret:
                        print(f"Using camera {i} with backend {backend}")
                        break
                cap.release()
            if cap and cap.isOpened():
                break
        
        if cap is None or not cap.isOpened():
            print("Cannot open webcam. Check camera permissions and ensure no other apps are using it.")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read from camera")
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                is_match, similarity = self.match_face(face_roi)
                
                if is_match:
                    color = (0, 255, 0)  # Green for match
                    label = f"{self.person_name}: {similarity:.2f}"
                    print(f"MATCH FOUND: {self.person_name} (confidence: {similarity:.2f})")
                else:
                    color = (0, 0, 255)  # Red for no match
                    label = f"Unknown: {similarity:.2f}"
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            cv2.imshow('Biometric System - Press Q to quit', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python biometric_system.py <reference_photo_path>")
        print("Example: python biometric_system.py john.jpg")
        sys.exit(1)
    
    system = BiometricSystem(sys.argv[1])
    if system.reference_features is not None:
        system.run_live_detection()
    else:
        print("Failed to load reference face. Please check the photo.")
