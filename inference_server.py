#!/usr/bin/env python3
"""
YOLO Inference Server v4.1 - TIMEOUT ISSUES FIXED
------------------------------------------------------------
CRITICAL FIX:
- Email sending moved to background thread
- Server responds to ESP32 immediately (< 1 second)
- No more timeout errors on ESP32 side
"""

import argparse
import io
import logging
import os
import time
import threading
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, request, jsonify
from PIL import Image, ImageEnhance

# ==================== CONFIGURATION ====================

# Email Configuration
ENABLE_EMAIL_ALERTS = True
EMAIL_FROM = "swastik.mantri@gmail.com"
EMAIL_TO = "matruprasadmohanty486@gmail.com"
EMAIL_PASSWORD = "rmuv ufen fndo gmcs"
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
EMAIL_COOLDOWN_SECONDS = 60

# Model Configuration
MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.15
MAX_IMAGE_SIZE = (640, 480)

# Image Enhancement
ENHANCE_BRIGHTNESS = True
BRIGHTNESS_FACTOR = 1.2
ENHANCE_CONTRAST = True
CONTRAST_FACTOR = 1.2

# Logging
LOG_DIR = "logs"
SNAPSHOT_DIR = "detections"
SAVE_ALL_IMAGES = True

# Create directories
Path(LOG_DIR).mkdir(exist_ok=True)
Path(SNAPSHOT_DIR).mkdir(exist_ok=True)

# ==================== LOGGING ====================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(f"{LOG_DIR}/inference_server.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Disable Flask's default request logging
import logging as flask_logging
flask_log = flask_logging.getLogger('werkzeug')
flask_log.setLevel(flask_logging.ERROR)

# ==================== FLASK APP ====================

app = Flask(__name__)

# ==================== YOLO DETECTOR ====================

class YoloDetector:
    def __init__(self, model_path='yolov8n.pt'):
        from ultralytics import YOLO
        logger.info("Loading YOLO model...")
        self.model = YOLO(model_path)
        logger.info(f"Model loaded: {model_path}")
        
        # Warm up
        logger.info("Warming up model...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(dummy, verbose=False)
        logger.info("Model ready\n")
    
    def detect(self, image):
        start_time = time.time()
        
        # Run inference
        results = self.model(image, verbose=False)[0]
        inference_time = (time.time() - start_time) * 1000
        
        # Get all detections
        all_detections = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = results.names[class_id]
            
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            all_detections.append({
                'class_id': class_id,
                'class_name': class_name,
                'confidence': confidence,
                'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)]
            })
        
        # Filter for person (class 0)
        person_detections = [d for d in all_detections 
                           if d['class_id'] == 0 and d['confidence'] >= CONFIDENCE_THRESHOLD]
        
        best_confidence = 0.0
        best_bbox = None
        
        if person_detections:
            person_detections.sort(key=lambda x: x['confidence'], reverse=True)
            best_confidence = person_detections[0]['confidence']
            best_bbox = person_detections[0]['bbox']
        
        return {
            'human': len(person_detections) > 0,
            'confidence': best_confidence,
            'bbox': best_bbox,
            'person_count': len(person_detections),
            'all_detections': all_detections,
            'inference_time_ms': inference_time
        }

# ==================== GLOBALS ====================

detector = None
last_email_time_per_device = {}
request_counter = 0
email_queue_size = 0  # Track background email tasks

def initialize_detector():
    global detector
    try:
        detector = YoloDetector(MODEL_PATH)
        return True
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}", exc_info=True)
        return False

# ==================== BACKGROUND EMAIL ====================

def send_email_in_background(image_path, device_id, server_confidence):
    """
    Send email in background thread - does not block HTTP response
    """
    global email_queue_size
    
    def email_worker():
        global email_queue_size
        try:
            send_email_alert(image_path, device_id, server_confidence)
        except Exception as e:
            logger.error(f"Background email error: {e}", exc_info=True)
        finally:
            email_queue_size -= 1
    
    email_queue_size += 1
    thread = threading.Thread(target=email_worker, daemon=True)
    thread.start()
    logger.info(f"Email queued for background sending (queue size: {email_queue_size})")

def send_email_alert(image_path, device_id, server_confidence):
    """Send email alert - called from background thread"""
    if not ENABLE_EMAIL_ALERTS:
        logger.info("Email alerts disabled")
        return False
    
    if not image_path or not os.path.exists(image_path):
        logger.warning(f"Cannot send email: image not found at {image_path}")
        return False
    
    try:
        import smtplib
        from email.mime.multipart import MIMEMultipart
        from email.mime.text import MIMEText
        from email.mime.image import MIMEImage
        
        logger.info(f"[BACKGROUND] Sending email alert to {EMAIL_TO}...")
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = EMAIL_TO
        msg['Subject'] = f"INTRUDER ALERT - {device_id} - {datetime.now().strftime('%H:%M:%S')}"
        
        body = f"""
INTRUDER DETECTION ALERT

Device: {device_id}
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
YOLO Confidence: {server_confidence:.3f}

A person has been detected by your security system.
See attached image for details.

---
ESP32-CAM Security System
"""
        msg.attach(MIMEText(body, 'plain'))
        
        # Attach image
        with open(image_path, 'rb') as f:
            img = MIMEImage(f.read())
            img.add_header('Content-Disposition', 'attachment', 
                          filename=f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
            msg.attach(img)
        
        # Send
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=10)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        
        logger.info(f"[BACKGROUND] Email sent successfully to {EMAIL_TO}")
        return True
        
    except Exception as e:
        logger.error(f"[BACKGROUND] Email failed: {e}", exc_info=True)
        return False

# ==================== IMAGE PROCESSING ====================

def enhance_image(image_np):
    try:
        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        
        if ENHANCE_BRIGHTNESS:
            enhancer = ImageEnhance.Brightness(image_pil)
            image_pil = enhancer.enhance(BRIGHTNESS_FACTOR)
        
        if ENHANCE_CONTRAST:
            enhancer = ImageEnhance.Contrast(image_pil)
            image_pil = enhancer.enhance(CONTRAST_FACTOR)
        
        image_rgb = np.array(image_pil)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        
        return image_bgr
    except Exception as e:
        logger.warning(f"Enhancement failed: {e}")
        return image_np

def decode_image(image_data):
    try:
        # Try PIL first
        image_pil = Image.open(io.BytesIO(image_data))
        image_np = np.array(image_pil)
        
        # Convert to BGR
        if len(image_np.shape) == 2:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        elif image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        elif image_np.shape[2] == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        return True, image_np, None
    except Exception as e:
        # Try OpenCV
        try:
            nparr = np.frombuffer(image_data, np.uint8)
            image_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image_np is None:
                raise ValueError("OpenCV decode failed")
            
            return True, image_np, None
        except Exception as e2:
            error_msg = f"Failed to decode image: {str(e)}, {str(e2)}"
            logger.error(error_msg)
            return False, None, error_msg

def save_detection_image(image_np, result, device_id):
    global request_counter
    
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if result['human']:
            filename = f"{SNAPSHOT_DIR}/DETECTED_{device_id}_{timestamp}_{request_counter}.jpg"
        else:
            if not SAVE_ALL_IMAGES:
                return None
            filename = f"{SNAPSHOT_DIR}/no_detection_{device_id}_{timestamp}_{request_counter}.jpg"
        
        image_annotated = image_np.copy()
        
        # Draw detections
        if result.get('all_detections'):
            for det in result['all_detections']:
                x, y, w, h = det['bbox']
                conf = det['confidence']
                class_name = det['class_name']
                
                color = (0, 255, 0) if det['class_id'] == 0 else (255, 0, 0)
                
                cv2.rectangle(image_annotated, (x, y), (x+w, y+h), color, 2)
                
                label = f"{class_name} {conf:.2f}"
                cv2.putText(image_annotated, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Add info
        info_text = f"Conf: {result['confidence']:.3f} | {timestamp}"
        cv2.putText(image_annotated, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        abs_path = os.path.abspath(filename)
        success = cv2.imwrite(abs_path, image_annotated)
        
        if success:
            return abs_path
        return None
    except Exception as e:
        logger.error(f"Save image error: {e}", exc_info=True)
        return None

# ==================== ROUTES ====================

@app.route('/infer', methods=['POST'])
def infer():
    global request_counter
    request_counter += 1
    
    start_time = time.time()
    
    logger.info("="*70)
    logger.info(f"REQUEST #{request_counter}")
    logger.info("="*70)
    
    try:
        # Get metadata
        device_id = request.headers.get('X-Device-Id', 'unknown')
        
        logger.info(f"Device: {device_id}")
        logger.info(f"Content-Type: {request.content_type}")
        logger.info(f"Content-Length: {request.content_length}")
        
        # Get image data
        if request.content_type and 'multipart/form-data' in request.content_type:
            if 'image' not in request.files:
                logger.error("No image in multipart request")
                return jsonify({'error': 'No image in request'}), 400
            image_data = request.files['image'].read()
        else:
            image_data = request.data
        
        if not image_data or len(image_data) == 0:
            logger.error("Empty image data")
            return jsonify({'error': 'Empty image data'}), 400
        
        logger.info(f"Received: {len(image_data)} bytes")
        
        # Decode
        success, image_np, error_msg = decode_image(image_data)
        if not success:
            logger.error(f"Decode failed: {error_msg}")
            return jsonify({'error': error_msg}), 400
        
        height, width = image_np.shape[:2]
        logger.info(f"Decoded: {width}x{height}")
        
        # Check size
        if width > MAX_IMAGE_SIZE[0] or height > MAX_IMAGE_SIZE[1]:
            logger.error(f"Image too large: {width}x{height}")
            return jsonify({'error': 'Image too large'}), 400
        
        # Enhance
        image_enhanced = enhance_image(image_np)
        
        # Detect
        logger.info("Running YOLO detection...")
        result = detector.detect(image_enhanced)
        
        # Log result
        if result['all_detections']:
            logger.info(f"Detections ({len(result['all_detections'])}):")
            for det in result['all_detections']:
                logger.info(f"  - {det['class_name']}: {det['confidence']:.3f}")
        
        if result['human']:
            logger.info(f"PERSON DETECTED: confidence={result['confidence']:.3f}")
        else:
            logger.info("No person detected")
        
        # Save image
        saved_path = save_detection_image(image_enhanced, result, device_id)
        if saved_path:
            logger.info(f"Saved: {os.path.basename(saved_path)}")
        
        # Queue email if person detected (NON-BLOCKING)
        email_queued = False
        if result['human']:
            now = time.time()
            last_email = last_email_time_per_device.get(device_id, 0)
            
            if now - last_email >= EMAIL_COOLDOWN_SECONDS:
                if saved_path:
                    # Send in background - does not block!
                    send_email_in_background(saved_path, device_id, result['confidence'])
                    last_email_time_per_device[device_id] = now
                    email_queued = True
                else:
                    logger.warning("Cannot send email: no saved image")
            else:
                remaining = EMAIL_COOLDOWN_SECONDS - (now - last_email)
                logger.info(f"Email cooldown: {remaining:.0f}s remaining")
        
        # Prepare response (FAST - no waiting for email)
        response = {
            'human': result['human'],
            'confidence': result['confidence'],
            'bbox': result['bbox'],
            'person_count': result.get('person_count', 0),
            'email_sent': email_queued  # True if queued, not necessarily sent yet
        }
        
        total_time = (time.time() - start_time) * 1000
        logger.info(f"Response sent in {total_time:.0f}ms (email processing in background)")
        logger.info("="*70 + "\n")
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': detector is not None,
        'requests_processed': request_counter,
        'email_queue_size': email_queue_size,
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/stats', methods=['GET'])
def stats():
    detected = len(list(Path(SNAPSHOT_DIR).glob("DETECTED_*.jpg")))
    total = len(list(Path(SNAPSHOT_DIR).glob("*.jpg")))
    
    return jsonify({
        'total_requests': request_counter,
        'detections': detected,
        'total_images': total,
        'email_queue_size': email_queue_size
    }), 200

@app.route('/test', methods=['GET'])
def test():
    return jsonify({
        'status': 'Server running',
        'model_loaded': detector is not None
    }), 200

# ==================== MAIN ====================

def main():
    parser = argparse.ArgumentParser(description='YOLO Inference Server v4.1')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("ESP32-CAM YOLO Inference Server v4.1 - TIMEOUT FIX")
    print("="*70)
    print(f"Model: {MODEL_PATH}")
    print(f"Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Server: http://{args.host}:{args.port}")
    print(f"Email Alerts: {'ENABLED (BACKGROUND)' if ENABLE_EMAIL_ALERTS else 'DISABLED'}")
    if ENABLE_EMAIL_ALERTS:
        print(f"Email To: {EMAIL_TO}")
        print(f"Email Cooldown: {EMAIL_COOLDOWN_SECONDS}s")
    print("="*70 + "\n")
    
    logger.info("Initializing detector...")
    if not initialize_detector():
        print("\nFailed to initialize detector")
        return
    
    print("Server ready\n")
    print("Endpoints:")
    print("  POST /infer  - Main inference (fast response, email in background)")
    print("  GET  /health - Health check")
    print("  GET  /stats  - Statistics")
    print("  GET  /test   - Test endpoint")
    print("="*70 + "\n")
    
    app.run(host=args.host, port=args.port, debug=False, threaded=True)

if __name__ == '__main__':
    main()
