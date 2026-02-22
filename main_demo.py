import cv2
import numpy as np
import argparse
from ultralytics import YOLO
import time

model = YOLO("yolov8n.pt")

# Colors
RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 255, 255)

traffic_light = RED
ambulance_detected = False
ambulance_frame_count = 0

# YOLO class IDs: 5 = bus, 7 = truck (we'll treat these as ambulances for demo)
AMBULANCE_CLASSES = [5, 7]  # bus and truck
VEHICLE_CLASSES = [2, 3]     # car, motorcycle

def draw_traffic_light(frame, is_green):
    """Draw a realistic traffic light on the frame"""
    # Traffic light background
    cv2.rectangle(frame, (20, 20), (80, 140), (50, 50, 50), -1)
    cv2.rectangle(frame, (20, 20), (80, 140), WHITE, 2)
    
    # Red light
    red_color = (0, 0, 100) if is_green else RED
    cv2.circle(frame, (50, 50), 20, red_color, -1)
    
    # Yellow light
    cv2.circle(frame, (50, 80), 20, (0, 100, 100), -1)
    
    # Green light
    green_color = GREEN if is_green else (0, 100, 0)
    cv2.circle(frame, (50, 110), 20, green_color, -1)
    
    # Label
    status = "GREEN - AMBULANCE PRIORITY" if is_green else "RED - NORMAL"
    color = GREEN if is_green else RED
    cv2.putText(frame, status, (90, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def draw_ambulance_alert(frame, eta="2 mins", distance="0.5 km"):
    """Draw ambulance alert banner"""
    h, w = frame.shape[:2]
    
    # Alert banner at top
    cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 150), -1)
    cv2.putText(frame, "EMERGENCY VEHICLE DETECTED - PRIORITY MODE ACTIVE", 
                (w//2 - 300, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(frame, f"ETA to Hospital: {eta} | Distance: {distance}", 
                (w//2 - 150, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)

def draw_stats(frame, vehicle_count, ambulance_count):
    """Draw statistics panel"""
    h, w = frame.shape[:2]
    
    # Stats panel at bottom
    cv2.rectangle(frame, (0, h-80), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, f"Vehicles Detected: {vehicle_count}", (20, h-50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    cv2.putText(frame, f"Emergency Vehicles: {ambulance_count}", (20, h-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW if ambulance_count > 0 else WHITE, 2)
    cv2.putText(frame, "AmbuRouteAI - Smart Traffic Control", (w-350, h-35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)

def process_frame(frame):
    """Process frame and detect vehicles/ambulances"""
    global ambulance_detected, ambulance_frame_count
    
    results = model(frame, verbose=False)
    vehicle_count = 0
    ambulance_count = 0
    
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            if class_id in AMBULANCE_CLASSES and confidence > 0.5:
                # Detected "ambulance" (bus/truck for demo)
                ambulance_count += 1
                ambulance_detected = True
                ambulance_frame_count = 30  # Keep alert for 30 frames
                
                # Draw red box with flashing effect
                color = RED if (int(time.time() * 4) % 2 == 0) else YELLOW
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
                
                # Label
                label = "AMBULANCE DETECTED!"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x1, y1-30), (x1+tw+10, y1), RED, -1)
                cv2.putText(frame, label, (x1+5, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
                
            elif class_id in VEHICLE_CLASSES and confidence > 0.4:
                # Regular vehicle
                vehicle_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
    
    # Decrease ambulance frame counter
    if ambulance_frame_count > 0:
        ambulance_frame_count -= 1
    else:
        ambulance_detected = False
    
    return vehicle_count, ambulance_count

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AmbuRouteAI - Smart Traffic Signal Control")
    parser.add_argument("-p", "--path", type=str, help="Path to video file (MP4)")
    parser.add_argument("-l", "--live", action="store_true", help="Use live webcam feed")
    args = parser.parse_args()

    if args.live:
        cap = cv2.VideoCapture(0)
    elif args.path:
        cap = cv2.VideoCapture(args.path)
    else:
        print("Error: Please provide either -p/--path for video or -l/--live for webcam.")
        exit(1)

    print("\n" + "="*60)
    print("  AmbuRouteAI - Smart Traffic Signal Control System")
    print("="*60)
    print("  Press 'q' to quit")
    print("  Detecting emergency vehicles (buses/trucks for demo)...")
    print("="*60 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            # Loop video for continuous demo
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Process frame
        vehicle_count, ambulance_count = process_frame(frame)
        
        # Draw UI elements
        is_priority_mode = ambulance_detected or ambulance_frame_count > 0
        
        if is_priority_mode:
            draw_ambulance_alert(frame)
            
        draw_traffic_light(frame, is_priority_mode)
        draw_stats(frame, vehicle_count, ambulance_count)
        
        # Console output when ambulance detected
        if ambulance_count > 0:
            print(f"🚑 AMBULANCE DETECTED! Traffic light → GREEN | Vehicles on road: {vehicle_count}")

        # Show frame
        cv2.imshow("AmbuRouteAI - Smart Traffic Control", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDemo ended.")
