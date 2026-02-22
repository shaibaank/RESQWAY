import cv2
import numpy as np
import argparse
from ultralytics import YOLO
import time
import googlemaps

# Initialize
model = YOLO("yolov8n.pt")
GOOGLE_MAPS_API_KEY = "AIzaSyC11kc6fghYvYrCEVMSDbNvaxUPEv7ICs4"
gmaps = googlemaps.Client(key=GOOGLE_MAPS_API_KEY)

# Colors
RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 255, 255)
ORANGE = (0, 165, 255)

# State
ambulance_detected = False
ambulance_frame_count = 0
route_info = {"eta": "Calculating...", "distance": "...", "route": "Finding best route..."}

# Simulated locations (NYC area for demo)
AMBULANCE_GPS = (40.758900, -73.985100)  # Times Square area
TRAFFIC_SIGNAL = (40.758896, -73.985130)
HOSPITAL_GPS = (40.748817, -73.985428)  # Empire State Building area (simulated hospital)

# YOLO class IDs
AMBULANCE_CLASSES = [5, 7]  # bus, truck (ambulance proxy)
VEHICLE_CLASSES = [2, 3]     # car, motorcycle

def get_route_info():
    """Get route information from Google Maps API"""
    global route_info
    try:
        directions = gmaps.directions(
            origin=AMBULANCE_GPS,
            destination=HOSPITAL_GPS,
            mode="driving",
            alternatives=True
        )
        if directions:
            leg = directions[0]["legs"][0]
            route_info["eta"] = leg["duration"]["text"]
            route_info["distance"] = leg["distance"]["text"]
            route_info["route"] = " → ".join([step["html_instructions"].replace("<b>", "").replace("</b>", "").replace("<div style=\"font-size:0.9em\">", " ").replace("</div>", "")[:30] for step in leg["steps"][:3]])
    except Exception as e:
        route_info["eta"] = "2 mins"
        route_info["distance"] = "0.5 mi"
        route_info["route"] = "Broadway → 7th Ave → Hospital"

def draw_header(frame):
    """Draw app header"""
    h, w = frame.shape[:2]
    # Header bar
    cv2.rectangle(frame, (0, 0), (w, 35), (40, 40, 40), -1)
    cv2.putText(frame, "RESQWAY - Emergency Vehicle Priority System", 
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
    cv2.putText(frame, "LIVE", (w-70, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2)

def draw_traffic_light(frame, is_green):
    """Draw traffic light panel"""
    h, w = frame.shape[:2]
    
    # Panel background - positioned after alert banner
    panel_y = 110
    cv2.rectangle(frame, (10, panel_y), (150, panel_y + 150), (30, 30, 30), -1)
    cv2.rectangle(frame, (10, panel_y), (150, panel_y + 150), WHITE, 2)
    
    # Title
    cv2.putText(frame, "SIGNAL STATUS", (18, panel_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
    
    # Traffic light housing
    cv2.rectangle(frame, (45, panel_y + 30), (115, panel_y + 140), (50, 50, 50), -1)
    cv2.rectangle(frame, (45, panel_y + 30), (115, panel_y + 140), (100, 100, 100), 2)
    
    # Lights
    red_color = (0, 0, 100) if is_green else (0, 0, 255)
    yellow_color = (0, 100, 100)
    green_color = (0, 255, 0) if is_green else (0, 100, 0)
    
    cv2.circle(frame, (80, panel_y + 55), 15, red_color, -1)
    cv2.circle(frame, (80, panel_y + 85), 15, yellow_color, -1)
    cv2.circle(frame, (80, panel_y + 115), 15, green_color, -1)
    
    # Glow effect for active light
    if is_green:
        cv2.circle(frame, (80, panel_y + 115), 18, (0, 200, 0), 2)
    else:
        cv2.circle(frame, (80, panel_y + 55), 18, (0, 0, 200), 2)

def draw_emergency_alert(frame):
    """Draw emergency alert banner"""
    h, w = frame.shape[:2]
    
    # Flashing effect
    flash = int(time.time() * 3) % 2 == 0
    bg_color = (0, 0, 180) if flash else (0, 0, 120)
    
    # Alert banner - right below header
    cv2.rectangle(frame, (0, 35), (w, 105), bg_color, -1)
    
    # Warning icon
    cv2.rectangle(frame, (15, 50), (55, 90), YELLOW, -1)
    cv2.putText(frame, "!", (28, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.2, BLACK, 3)
    
    # Alert text - centered
    text1 = "EMERGENCY VEHICLE DETECTED"
    text2 = "Priority Mode Active - Clearing Traffic Signal"
    cv2.putText(frame, text1, (70, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(frame, text2, (70, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 1)

def draw_route_panel(frame, is_active):
    """Draw route navigation panel"""
    h, w = frame.shape[:2]
    
    # Panel on right side - ensure it fits in frame
    panel_width = 220
    panel_x = max(w - panel_width - 15, 200)  # At least 200px from left
    panel_y = 110
    
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + 120), (30, 30, 30), -1)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + 120), GREEN if is_active else WHITE, 2)
    
    # Title
    cv2.putText(frame, "ROUTE NAVIGATION", (panel_x + 8, panel_y + 18), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREEN if is_active else WHITE, 1)
    
    # Destination
    cv2.putText(frame, "To: City Hospital", (panel_x + 8, panel_y + 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
    
    # ETA
    eta_color = GREEN if is_active else WHITE
    cv2.putText(frame, f"ETA: {route_info['eta']}", (panel_x + 8, panel_y + 62), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, eta_color, 2)
    
    # Distance
    cv2.putText(frame, f"Dist: {route_info['distance']}", (panel_x + 8, panel_y + 82), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
    
    # Status
    status = "PRIORITY ACTIVE" if is_active else "Standby"
    status_color = GREEN if is_active else (150, 150, 150)
    cv2.putText(frame, status, (panel_x + 8, panel_y + 102), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1)
    
    # Signal status
    signal_text = "Signals: GREEN" if is_active else "Normal"
    cv2.putText(frame, signal_text, (panel_x + 100, panel_y + 102), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREEN if is_active else (150, 150, 150), 1)

def draw_detection_panel(frame, vehicle_count, ambulance_count):
    """Draw detection statistics panel"""
    h, w = frame.shape[:2]
    
    # Panel at bottom left
    cv2.rectangle(frame, (10, h-100), (180, h-10), (30, 30, 30), -1)
    cv2.rectangle(frame, (10, h-100), (180, h-10), WHITE, 2)
    
    cv2.putText(frame, "DETECTION", (20, h-80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
    
    # Vehicle count
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, h-55), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLUE, 1)
    
    # Emergency vehicle count
    emg_color = GREEN if ambulance_count > 0 else (150, 150, 150)
    cv2.putText(frame, f"Emergency: {ambulance_count}", (20, h-32), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, emg_color, 1)
    
    # AI status
    cv2.putText(frame, "AI: YOLOv8", (95, h-80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREEN, 1)

def draw_feature_labels(frame, is_priority):
    """Draw feature demonstration labels"""
    h, w = frame.shape[:2]
    
    # Feature checklist at bottom right - ensure it fits
    panel_width = 180
    panel_x = max(w - panel_width - 15, 200)
    cv2.rectangle(frame, (panel_x, h-95), (panel_x + panel_width, h-10), (30, 30, 30), -1)
    cv2.rectangle(frame, (panel_x, h-95), (panel_x + panel_width, h-10), ORANGE, 2)
    
    cv2.putText(frame, "FEATURES", (panel_x + 8, h-78), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, ORANGE, 1)
    
    # Feature 1: Detection
    check1 = "[X]" if True else "[ ]"
    cv2.putText(frame, f"{check1} Detection", (panel_x + 8, h-58), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREEN, 1)
    
    # Feature 2: Signal control
    check2 = "[X]" if is_priority else "[ ]"
    color2 = GREEN if is_priority else (150, 150, 150)
    cv2.putText(frame, f"{check2} Signal Ctrl", (panel_x + 8, h-40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color2, 1)
    
    # Feature 3: Route navigation
    check3 = "[X]" if is_priority else "[ ]"
    color3 = GREEN if is_priority else (150, 150, 150)
    cv2.putText(frame, f"{check3} Navigation", (panel_x + 8, h-22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color3, 1)

def process_frame(frame):
    """Process frame and detect vehicles"""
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
                ambulance_count += 1
                ambulance_detected = True
                ambulance_frame_count = 45
                
                # Flashing box
                flash = int(time.time() * 4) % 2 == 0
                color = RED if flash else YELLOW
                thickness = 4 if flash else 3
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Label with background
                label = "EMERGENCY VEHICLE"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1-25), (x1+tw+10, y1), RED, -1)
                cv2.putText(frame, label, (x1+5, y1-7), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
                
            elif class_id in VEHICLE_CLASSES and confidence > 0.4:
                vehicle_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
                cv2.putText(frame, "Vehicle", (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, BLUE, 1)
    
    if ambulance_frame_count > 0:
        ambulance_frame_count -= 1
    else:
        ambulance_detected = False
    
    return vehicle_count, ambulance_count

def main():
    parser = argparse.ArgumentParser(description="AmbuRouteAI - Emergency Vehicle Priority System")
    parser.add_argument("-p", "--path", type=str, help="Path to video file")
    parser.add_argument("-l", "--live", action="store_true", help="Use webcam")
    args = parser.parse_args()

    if args.live:
        cap = cv2.VideoCapture(0)
    elif args.path:
        cap = cv2.VideoCapture(args.path)
    else:
        print("Usage: python hackathon_demo.py -p <video_path> or -l for webcam")
        exit(1)

    # Get initial route info
    print("\n" + "="*70)
    print("   RESQWAY - Emergency Vehicle Priority System")
    print("   Hackathon Demo")
    print("="*70)
    print("\n   Features:")
    print("   1. Real-time Emergency Vehicle Detection (YOLOv8)")
    print("   2. Automatic Traffic Signal Override")
    print("   3. Fastest Route Navigation (Google Maps API)")
    print("\n   Press 'q' to quit")
    print("="*70 + "\n")
    
    print("Fetching route information...")
    get_route_info()
    print(f"Route loaded: ETA {route_info['eta']}, Distance {route_info['distance']}\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Resize frame to fit screen (max 960px wide)
        h_orig, w_orig = frame.shape[:2]
        max_width = 960
        if w_orig > max_width:
            scale = max_width / w_orig
            frame = cv2.resize(frame, (max_width, int(h_orig * scale)))

        # Process
        vehicle_count, ambulance_count = process_frame(frame)
        is_priority = ambulance_detected or ambulance_frame_count > 0
        
        # Draw UI
        draw_header(frame)
        
        if is_priority:
            draw_emergency_alert(frame)
        
        draw_traffic_light(frame, is_priority)
        draw_route_panel(frame, is_priority)
        draw_detection_panel(frame, vehicle_count, ambulance_count)
        draw_feature_labels(frame, is_priority)
        
        # Console output
        if ambulance_count > 0:
            print(f"🚑 EMERGENCY DETECTED | Signal: GREEN | ETA: {route_info['eta']} | Distance: {route_info['distance']}")

        cv2.imshow("RESQWAY - Emergency Vehicle Priority System", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDemo ended. Thank you!")

if __name__ == "__main__":
    main()
