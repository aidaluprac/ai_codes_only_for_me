import cv2
import numpy as np

# Initialize video capture with input video file
cap = cv2.VideoCapture('Sample.mp4')

# Check if video opened successfully
if not cap.isOpened():
    print("Error: Could not open video file")
    exit()

# Main processing loop
while True:
    # Read frame from video
    ret, frame = cap.read()
    
    # If frame not read properly, break
    if not ret:
        break
    
    # Resize frame for uniform display
    frame = cv2.resize(frame, (300, 200))
    
    # 1. Original
    original = frame.copy()
    
    # 2. Grayscale Filter
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_colored = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    # 3. Blur Filter
    blurred = cv2.GaussianBlur(frame, (15, 15), 0)
    
    # Add text labels to each frame
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    color = (255, 255, 255)
    thickness = 2
    
    cv2.putText(original, 'Original', (10, 25), font, font_scale, color, thickness)
    cv2.putText(gray_colored, 'Grayscale', (10, 25), font, font_scale, color, thickness)
    cv2.putText(blurred, 'Blurred', (10, 25), font, font_scale, color, thickness)
    
    # Combine frames for display (1x3 row)
    combined = np.hstack((original, gray_colored, blurred))
    
    # Display the combined frame
    cv2.imshow('Video Processing Filters', combined)
    
    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
