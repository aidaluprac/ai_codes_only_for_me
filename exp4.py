import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = cv2.imread('image.png')

# Check if image is loaded
if image is None:
    print("Error: Could not load image")
    exit()

# Convert BGR to RGB for matplotlib display
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 1. Convert to Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 2. Apply Blurring (Gaussian Blur with 5x5 kernel)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# 3. Edge Detection using Canny (50-150 thresholds)
edges = cv2.Canny(gray, 50, 150)

# Create subplot layout (2x2)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Display Original Image (top-left)
axes[0, 0].imshow(image_rgb)
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

# Display Grayscale Image (top-right)
axes[0, 1].imshow(gray, cmap='gray')
axes[0, 1].set_title('Grayscale Image')
axes[0, 1].axis('off')

# Display Blurred Image (bottom-left)
axes[1, 0].imshow(blurred, cmap='gray')
axes[1, 0].set_title('Blurred Image (Kernel 5x5)')
axes[1, 0].axis('off')

# Display Edge Detection (bottom-right)
axes[1, 1].imshow(edges, cmap='gray')
axes[1, 1].set_title('Edge Detection (50-150)')
axes[1, 1].axis('off')

# Adjust layout and display
plt.tight_layout()
plt.show()

# Save processed images
cv2.imwrite('grayscale_output.jpg', gray)
cv2.imwrite('blurred_output.jpg', blurred)
cv2.imwrite('edges_output.jpg', edges)

print("Image processing completed. Results saved and displayed.")
