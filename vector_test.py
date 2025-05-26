import cv2
import numpy as np
import sys
import os
from auto_canny import auto_canny
from skimage.morphology import skeletonize

def nothing(x): pass

if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
    print("Usage: python outline_viewer.py path_to_image")
    sys.exit(1)

img_path = sys.argv[1]
orig = cv2.imread(img_path)
gray_orig = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

# Resize image to a max width if it's too large
max_width = 800
scale = min(1.0, max_width / orig.shape[1])
orig = cv2.resize(orig, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
gray_orig = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

# Setup window + sliders
cv2.namedWindow('Outline Preview', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Outline Preview', 1600, 800)

cv2.createTrackbar('Blur', 'Outline Preview', 3, 20, nothing)
cv2.createTrackbar('Dilation', 'Outline Preview', 1, 10, nothing)
cv2.createTrackbar('Morph', 'Outline Preview', 1, 20, nothing)
cv2.createTrackbar('Sigma x100', 'Outline Preview', 33, 100, nothing)  # actual = val / 100

while True:
    blur_val = cv2.getTrackbarPos('Blur', 'Outline Preview')
    blur_val = blur_val if blur_val % 2 == 1 else blur_val + 1 or 3
    dilate_iter = cv2.getTrackbarPos('Dilation', 'Outline Preview')
    morph_size = cv2.getTrackbarPos('Morph', 'Outline Preview')
    sigma_val = cv2.getTrackbarPos('Sigma x100', 'Outline Preview') / 100.0
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_size, morph_size))

    blurred = cv2.GaussianBlur(gray_orig, (blur_val, blur_val), 0)
    edges = auto_canny(blurred, sigma=sigma_val)
    dilated = cv2.dilate(edges, None, iterations=dilate_iter)
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, morph_kernel)
    skeleton = skeletonize(closed // 255, method='lee').astype(np.uint8) * 255
    closed = skeleton
    # Final contour output
    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
   # contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = np.ones_like(gray_orig) * 255
    cv2.drawContours(outline, contours, -1, (0), 1)

    # Resize both for preview
    closed_large = cv2.resize(closed, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
    outline_large = cv2.resize(outline, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)

    # Stack side-by-side (convert to 3 channels for stacking)
    closed_bgr = cv2.cvtColor(closed_large, cv2.COLOR_GRAY2BGR)
    outline_bgr = cv2.cvtColor(outline_large, cv2.COLOR_GRAY2BGR)
    combined = np.hstack((closed_bgr, outline_bgr))

    cv2.imshow('Outline Preview', combined)

    key = cv2.waitKey(1)
    if key == 27:
        break
    elif key == ord('s'):
        cv2.imwrite("outlined_result.png", outline)
        print("Saved as outlined_result.png")

cv2.destroyAllWindows()
