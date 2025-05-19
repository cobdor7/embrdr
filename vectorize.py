import argparse
import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, MultiPolygon
import matplotlib.pyplot as plt


def clean_contour(cnt, simplify_ratio=0.003, min_area=30):
    """
    Simplify and validate a contour using Shapely. Ensures it’s a closed, valid polygon.
    Returns a cleaned contour as a NumPy array or None if invalid.
    """
    cnt = cnt.squeeze()
    if len(cnt.shape) != 2 or len(cnt) < 3:
        return None

    # Remove duplicate points
    _, idx = np.unique(cnt, axis=0, return_index=True)
    cnt = cnt[np.sort(idx)]

    # Simplify contour
    epsilon = simplify_ratio * cv2.arcLength(cnt, True)
    cnt = cv2.approxPolyDP(cnt, epsilon, True)
    cnt = cnt.squeeze()

    # Ensure it's closed
    if not np.array_equal(cnt[0], cnt[-1]):
        cnt = np.vstack([cnt, cnt[0]])

    if len(cnt) < 3:
        return None

    # Build and fix polygon
    poly = Polygon(cnt)
    if not poly.is_valid:
        poly = poly.buffer(0)

    # Handle MultiPolygon
    if isinstance(poly, MultiPolygon):
        polys = [p for p in poly.geoms if p.is_valid and not p.is_empty]
        if not polys:
            return None
        poly = max(polys, key=lambda p: p.area)

    if poly.is_empty or not poly.is_valid or poly.area < min_area:
        return None

    return np.array(poly.exterior.coords, dtype=np.int32)


def image_to_contours(image_source,
                      simplify_ratio=0.003,
                      min_area=30):
    """
    Extracts closed, simplified contours per color from a reduced-color image.
    image_source can be a file path or a file-like object (BytesIO).
    Returns (image_np, contours_by_color)
    """
    # load image
    img = Image.open(image_source).convert("RGB")
    img = img.resize((128, 128), Image.LANCZOS)
    img_np = np.array(img)

    contours_by_color = []
    unique_colors = np.unique(img_np.reshape(-1, 3), axis=0)

    for color in unique_colors:
        mask = np.all(img_np == color, axis=-1).astype(np.uint8) * 255

        # Smooth pixel edges for better contours
        mask = cv2.GaussianBlur(mask, (3, 3), 0)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = []
        for cnt in contours:
            cleaned = clean_contour(cnt,
                                    simplify_ratio=simplify_ratio,
                                    min_area=min_area)
            if cleaned is not None:
                valid_contours.append(cleaned.reshape(-1, 1, 2))

        if valid_contours:
            contours_by_color.append((tuple(color), valid_contours))

    return img_np, contours_by_color


def plot_contours(img_np, contours_by_color):
    """
    Display contours over the image using matplotlib.
    """
    plt.figure(figsize=(6, 6))
    plt.imshow(img_np)
    for color, contours in contours_by_color:
        for cnt in contours:
            cnt = cnt.squeeze()
            if len(cnt.shape) == 2:
                plt.plot(cnt[:, 0], cnt[:, 1], linewidth=1, label=str(color))
    plt.axis("off")
    plt.title("Vectorized Contours")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="Path to reduced-color image (from step 1)")
    parser.add_argument("--simplify", type=float, default=0.003,
                        help="Simplification ratio for approxPolyDP")
    parser.add_argument("--min-area", type=float, default=30,
                        help="Minimum polygon area to keep")
    args = parser.parse_args()

    img_np, contours_by_color = image_to_contours(
        args.file,
        simplify_ratio=args.simplify,
        min_area=args.min_area
    )
    plot_contours(img_np, contours_by_color)


if __name__ == "__main__":
    main()
