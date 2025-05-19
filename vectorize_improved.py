import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

def clean_and_merge(contours, simplify_ratio, min_area, union_simplify):
    # Convert each contour to a shapely poly
    polys = []
    for cnt in contours:
        coords = cnt.squeeze()
        if len(coords) < 3: 
            continue
        poly = Polygon(coords)
        if poly.is_valid and poly.area >= min_area:
            polys.append(poly)
    if not polys:
        return []

    # Union all together
    merged = unary_union(polys)
    if isinstance(merged, Polygon):
        merged = [merged]
    else:
        # keep only large pieces
        merged = [p for p in merged.geoms if p.area >= min_area]

    # Simplify each unioned polygon
    out = []
    for poly in merged:
        # drop holes and simplify boundary
        simplified = Polygon(poly.exterior.coords).simplify(union_simplify, preserve_topology=True)
        coords = np.array(simplified.exterior.coords, dtype=np.int32)
        if len(coords) >= 3:
            # ensure closed
            if not np.array_equal(coords[0], coords[-1]):
                coords = np.vstack([coords, coords[0]])
            out.append(coords.reshape(-1, 1, 2))
    return out

def image_to_contours_improved(image_source,
                               simplify_ratio=0.003,
                               union_simplify=2.0,
                               min_area=100,
                               morph_ksize=5):
    """
    For each color region:
      - threshold & blur
      - morphological closing to bridge small gaps
      - find raw contours
      - clean + union + simplify into 1–n final contours
    """
    img = Image.open(image_source).convert("RGB").resize((128,128), Image.LANCZOS)
    img_np = np.array(img)
    unique_colors = np.unique(img_np.reshape(-1,3), axis=0)

    all_contours = []
    for color in unique_colors:
        # build binary mask
        mask = (np.all(img_np==color, axis=-1)*255).astype(np.uint8)

        # smooth mask + close small holes
        mask = cv2.GaussianBlur(mask, (3,3), 0)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_ksize, morph_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # get all raw contours
        raw_cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        # merge and simplify
        final_cnts = clean_and_merge(raw_cnts,
                                     simplify_ratio=simplify_ratio,
                                     min_area=min_area,
                                     union_simplify=union_simplify)

        if final_cnts:
            all_contours.append((tuple(color), final_cnts))

    return img_np, all_contours
