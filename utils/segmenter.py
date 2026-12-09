"""Segmentation of Balinese script images into ordered aksara & pengangge crops."""

import cv2
import numpy as np


def _filter_noise_components(th_mask: np.ndarray) -> np.ndarray:
    """Remove isolated dust specks while preserving valid diacritics like Cecek/Bisah."""
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(th_mask)
    if num_lbl <= 1:
        return th_mask

    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_lbl)]
    max_area = max(areas) if areas else 0
    # Keep components >= 1% of largest component (or >= 15 px if small image)
    min_area = max(14, int(max_area * 0.012))

    clean = np.zeros_like(th_mask)
    for i in range(1, num_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area >= min_area or max(cw, ch) >= max(12, int(np.sqrt(max_area) * 0.18)):
            clean[labels == i] = 255

    if np.count_nonzero(clean) == 0:
        return th_mask
    return clean


def _split_wide_box(mask: np.ndarray, x: int, y: int, w: int, h: int, est_h: float):
    """Split an overly wide component along deep vertical projection valleys."""
    if w / max(h, 1) <= 2.75 or w <= 2.6 * est_h:
        return [(x, y, w, h)]

    sub = (mask[y : y + h, x : x + w] > 0).astype(np.int32)
    col_sum = sub.sum(axis=0).astype(np.float32)
    # Smooth slightly to ignore single-pixel noise
    kernel = np.ones(5, dtype=np.float32) / 5.0
    smooth = np.convolve(col_sum, kernel, mode="same")
    peak = float(smooth.max()) if smooth.size else 0.0
    if peak <= 0:
        return [(x, y, w, h)]

    # Search for deepest valley in the middle region
    margin = max(int(est_h * 0.65), int(w * 0.20))
    if w <= 2 * margin:
        return [(x, y, w, h)]

    mid_slice = smooth[margin : w - margin]
    if mid_slice.size == 0:
        return [(x, y, w, h)]

    min_idx = int(np.argmin(mid_slice)) + margin
    if smooth[min_idx] <= 0.16 * peak:
        left_boxes = _split_wide_box(mask, x, y, min_idx, h, est_h)
        right_boxes = _split_wide_box(mask, x + min_idx, y, w - min_idx, h, est_h)
        # Tighten Y-bounds on split pieces
        refined = []
        for bx, by, bw, bh in left_boxes + right_boxes:
            piece = mask[by : by + bh, bx : bx + bw]
            pys, pxs = np.where(piece > 0)
            if len(pxs) > 0:
                refined.append((
                    bx + int(pxs.min()),
                    by + int(pys.min()),
                    int(pxs.max() - pxs.min() + 1),
                    int(pys.max() - pys.min() + 1),
                ))
        if refined:
            return refined

    return [(x, y, w, h)]


def _merge_dot_pairs_and_fragments(boxes, est_h: float):
    """Merge vertically aligned dots (e.g. Bisah ':') and tiny interior stroke fragments."""
    if len(boxes) <= 1:
        return boxes

    boxes = sorted(boxes, key=lambda b: b[0])
    used = [False] * len(boxes)
    merged = []

    for i in range(len(boxes)):
        if used[i]:
            continue
        x1, y1, w1, h1 = boxes[i]
        # Check if another small box is vertically aligned with box i (Bisah ':')
        if h1 < 0.48 * est_h and w1 < 0.48 * est_h:
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                x2, y2, w2, h2 = boxes[j]
                if x2 > x1 + max(w1, w2) + 0.18 * est_h:
                    break
                if h2 < 0.48 * est_h and w2 < 0.48 * est_h:
                    overlap_x = min(x1 + w1, x2 + w2) - max(x1, x2)
                    v_gap = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
                    if overlap_x >= 0.25 * min(w1, w2) and v_gap < 0.75 * est_h:
                        nx1 = min(x1, x2)
                        ny1 = min(y1, y2)
                        nx2 = max(x1 + w1, x2 + w2)
                        ny2 = max(y1 + h1, y2 + h2)
                        x1, y1, w1, h1 = nx1, ny1, nx2 - nx1, ny2 - ny1
                        used[j] = True
                        break
        used[i] = True
        merged.append((x1, y1, w1, h1))

    return merged


def _make_padded_crop(img_bgr: np.ndarray, box, pad_ratio_x=0.18, pad_ratio_y=0.22):
    """Extract a crop around bbox with white padding so CNN sees natural margins."""
    H, W = img_bgr.shape[:2]
    x, y, w, h = box
    px = max(6, int(w * pad_ratio_x))
    py = max(6, int(h * pad_ratio_y))

    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(W, x + w + px)
    y2 = min(H, y + h + py)
    crop = img_bgr[y1:y2, x1:x2]

    # If clipped at image border, pad evenly to white
    pad_l = max(0, px - x)
    pad_t = max(0, py - y)
    pad_r = max(0, (x + w + px) - W)
    pad_b = max(0, (y + h + py) - H)
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
    return crop


def segment_image(img_bgr: np.ndarray, clean_mask: np.ndarray, mode: str = "auto"):
    """Segment image into ordered Balinese symbol boxes with spatial roles.

    Args:
        img_bgr: Original BGR image (or clean normalized BGR).
        clean_mask: Binary foreground mask (255 = ink).
        mode: 'single' for forced 1-aksara prediction, 'auto' for word/sentence segmentation.

    Returns:
        List of dicts: {
            'bbox': (x, y, w, h),
            'crop': BGR ndarray,
            'role': 'MAIN' | 'ABOVE' | 'BELOW' | 'LEFT' | 'RIGHT',
            'space_before': bool,
            'newline_before': bool,
        }
    """
    H, W = img_bgr.shape[:2]
    refined_mask = _filter_noise_components(clean_mask)

    ys, xs = np.where(refined_mask > 0)
    if len(xs) == 0:
        return [{
            "bbox": (0, 0, W, H),
            "crop": img_bgr,
            "role": "MAIN",
            "space_before": False,
            "newline_before": False,
        }]

    if mode == "single":
        gx1, gy1, gx2, gy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        box = (gx1, gy1, gx2 - gx1, gy2 - gy1)
        return [{
            "bbox": box,
            "crop": img_bgr,  # Keep full frame for single-character TTA (orig + bbox views)
            "role": "MAIN",
            "space_before": False,
            "newline_before": False,
        }]

    # Extract raw connected components
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(refined_mask)
    raw_boxes = []
    for i in range(1, num_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        raw_boxes.append((bx, by, bw, bh))

    if len(raw_boxes) <= 1:
        # Check if single wide touching block (e.g. connected letters without spaces)
        if len(raw_boxes) == 1:
            bx, by, bw, bh = raw_boxes[0]
            split = _split_wide_box(refined_mask, bx, by, bw, bh, float(bh))
            if len(split) == 1:
                return [{
                    "bbox": raw_boxes[0],
                    "crop": img_bgr,
                    "role": "MAIN",
                    "space_before": False,
                    "newline_before": False,
                }]
            raw_boxes = split

    # Estimate main character height from upper 70th percentile of component heights
    heights = sorted([b[3] for b in raw_boxes])
    est_h = float(heights[int(0.7 * (len(heights) - 1))]) if heights else float(H * 0.5)
    est_h = max(est_h, 16.0)

    # Split touching wide components
    split_boxes = []
    for bx, by, bw, bh in raw_boxes:
        split_boxes.extend(_split_wide_box(refined_mask, bx, by, bw, bh, est_h))

    # Merge vertically aligned dots (Bisah)
    boxes = _merge_dot_pairs_and_fragments(split_boxes, est_h)

    # If everything collapsed to 1 box, return full image cleanly
    if len(boxes) == 1:
        return [{
            "bbox": boxes[0],
            "crop": img_bgr,
            "role": "MAIN",
            "space_before": False,
            "newline_before": False,
        }]

    # Group boxes into horizontal lines
    # First identify tall/major boxes to establish line centers cleanly
    major_boxes = [b for b in boxes if b[3] >= 0.52 * est_h]
    if not major_boxes:
        major_boxes = boxes

    major_sorted = sorted(major_boxes, key=lambda b: b[1] + b[3] * 0.5)
    lines = []  # Each line: {'y1':, 'y2':, 'boxes': []}
    for b in major_sorted:
        cy = b[1] + b[3] * 0.5
        placed = False
        for ln in lines:
            l_cy = (ln["y1"] + ln["y2"]) * 0.5
            l_h = max(ln["y2"] - ln["y1"], est_h)
            if abs(cy - l_cy) <= 0.85 * l_h:
                ln["y1"] = min(ln["y1"], b[1])
                ln["y2"] = max(ln["y2"], b[1] + b[3])
                ln["boxes"].append(b)
                placed = True
                break
        if not placed:
            lines.append({"y1": b[1], "y2": b[1] + b[3], "boxes": [b]})

    # Assign small non-major boxes (diacritics) to nearest line
    major_set = set(major_boxes)
    for b in boxes:
        if b in major_set:
            continue
        cy = b[1] + b[3] * 0.5
        best_ln = min(lines, key=lambda ln: abs(cy - (ln["y1"] + ln["y2"]) * 0.5))
        best_ln["boxes"].append(b)

    ordered_segments = []
    for line_idx, ln in enumerate(lines):
        # Baseline band from major boxes in this line
        ln_majors = [b for b in ln["boxes"] if b[3] >= 0.52 * est_h] or ln["boxes"]
        band_y1 = float(np.median([b[1] for b in ln_majors]))
        band_y2 = float(np.median([b[1] + b[3] for b in ln_majors]))
        band_h = max(band_y2 - band_y1, est_h)

        anchors = []
        satellites = []
        for b in ln["boxes"]:
            bx, by, bw, bh = b
            cy = by + bh * 0.5
            if bh < 0.62 * band_h and cy < band_y1 + 0.08 * band_h:
                satellites.append((b, "ABOVE"))
            elif bh < 0.65 * band_h and cy > band_y2 - 0.08 * band_h:
                satellites.append((b, "BELOW"))
            else:
                anchors.append(b)

        if not anchors:
            anchors = [b for b, _ in satellites]
            satellites = []

        anchors.sort(key=lambda b: b[0])

        # Compute word-space threshold from lower-percentile inter-character gaps
        gaps = [anchors[k][0] - (anchors[k - 1][0] + anchors[k - 1][2]) for k in range(1, len(anchors))]
        pos_gaps = [g for g in gaps if g > 0]
        if pos_gaps:
            char_gap = float(np.percentile(pos_gaps, 30))
            space_thresh = max(band_h * 0.48, char_gap * 1.9)
        else:
            space_thresh = band_h * 0.48

        # Attach satellites to nearest horizontal anchor
        anchor_children = {idx: [] for idx in range(len(anchors))}
        for sb, role in satellites:
            scx = sb[0] + sb[2] * 0.5
            best_idx = 0
            best_dist = float("inf")
            for idx, ab in enumerate(anchors):
                ax1, _, aw, _ = ab
                ax2 = ax1 + aw
                # Prefer anchor whose X-span covers satellite center
                if ax1 - 0.1 * band_h <= scx <= ax2 + 0.1 * band_h:
                    dist = abs(scx - (ax1 + aw * 0.5)) * 0.25
                else:
                    dist = min(abs(scx - ax1), abs(scx - ax2))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            anchor_children[best_idx].append((sb, role))

        for idx, ab in enumerate(anchors):
            is_new_line = (line_idx > 0 and idx == 0)
            has_space = False
            if idx > 0:
                gap = ab[0] - (anchors[idx - 1][0] + anchors[idx - 1][2])
                if gap > space_thresh:
                    has_space = True

            # Determine role heuristic for narrow anchor (Taleng/Tedong/Adeg/Bisah)
            bx, by, bw, bh = ab
            role = "MAIN"
            if bw < 0.42 * band_h and bh >= 0.45 * band_h:
                role = "SIDE"

            ordered_segments.append({
                "bbox": ab,
                "crop": _make_padded_crop(img_bgr, ab),
                "role": role,
                "space_before": has_space,
                "newline_before": is_new_line,
            })

            # Append attached ABOVE/BELOW pengangge immediately after the anchor
            for sb, srole in sorted(anchor_children[idx], key=lambda item: (item[1], item[0][0])):
                ordered_segments.append({
                    "bbox": sb,
                    "crop": _make_padded_crop(img_bgr, sb, pad_ratio_x=0.35, pad_ratio_y=0.35),
                    "role": srole,
                    "space_before": False,
                    "newline_before": False,
                })

    return ordered_segments
