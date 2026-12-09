import base64
import cv2
import numpy as np
from PIL import Image


def load_bgr_image(source) -> np.ndarray:
    """Load an OpenCV BGR image from a file path, bytes, base64 data URL, or ndarray."""
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        return source.copy()

    if isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Gagal mendekode data gambar.")
        return img

    if isinstance(source, str):
        if source.startswith("data:image") or ";base64," in source:
            b64_part = source.split(",", 1)[1]
            raw = base64.b64decode(b64_part)
            return load_bgr_image(raw)
        img = cv2.imread(source)
        if img is None:
            # Fallback via PIL for uncommon formats
            pil_img = Image.open(source).convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img

    raise TypeError(f"Unsupported image source type: {type(source)}")


def normalize_illumination_and_mask(img_bgr: np.ndarray):
    """Normalize lighting, remove tiny specks, and produce clean ink RGB + binary mask.

    Returns:
        clean_rgb: RGB uint8 image with normalized ink on pure white background.
        clean_mask: Binary uint8 mask (255 = foreground ink, 0 = background).
        norm_gray: Illumination-normalized grayscale image (ink dark, paper bright).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Auto-detect light-on-dark (inverted) images such as chalkboards/dark UI
    border_pixels = np.concatenate([
        gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
    ])
    if float(np.median(border_pixels)) < 110.0 and float(np.mean(gray)) < 120.0:
        gray = 255 - gray

    # Estimate smooth paper background via large median blur
    k = max(21, (min(h, w) // 5) | 1)
    k = min(k, 101)
    bg = cv2.medianBlur(gray, k)
    norm_gray = np.clip(
        (gray.astype(np.float32) / (bg.astype(np.float32) + 1.0)) * 255.0,
        0,
        255,
    ).astype(np.uint8)

    # Otsu threshold on illumination-normalized grayscale
    _, th_otsu = cv2.threshold(norm_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Check if paper is very clean or has faint shadows (if Otsu picks > 45% foreground, use stricter threshold)
    fg_ratio = float(np.count_nonzero(th_otsu)) / float(h * w)
    if fg_ratio > 0.45:
        th = cv2.adaptiveThreshold(
            norm_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
        )
    else:
        th = th_otsu

    # Remove tiny dust/specks via connected components
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(th)
    min_area = max(12, int(h * w * 0.0006))
    clean_mask = np.zeros_like(th)
    for i in range(1, num_lbl):
        area = stats[i, cv2.CC_STAT_AREA]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        # Keep if sufficiently large or part of a thin stroke
        if area >= min_area or max(cw, ch) >= max(10, int(min(h, w) * 0.04)):
            clean_mask[labels == i] = 255

    # Fallback if mask ended up empty (e.g. very faint drawing)
    if np.count_nonzero(clean_mask) == 0:
        clean_mask = th

    # Reconstruct clean RGB keeping soft anti-aliased ink edges on white background
    dil = cv2.dilate(clean_mask, np.ones((5, 5), np.uint8))
    clean_gray = np.where(dil > 0, norm_gray, 255).astype(np.uint8)
    clean_rgb = cv2.cvtColor(clean_gray, cv2.COLOR_GRAY2RGB)

    return clean_rgb, clean_mask, norm_gray


def build_tta_views(crop_bgr: np.ndarray, target_size=(224, 224), fast: bool = False):
    """Build a list of preprocessed float32 [0,1] views for Test-Time Augmentation."""
    orig_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    clean_rgb, clean_mask, _ = normalize_illumination_and_mask(crop_bgr)

    v_orig = cv2.resize(orig_rgb, target_size).astype(np.float32) / 255.0
    v_clean = cv2.resize(clean_rgb, target_size).astype(np.float32) / 255.0

    views = [v_orig, v_clean]

    ys, xs = np.where(clean_mask > 0)
    if len(xs) > 0:
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        ink_crop = clean_rgb[y1:y2, x1:x2]
        ch, cw = ink_crop.shape[:2]

        # Standard padded view (~18% horizontal, ~24% vertical)
        pw1, ph1 = max(4, int(cw * 0.18)), max(4, int(ch * 0.24))
        p1 = cv2.copyMakeBorder(ink_crop, ph1, ph1, pw1, pw1, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        views.append(cv2.resize(p1, target_size).astype(np.float32) / 255.0)

        if not fast:
            # Slightly wider padded view
            pw2, ph2 = max(6, int(cw * 0.28)), max(6, int(ch * 0.30))
            p2 = cv2.copyMakeBorder(ink_crop, ph2, ph2, pw2, pw2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            views.append(cv2.resize(p2, target_size).astype(np.float32) / 255.0)

            # Square aspect-preserved padded view (helps when camera ROI is narrow/tall)
            s = int(max(ch, cw) * 1.38)
            pt = max(0, (s - ch) // 2)
            pb = max(0, s - ch - pt)
            pl = max(0, (s - cw) // 2)
            pr = max(0, s - cw - pl)
            sq = cv2.copyMakeBorder(ink_crop, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            views.append(cv2.resize(sq, target_size).astype(np.float32) / 255.0)

            # Small horizontal shift to mitigate Flatten->Dense spatial sensitivity
            h_c, w_c = clean_rgb.shape[:2]
            dx = max(2, int(w_c * 0.04))
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            sh = cv2.warpAffine(clean_rgb, M, (w_c, h_c), borderValue=(255, 255, 255))
            views.append(cv2.resize(sh, target_size).astype(np.float32) / 255.0)
    else:
        if not fast:
            views.extend([v_clean, v_orig, v_clean, v_orig])

    target_count = 3 if fast else 6
    while len(views) < target_count:
        views.append(v_clean)
    return views[:target_count]


def preprocess_image(image_path, target_size=(224, 224)):
    """Backward-compatible single-view preprocessing for a file path."""
    img = load_bgr_image(image_path)
    clean_rgb, _, _ = normalize_illumination_and_mask(img)
    resized = cv2.resize(clean_rgb, target_size).astype(np.float32) / 255.0
    return np.expand_dims(resized, axis=0)
