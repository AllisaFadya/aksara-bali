"""Smart Balinese script predictor with batched TTA, positional priors, and annotation."""

import base64
import cv2
import numpy as np
import tensorflow as tf

from utils.preprocess import (
    load_bgr_image,
    normalize_illumination_and_mask,
    build_tta_views,
)
from utils.segmenter import segment_image
from utils.balinese_script import (
    AKSARA_INFO,
    ABOVE_LABELS,
    BELOW_LABELS,
    LEFT_LABELS,
    RIGHT_LABELS,
    get_short_label,
    get_unicode,
    get_category,
    assemble_transliteration,
)


def _encode_bgr_to_data_url(img_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _structural_tie_break(crop_bgr: np.ndarray, probs: np.ndarray, label_to_idx: dict) -> np.ndarray:
    """Gentle geometric disambiguation only when top-2 CNN scores are close/ambiguous."""
    adjusted = probs.copy()
    top_idxs = np.argsort(adjusted)[::-1]
    top1, top2 = int(top_idxs[0]), int(top_idxs[1])
    p1 = float(adjusted[top1])

    # Only intervene if the model has non-trivial uncertainty
    if p1 > 0.92:
        return adjusted

    _, mask, _ = normalize_illumination_and_mask(crop_bgr)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return adjusted

    x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    glyph = mask[y1:y2, x1:x2]
    gh, gw = glyph.shape

    # Ya vs Pa: Ya has a middle upward spike inside the central valley
    idx_ya = label_to_idx.get("Ya")
    idx_pa = label_to_idx.get("Pa")
    if idx_ya is not None and idx_pa is not None:
        if top1 in (idx_ya, idx_pa) and (adjusted[idx_ya] > 0.03 or top2 == idx_ya):
            mid_zone = glyph[int(gh * 0.38) : int(gh * 0.72), int(gw * 0.42) : int(gw * 0.58)]
            if mid_zone.size > 0:
                mid_ink_ratio = float(np.count_nonzero(mid_zone)) / float(mid_zone.size)
                if mid_ink_ratio > 0.08:
                    adjusted[idx_ya] = max(adjusted[idx_ya], adjusted[idx_pa] * 1.15)
                elif mid_ink_ratio < 0.01:
                    adjusted[idx_pa] *= 1.25

    total = float(adjusted.sum())
    if total > 0:
        adjusted /= total
    return adjusted


def _apply_role_prior(probs: np.ndarray, role: str, label_to_idx: dict) -> np.ndarray:
    """Apply gentle positional priors for satellites in multi-symbol words."""
    if role == "MAIN":
        return probs

    weights = np.ones_like(probs, dtype=np.float32)
    if role == "ABOVE":
        for lbl in ABOVE_LABELS:
            if lbl in label_to_idx:
                weights[label_to_idx[lbl]] = 4.5
    elif role == "BELOW":
        for lbl in BELOW_LABELS:
            if lbl in label_to_idx:
                weights[label_to_idx[lbl]] = 5.0
    elif role == "SIDE":
        for lbl in LEFT_LABELS | RIGHT_LABELS:
            if lbl in label_to_idx:
                weights[label_to_idx[lbl]] = 2.2

    weighted = probs * weights
    s = float(weighted.sum())
    return weighted / s if s > 0 else probs


class AksaraPredictor:
    def __init__(self, saved_model_dir: str, idx_to_label: dict):
        self.saved_model = tf.saved_model.load(saved_model_dir)
        self.serving_fn = self.saved_model.signatures["serving_default"]
        # Determine input tensor keyword name dynamically
        _, kw_specs = self.serving_fn.structured_input_signature
        self.input_key = next(iter(kw_specs.keys()))
        self.idx_to_label = {int(k): v for k, v in idx_to_label.items()}
        self.label_to_idx = {v: int(k) for k, v in self.idx_to_label.items()}

    def warmup(self):
        dummy = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
        _ = self.serving_fn(**{self.input_key: dummy})

    def predict(
        self,
        source,
        mode: str = "auto",
        fast: bool = False,
        include_annotated: bool = True,
        include_crops: bool = True,
    ) -> dict:
        """Predict single or multi-character Balinese script from an image source."""
        img_bgr = load_bgr_image(source)
        H, W = img_bgr.shape[:2]

        _, clean_mask, _ = normalize_illumination_and_mask(img_bgr)
        has_ink = int(np.count_nonzero(clean_mask)) > max(20, int(H * W * 0.0005))

        if not has_ink:
            return {
                "success": True,
                "empty": True,
                "mode": mode,
                "latin": "",
                "unicode": "",
                "avg_confidence": 0.0,
                "segment_count": 0,
                "segments": [],
                "annotated_image": _encode_bgr_to_data_url(img_bgr) if include_annotated else None,
                "image_size": {"width": W, "height": H},
            }

        segments = segment_image(img_bgr, clean_mask, mode=mode)
        views_per_seg = 3 if fast else 6

        all_views = []
        for seg in segments:
            all_views.extend(build_tta_views(seg["crop"], target_size=(224, 224), fast=fast))

        batch_tensor = tf.constant(np.stack(all_views, axis=0), dtype=tf.float32)
        raw_out = self.serving_fn(**{self.input_key: batch_tensor})
        if isinstance(raw_out, dict):
            raw_out = next(iter(raw_out.values()))
        all_probs = raw_out.numpy()

        is_multi = len(segments) > 1
        annotated = img_bgr.copy() if include_annotated else None
        results = []

        for idx, seg in enumerate(segments):
            seg_probs = all_probs[idx * views_per_seg : (idx + 1) * views_per_seg].mean(axis=0)
            if is_multi:
                seg_probs = _apply_role_prior(seg_probs, seg["role"], self.label_to_idx)
            seg_probs = _structural_tie_break(seg["crop"], seg_probs, self.label_to_idx)

            top_indices = np.argsort(seg_probs)[::-1][:3]
            best_idx = int(top_indices[0])
            best_label = self.idx_to_label.get(best_idx, "Unknown")
            best_conf = round(float(seg_probs[best_idx]) * 100.0, 2)

            top_k = [
                {
                    "label": self.idx_to_label.get(int(j), "Unknown"),
                    "short": get_short_label(self.idx_to_label.get(int(j), "Unknown")),
                    "unicode": get_unicode(self.idx_to_label.get(int(j), "Unknown")),
                    "confidence": round(float(seg_probs[int(j)]) * 100.0, 2),
                    "latin": AKSARA_INFO.get(self.idx_to_label.get(int(j), ""), {}).get("latin", ""),
                }
                for j in top_indices
            ]

            bx, by, bw, bh = seg["bbox"]
            crop_b64 = None
            if include_crops:
                crop_b64 = _encode_bgr_to_data_url(seg["crop"], quality=85)

            seg_result = {
                "index": idx,
                "bbox": [int(bx), int(by), int(bw), int(bh)],
                "role": seg["role"],
                "space_before": bool(seg["space_before"]),
                "newline_before": bool(seg["newline_before"]),
                "label": best_label,
                "short": get_short_label(best_label),
                "unicode": get_unicode(best_label),
                "category": get_category(best_label),
                "confidence": best_conf,
                "top_k": top_k,
                "crop_image": crop_b64,
            }
            results.append(seg_result)

            if annotated is not None:
                # Color-code by category
                cat = seg_result["category"]
                if cat == "Wianjana":
                    color = (16, 185, 129)  # Emerald (BGR: 129, 185, 16)
                    bgr = (129, 185, 16)
                elif cat == "Pengangge Suara":
                    bgr = (245, 158, 11)    # Amber/Blue -> BGR (246, 130, 59)
                else:
                    bgr = (11, 158, 245)    # Orange
                thickness = max(2, min(4, int(min(W, H) / 180)))
                cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), bgr, thickness)

                tag = f"{seg_result['short']} {int(round(best_conf))}%"
                font_scale = max(0.45, min(0.8, W / 900.0))
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                ly1 = max(0, by - th - 10)
                ly2 = ly1 + th + 10
                cv2.rectangle(annotated, (bx, ly1), (min(W, bx + tw + 10), ly2), bgr, -1)
                cv2.putText(
                    annotated,
                    tag,
                    (bx + 5, ly2 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        assembled = assemble_transliteration(results)
        avg_conf = round(
            sum(r["confidence"] for r in results) / len(results), 2
        ) if results else 0.0

        return {
            "success": True,
            "empty": False,
            "mode": mode,
            "latin": assembled["latin"],
            "unicode": assembled["unicode"],
            "syllables": assembled["syllables"],
            "avg_confidence": avg_conf,
            "segment_count": len(results),
            "segments": results,
            "annotated_image": _encode_bgr_to_data_url(annotated) if annotated is not None else None,
            "image_size": {"width": W, "height": H},
        }
