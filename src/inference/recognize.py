"""Inference d'un geste a partir d'une image RGB.

Reutilise MediaPipe, l'ordre des mains, le padding ASL, les caracteristiques
geometriques et la correction de lateralite. N'entraine aucun modele et
n'ecrit aucun dataset.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "features"))

from geometric_features import (  # noqa: E402
    CLASSICAL_FEATURE_NAMES,
    apply_h0_laterality_correction,
    features_from_hands,
    hand_array,
    normalize_hand,
)
from mediapipe_probe import (  # noqa: E402
    ASL_DET_CONF,
    ASL_PAD_FRAC,
    HAND_CONNECTIONS,
    MIN_DET_CONF,
    detect_hands,
    make_landmarker,
    order_detected_hands,
    pad_rgb,
    remap_padded_hands,
)

RF_PATH = ROOT / "models" / "random_forest_reference.joblib"
SVM_PATH = ROOT / "models" / "svm_linear_reference.joblib"
CLASSES_PATH = ROOT / "datasets" / "prepared" / "classes.json"
SOURCE_LABELS = {
    "hagrid_v2_512px": "HaGRID",
    "asl_hg": "ASL-HG",
}
MODEL_LABELS = {
    "svm": "SVM linéaire",
    "rf": "Random Forest",
}
OVERLAY_GESTURE_LABELS = {
    "call": "appel telephonique",
    "dislike": "pouce vers le bas",
    "fist": "poing",
    "four": "quatre",
    "grabbing": "saisie",
    "grip": "prise",
    "hand_heart": "coeur avec les mains",
    "hand_heart2": "coeur avec les mains",
    "holy": "mains jointes",
    "like": "pouce vers le haut",
    "little_finger": "auriculaire",
    "middle_finger": "majeur",
    "mute": "silence",
    "ok": "OK",
    "one": "un",
    "palm": "paume",
    "peace": "paix",
    "peace_inverted": "paix inversee",
    "point": "pointer",
    "rock": "rock",
    "stop": "stop",
    "stop_inverted": "stop inverse",
    "take_picture": "prendre une photo",
    "three": "trois",
    "three2": "trois",
    "three3": "trois",
    "three_gun": "pistolet a trois doigts",
    "thumb_index": "pouce et index",
    "thumb_index2": "pouce et index",
    "timeout": "temps mort",
    "two_up": "deux doigts",
    "two_up_inverted": "deux doigts inverses",
    "xsign": "croix",
}
RECOGNITION_MODES = {
    "letters": "Lettres",
    "gestures": "Gestes",
}
# Marge minimale entre le meilleur score autorise et le suivant.
# En dessous, le resultat est affiche comme incertain.
SVM_UNCERTAIN_MARGIN = 0.25
RF_UNCERTAIN_MARGIN = 0.08
INDEX_TIP = 8
PINKY_TIP = 20
STATIC_PATH_MAX = 0.28
MOTION_PATH_MIN = 0.55
CAPTURE_SECONDS = 2.0
MIN_MOTION_FRAMES = 6
LIVE_BUFFER_FRAMES = 48
HOLD_SECONDS = 0.45
LIVE_STREAM_HOST = "0.0.0.0"
LIVE_STREAM_PORTS = range(8530, 8540)
PREVIEW_JPEG_QUALITY = 70
MOTION_WAIT_SECONDS = 3.0
STATIC_HOLD_SECONDS = 0.45
DETECT_INTERVAL = 0.08
VOTE_WINDOW = 5
VOTE_NEEDED = 3
POSE_ARM_FRAMES = 3

_CAPTURE_LOCK = threading.Lock()
_CAPTURE_CONTROL_LOCK = threading.Lock()
_CAPTURE = {
    "thread": None,
    "stop": threading.Event(),
    "frames": [],
    "preview": None,
    "frame_seq": 0,
    "jpeg": None,
    "jpeg_seq": 0,
    "overlay_hands": [],
    "overlay_label": None,
    "encoder_thread": None,
    "error": None,
    "running": False,
    "stopped": False,
}
_STREAM_LOCK = threading.Lock()
_STREAM = {
    "server": None,
    "thread": None,
    "port": None,
}


def load_class_table() -> list[dict]:
    return json.loads(CLASSES_PATH.read_text(encoding="utf-8"))["classes"]


def load_reference_models() -> dict:
    rf_payload = joblib.load(RF_PATH)
    svm_payload = joblib.load(SVM_PATH)
    if rf_payload["features"] != list(CLASSICAL_FEATURE_NAMES):
        raise RuntimeError("ordre des caracteristiques RF incorrect")
    if svm_payload["features"] != list(CLASSICAL_FEATURE_NAMES):
        raise RuntimeError("ordre des caracteristiques SVM incorrect")
    if svm_payload.get("scaler") is None:
        raise RuntimeError("scaler SVM manquant")
    return {"rf": rf_payload, "svm": svm_payload}


def load_landmarkers() -> dict:
    return {
        "standard": make_landmarker(MIN_DET_CONF),
        "padded": make_landmarker(ASL_DET_CONF),
    }


def rgb_from_image(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"))


_LANDMARKER_LOCK = threading.Lock()


def detect_ordered_hands(rgb: np.ndarray, landmarkers: dict) -> tuple[list[dict], bool]:
    """Detecte les mains. Si aucune main n'est vue, reessaie avec le padding ASL."""
    with _LANDMARKER_LOCK:
        result = detect_hands(landmarkers["standard"], rgb)
        hands = order_detected_hands(result)
        if hands:
            return hands, False

        padded, border = pad_rgb(rgb, ASL_PAD_FRAC)
        result = detect_hands(landmarkers["padded"], padded)
        hands = order_detected_hands(result)
        if not hands:
            return [], False
        height, width = rgb.shape[:2]
        return remap_padded_hands(hands, width, height, border), True


def _rgb_for_live_detect(rgb: np.ndarray) -> np.ndarray:
    import cv2

    height, width = rgb.shape[:2]
    if width <= 320:
        return rgb
    new_height = max(1, int(height * 320 / width))
    return cv2.resize(rgb, (320, new_height), interpolation=cv2.INTER_AREA)


def detect_live_hands(rgb: np.ndarray, landmarkers: dict, allow_padding: bool) -> list[dict]:
    """Detection allegee pour le flux live. Le padding ASL n'est tente que si demande."""
    small = _rgb_for_live_detect(rgb)
    with _LANDMARKER_LOCK:
        result = detect_hands(landmarkers["standard"], small)
        hands = order_detected_hands(result)
        if hands or not allow_padding:
            return hands
        padded, border = pad_rgb(small, ASL_PAD_FRAC)
        result = detect_hands(landmarkers["padded"], padded)
        hands = order_detected_hands(result)
        if not hands:
            return []
        height, width = small.shape[:2]
        return remap_padded_hands(hands, width, height, border)


def classical_vector(hands: list[dict]) -> tuple[np.ndarray | None, str]:
    feats, status = features_from_hands(hands)
    if status not in {"one_hand", "two_hands"}:
        return None, status
    handedness = hands[0].get("handedness")
    if handedness not in {"Left", "Right"}:
        return None, "unknown_handedness"
    corrected = apply_h0_laterality_correction(feats, handedness)
    corrected["n_hands"] = len(hands)
    vector = np.array([[corrected[name] for name in CLASSICAL_FEATURE_NAMES]], dtype=np.float64)
    if vector.shape != (1, 97) or not np.isfinite(vector).all():
        return None, "incomplete_features"
    return vector, status


def draw_landmarks(rgb: np.ndarray, hands: list[dict]) -> Image.Image:
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for hand in hands:
        points = [
            (float(point["x"]) * width, float(point["y"]) * height)
            for point in hand["landmarks"]
        ]
        for start, end in HAND_CONNECTIONS:
            draw.line([points[start], points[end]], fill=(31, 122, 98), width=3)
        for x, y in points:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(232, 168, 56))
    return image


def allowed_indices_for_mode(mode: str, class_table: list[dict]) -> list[int]:
    if mode == "letters":
        indices = [
            item["index"]
            for item in class_table
            if item["source"] == "asl_hg" and item["name"] != "0"
        ]
    elif mode == "gestures":
        indices = [
            item["index"]
            for item in class_table
            if item["source"] == "hagrid_v2_512px"
        ]
    else:
        raise ValueError(f"mode inconnu: {mode}")
    if not indices:
        raise RuntimeError("aucune classe autorisee pour ce mode")
    return indices


def _class_scores(model_key: str, payload: dict, vector: np.ndarray) -> tuple[np.ndarray, list[int]]:
    if model_key == "svm":
        scaled = payload["scaler"].transform(vector)
        scores = np.asarray(payload["model"].decision_function(scaled)[0], dtype=np.float64)
    else:
        scores = np.asarray(payload["model"].predict_proba(vector)[0], dtype=np.float64)
    classes = [int(class_id) for class_id in payload["model"].classes_]
    if scores.shape != (len(classes),):
        raise RuntimeError("nombre de scores incompatible avec les classes du modele")
    return scores, classes


def _score_payload(model_key: str, pred_score: float) -> dict:
    if model_key == "rf":
        return {
            "kind": "tree_vote",
            "label": "Score du Random Forest",
            "value": pred_score,
            "note": "Proportion des arbres ayant voté pour ce geste. Ce n'est pas une probabilité calibrée.",
        }
    return {
        "kind": "decision",
        "label": "Score de décision du SVM",
        "value": pred_score,
        "note": "Score de décision du SVM linéaire. Ce n'est pas une probabilité.",
    }


def predict_from_vector(
    vector: np.ndarray,
    model_key: str,
    models: dict,
    class_table: list[dict],
    mode: str,
) -> dict:
    payload = models[model_key]
    allowed = allowed_indices_for_mode(mode, class_table)
    scores, classes = _class_scores(model_key, payload, vector)
    class_to_pos = {class_id: pos for pos, class_id in enumerate(classes)}
    missing = [index for index in allowed if index not in class_to_pos]
    if missing:
        raise RuntimeError(f"classes autorisees absentes du modele: {missing}")

    allowed_scores = np.array(
        [scores[class_to_pos[index]] for index in allowed],
        dtype=np.float64,
    )
    order = np.argsort(allowed_scores)[::-1]
    pred_index = int(allowed[int(order[0])])
    best_score = float(allowed_scores[int(order[0])])
    second_score = float(allowed_scores[int(order[1])]) if len(order) > 1 else best_score
    margin = best_score - second_score
    threshold = SVM_UNCERTAIN_MARGIN if model_key == "svm" else RF_UNCERTAIN_MARGIN
    uncertain = margin < threshold

    class_info = next(item for item in class_table if item["index"] == pred_index)
    second_info = next(item for item in class_table if item["index"] == int(allowed[int(order[1])]))
    return {
        "class_index": pred_index,
        "class_id": class_info["id"],
        "gesture": class_info["name"],
        "source": SOURCE_LABELS[class_info["source"]],
        "model": MODEL_LABELS[model_key],
        "mode": mode,
        "uncertain": uncertain,
        "margin": margin,
        "second_gesture": second_info["name"],
        "score": _score_payload(model_key, best_score),
    }


def recognize_rgb(
    rgb: np.ndarray,
    model_key: str,
    models: dict,
    landmarkers: dict,
    class_table: list[dict] | None = None,
    mode: str = "gestures",
) -> dict:
    if class_table is None:
        class_table = load_class_table()
    if model_key not in {"svm", "rf"}:
        raise ValueError(f"modele inconnu: {model_key}")
    if mode not in RECOGNITION_MODES:
        raise ValueError(f"mode inconnu: {mode}")

    hands, used_padding = detect_ordered_hands(rgb, landmarkers)
    overlay = draw_landmarks(rgb, hands) if hands else Image.fromarray(rgb)
    base = {
        "n_hands": len(hands),
        "used_padding": used_padding,
        "overlay": overlay,
        "hands": hands,
    }
    if not hands:
        return {
            **base,
            "ok": False,
            "reason": "no_hand",
            "message": "Aucune main n'a été détectée. Placez une main bien visible face à la caméra, ou importez une autre image.",
        }

    vector, status = classical_vector(hands)
    if vector is None:
        return {
            **base,
            "ok": False,
            "reason": status,
            "message": "Une main a été détectée, mais les landmarks sont incomplets. Aucune prédiction n'est affichée.",
        }

    prediction = predict_from_vector(vector, model_key, models, class_table, mode)
    result = {
        **base,
        "ok": True,
        "reason": None,
        "message": None,
        "feature_status": status,
        "vector": vector,
        **prediction,
    }
    if mode == "letters":
        return apply_still_letter_policy(result, hands)
    return result


def recognize_from_hands(
    hands: list[dict],
    rgb: np.ndarray,
    model_key: str,
    models: dict,
    class_table: list[dict],
    mode: str,
) -> dict:
    """Predit a partir des landmarks deja detectes, sans relancer MediaPipe."""
    overlay = draw_landmarks(rgb, hands) if hands else Image.fromarray(rgb)
    base = {
        "n_hands": len(hands),
        "used_padding": False,
        "overlay": overlay,
        "hands": hands,
    }
    if not hands:
        return {
            **base,
            "ok": False,
            "reason": "no_hand",
            "message": "Aucune main n'a été détectée. Placez une main bien visible face à la caméra.",
        }

    vector, status = classical_vector(hands)
    if vector is None:
        return {
            **base,
            "ok": False,
            "reason": status,
            "message": "Une main a été détectée, mais les landmarks sont incomplets. Aucune prédiction n'est affichée.",
        }

    prediction = predict_from_vector(vector, model_key, models, class_table, mode)
    result = {
        **base,
        "ok": True,
        "reason": None,
        "message": None,
        "feature_status": status,
        "vector": vector,
        **prediction,
    }
    if mode == "letters":
        return apply_still_letter_policy(result, hands)
    return result


def majority_vote(labels: list[str], needed: int = VOTE_NEEDED) -> str | None:
    if not labels:
        return None
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    winner, count = max(counts.items(), key=lambda item: item[1])
    if count >= needed:
        return winner
    return None


def canonical_norm_points(hand: dict) -> np.ndarray:
    pts = hand_array(hand)
    if hand.get("handedness") == "Left":
        pts = pts.copy()
        pts[:, 0] = -pts[:, 0]
    norm, _scale, _orient = normalize_hand(pts)
    return norm


def finger_extensions(norm: np.ndarray) -> dict[str, float]:
    return {
        "thumb": float(np.linalg.norm(norm[4])),
        "index": float(np.linalg.norm(norm[8])),
        "middle": float(np.linalg.norm(norm[12])),
        "ring": float(np.linalg.norm(norm[16])),
        "pinky": float(np.linalg.norm(norm[20])),
    }


def pose_from_extensions(ext: dict[str, float]) -> str | None:
    if (
        ext["pinky"] > 1.55
        and ext["pinky"] > ext["index"] + 0.30
        and ext["pinky"] > ext["middle"] + 0.30
        and ext["pinky"] > ext["ring"] + 0.25
        and ext["thumb"] < ext["pinky"] - 0.15
    ):
        return "I"
    if (
        ext["index"] > 1.55
        and ext["index"] > ext["middle"] + 0.30
        and ext["index"] > ext["ring"] + 0.30
        and ext["index"] > ext["pinky"] + 0.30
    ):
        return "D"
    return None


def pose_from_hands(hands: list[dict]) -> str | None:
    if not hands:
        return None
    return pose_from_extensions(finger_extensions(canonical_norm_points(hands[0])))


def apply_still_letter_policy(result: dict, hands: list[dict]) -> dict:
    if not result.get("ok") or result.get("gesture") not in {"J", "Z"}:
        return result
    pose = pose_from_hands(hands)
    updated = dict(result)
    if result["gesture"] == "J" and pose == "I":
        updated["gesture"] = "I"
        updated["class_id"] = "asl_hg:I"
        updated["class_index"] = 42
        updated["uncertain"] = False
        updated["still_note"] = (
            "La main est immobile en forme de I. La lettre J demande un mouvement du petit doigt."
        )
        return updated
    if result["gesture"] == "Z" and pose == "D":
        updated["gesture"] = "D"
        updated["class_id"] = "asl_hg:D"
        updated["class_index"] = 37
        updated["uncertain"] = False
        updated["still_note"] = (
            "La main est immobile en forme de D. La lettre Z demande un mouvement de l'index."
        )
        return updated
    updated["ok"] = False
    updated["reason"] = "motion_required"
    updated["message"] = (
        "Les lettres J et Z demandent un mouvement. "
        "Une seule photo ne permet pas de les confirmer. "
        "Utilisez la caméra : le petit doigt pour J, l'index pour Z."
    )
    return updated


def path_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _stroke_samples(samples: list[dict], key: str) -> list[dict]:
    if len(samples) < MIN_MOTION_FRAMES:
        return samples
    start = np.array(samples[0][key], dtype=np.float64)
    moved = None
    for index, sample in enumerate(samples):
        point = np.array(sample[key], dtype=np.float64)
        if float(np.linalg.norm(point - start)) >= 0.12:
            moved = index
            break
    if moved is None:
        return samples
    return samples[max(0, moved - 2) :]


def _majority_pose(samples: list[dict]) -> str | None:
    start = samples[: max(2, len(samples) // 4)]
    votes = [sample["pose"] for sample in start]
    if votes.count("I") >= max(1, len(votes) // 2 + len(votes) % 2):
        return "I"
    if votes.count("D") >= max(1, len(votes) // 2 + len(votes) % 2):
        return "D"
    return None


def is_clear_j(samples: list[dict]) -> bool:
    if _majority_pose(samples) != "I":
        return False
    samples = _stroke_samples(samples, "pinky")
    pinky = np.array([sample["pinky"] for sample in samples], dtype=np.float64)
    index = np.array([sample["index"] for sample in samples], dtype=np.float64)
    length = path_length(pinky)
    if length < 0.70 or length < path_length(index) + 0.20:
        return False
    mid = max(1, len(pinky) // 2)
    first = pinky[mid] - pinky[0]
    second = pinky[-1] - pinky[mid]
    downward = float(pinky[-1, 1] - pinky[0, 1])
    sideways = abs(float(pinky[-1, 0] - pinky[0, 0]))
    if downward < 0.40 or sideways < 0.18:
        return False
    if abs(float(first[1])) < abs(float(first[0])):
        return False
    if abs(float(second[0])) < 0.12:
        return False
    return True


def is_clear_z(samples: list[dict]) -> bool:
    if _majority_pose(samples) != "D":
        return False
    samples = _stroke_samples(samples, "index")
    index = np.array([sample["index"] for sample in samples], dtype=np.float64)
    pinky = np.array([sample["pinky"] for sample in samples], dtype=np.float64)
    length = path_length(index)
    if length < 0.90 or length < path_length(pinky) + 0.20:
        return False
    n = len(index)
    if n < 6:
        return False
    thirds = (
        index[: n // 3 + 1],
        index[n // 3 : 2 * n // 3 + 1],
        index[2 * n // 3 :],
    )
    if any(len(part) < 2 for part in thirds):
        return False
    deltas = [part[-1] - part[0] for part in thirds]
    first, middle, last = deltas
    if abs(float(first[0])) < abs(float(first[1])) or abs(float(first[0])) < 0.18:
        return False
    if abs(float(last[0])) < abs(float(last[1])) or abs(float(last[0])) < 0.18:
        return False
    if np.sign(first[0]) == 0 or np.sign(first[0]) != np.sign(last[0]):
        return False
    if abs(float(middle[0])) < 0.12 or abs(float(middle[1])) < 0.12:
        return False
    if np.sign(middle[0]) == np.sign(first[0]):
        return False
    return True


def interpret_letter_motion(samples: list[dict]) -> str:
    if len(samples) < MIN_MOTION_FRAMES:
        return "unclear"
    pinky = np.array([sample["pinky"] for sample in samples], dtype=np.float64)
    index = np.array([sample["index"] for sample in samples], dtype=np.float64)
    pinky_len = path_length(pinky)
    index_len = path_length(index)
    if is_clear_j(samples):
        return "j"
    if is_clear_z(samples):
        return "z"
    start_pose = _majority_pose(samples)
    if pinky_len < STATIC_PATH_MAX and index_len < STATIC_PATH_MAX:
        return "static"
    if start_pose == "I" and pinky_len >= STATIC_PATH_MAX:
        return "unclear"
    if start_pose == "D" and index_len >= STATIC_PATH_MAX:
        return "unclear"
    if pinky_len >= MOTION_PATH_MIN or index_len >= MOTION_PATH_MIN:
        return "unclear"
    return "static"


def sample_from_hands(hands: list[dict]) -> dict | None:
    if not hands:
        return None
    norm = canonical_norm_points(hands[0])
    return {
        "pose": pose_from_extensions(finger_extensions(norm)),
        "index": norm[INDEX_TIP, :2].copy(),
        "pinky": norm[PINKY_TIP, :2].copy(),
    }


def _letter_result(letter: str, base: dict, motion: str) -> dict:
    index = {"D": 37, "I": 42, "J": 43, "Z": 59}[letter]
    return {
        **base,
        "ok": True,
        "reason": None,
        "message": None,
        "class_index": index,
        "class_id": f"asl_hg:{letter}",
        "gesture": letter,
        "source": "ASL-HG",
        "mode": "letters",
        "uncertain": False,
        "motion": motion,
        "still_note": None,
    }


def recognize_letter_sequence(
    frames: list[np.ndarray],
    model_key: str,
    models: dict,
    landmarkers: dict,
    class_table: list[dict] | None = None,
) -> dict:
    if class_table is None:
        class_table = load_class_table()
    if not frames:
        return {
            "ok": False,
            "reason": "no_hand",
            "message": "Aucune image n'a été capturée.",
            "n_hands": 0,
            "overlay": None,
            "hands": [],
        }

    samples = []
    last_rgb = frames[-1]
    last_hands: list[dict] = []
    stable_rgb = None
    for rgb in frames:
        hands, _used_padding = detect_ordered_hands(rgb, landmarkers)
        sample = sample_from_hands(hands)
        if sample is None:
            continue
        samples.append(sample)
        last_rgb = rgb
        last_hands = hands
        stable_rgb = rgb

    overlay = draw_landmarks(last_rgb, last_hands) if last_hands else Image.fromarray(last_rgb)
    base = {
        "n_hands": len(last_hands),
        "used_padding": False,
        "overlay": overlay,
        "hands": last_hands,
        "model": MODEL_LABELS[model_key],
    }
    if not samples:
        return {
            **base,
            "ok": False,
            "reason": "no_hand",
            "message": "Aucune main n'a été détectée. Placez une main bien visible face à la caméra.",
        }

    motion = interpret_letter_motion(samples)
    if motion == "j":
        return _letter_result("J", base, "j")
    if motion == "z":
        return _letter_result("Z", base, "z")
    if motion == "unclear":
        return {
            **base,
            "ok": False,
            "reason": "motion_unclear",
            "message": (
                "Le mouvement n'est pas assez clair. Refaites le geste : "
                "petit doigt pour J, index pour Z."
            ),
        }

    still = recognize_rgb(
        stable_rgb if stable_rgb is not None else last_rgb,
        model_key,
        models,
        landmarkers,
        class_table,
        mode="letters",
    )
    still["motion"] = "static"
    still["overlay"] = overlay
    return still


def _store_captured_frame(rgb: np.ndarray) -> None:
    with _CAPTURE_LOCK:
        _CAPTURE["preview"] = rgb
        _CAPTURE["frame_seq"] += 1
        _CAPTURE["frames"].append(rgb)
        if len(_CAPTURE["frames"]) > LIVE_BUFFER_FRAMES:
            _CAPTURE["frames"] = _CAPTURE["frames"][-LIVE_BUFFER_FRAMES:]
        _CAPTURE["error"] = None


def _configure_camera(cap) -> None:
    import cv2

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def _open_camera():
    import cv2

    # DirectShow is used first: on this machine MSMF and the browser camera
    # stack can open the device without delivering frames.
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(0, backend)
        if not cap.isOpened():
            cap.release()
            continue
        _configure_camera(cap)
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap, frame
        cap.release()
    raise RuntimeError("camera_unavailable")


def _draw_live_overlay(bgr, hands: list[dict], label: str | None):
    import cv2

    height, width = bgr.shape[:2]
    for hand in hands:
        points = [
            (int(float(point["x"]) * width), int(float(point["y"]) * height))
            for point in hand.get("landmarks") or []
        ]
        if len(points) < 21:
            continue
        for start, end in HAND_CONNECTIONS:
            cv2.line(bgr, points[start], points[end], (98, 122, 31), 2)
        for x, y in points:
            cv2.circle(bgr, (x, y), 4, (56, 168, 232), -1)
    if label:
        cv2.rectangle(bgr, (0, 0), (width, 58), (23, 63, 54), -1)
        cv2.putText(
            bgr,
            label,
            (14, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.05,
            (247, 245, 242),
            2,
            cv2.LINE_AA,
        )
    return bgr


def _hands_for_mirrored_preview(hands: list[dict]) -> list[dict]:
    mirrored = []
    for hand in hands:
        item = dict(hand)
        item["landmarks"] = [
            {**point, "x": 1.0 - float(point["x"])}
            for point in (hand.get("landmarks") or [])
        ]
        mirrored.append(item)
    return mirrored


def _encode_preview_jpeg(rgb: np.ndarray) -> bytes | None:
    import cv2

    with _CAPTURE_LOCK:
        hands = list(_CAPTURE["overlay_hands"])
        label = _CAPTURE["overlay_label"]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Mirror the live preview so it behaves like a mirror.
    # Recognition keeps the original camera frame.
    bgr = cv2.flip(bgr, 1)
    annotated = _draw_live_overlay(bgr, _hands_for_mirrored_preview(hands), label)
    ok, encoded = cv2.imencode(
        ".jpg",
        annotated,
        [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY],
    )
    if not ok:
        return None
    return encoded.tobytes()


def _preview_encoder_loop() -> None:
    last_frame_seq = -1
    last_overlay = None
    while not _CAPTURE["stop"].is_set():
        with _CAPTURE_LOCK:
            rgb = _CAPTURE["preview"]
            frame_seq = _CAPTURE["frame_seq"]
            overlay_key = (
                _CAPTURE["overlay_label"],
                len(_CAPTURE["overlay_hands"]),
            )
            running = _CAPTURE["running"]
        if rgb is None or not running:
            time.sleep(0.02)
            continue
        if frame_seq != last_frame_seq or overlay_key != last_overlay:
            jpeg = _encode_preview_jpeg(rgb)
            if jpeg is not None:
                with _CAPTURE_LOCK:
                    _CAPTURE["jpeg"] = jpeg
                    _CAPTURE["jpeg_seq"] += 1
            last_frame_seq = frame_seq
            last_overlay = overlay_key
        else:
            time.sleep(0.008)


def set_live_overlay(hands: list[dict] | None = None, label: str | None = None) -> None:
    with _CAPTURE_LOCK:
        _CAPTURE["overlay_hands"] = [] if not hands else list(hands)
        _CAPTURE["overlay_label"] = label


def _latest_jpeg() -> tuple[bytes | None, int, bool]:
    with _CAPTURE_LOCK:
        return _CAPTURE["jpeg"], _CAPTURE["jpeg_seq"], _CAPTURE["running"]


class _LivePreviewHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in {"/", "/live.mjpg"}:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last_seq = -1
        try:
            while True:
                jpeg, seq, running = _latest_jpeg()
                if jpeg is None:
                    if not running and _CAPTURE["stop"].is_set():
                        break
                    time.sleep(0.03)
                    continue
                if seq != last_seq:
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                    self.wfile.flush()
                    last_seq = seq
                elif not running:
                    break
                else:
                    time.sleep(0.01)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


def start_preview_server() -> int:
    with _STREAM_LOCK:
        server = _STREAM["server"]
        thread = _STREAM["thread"]
        if server is not None and thread is not None and thread.is_alive():
            return int(_STREAM["port"])
        last_error = None
        for port in LIVE_STREAM_PORTS:
            try:
                httpd = ThreadingHTTPServer((LIVE_STREAM_HOST, port), _LivePreviewHandler)
            except OSError as exc:
                last_error = exc
                continue
            worker = threading.Thread(target=httpd.serve_forever, daemon=True)
            worker.start()
            _STREAM["server"] = httpd
            _STREAM["thread"] = worker
            _STREAM["port"] = port
            return port
        raise RuntimeError(f"preview_server_unavailable: {last_error}")


def preview_base_url(host: str = "127.0.0.1") -> str:
    port = start_preview_server()
    safe_host = (host or "127.0.0.1").strip() or "127.0.0.1"
    if safe_host in {"localhost", "::1"}:
        safe_host = "127.0.0.1"
    return f"http://{safe_host}:{port}"


def live_preview_url(host: str = "127.0.0.1") -> str:
    return f"{preview_base_url(host)}/live.mjpg"


def start_live_camera() -> None:
    start_preview_server()
    with _CAPTURE_CONTROL_LOCK:
        with _CAPTURE_LOCK:
            thread = _CAPTURE["thread"]
            encoder = _CAPTURE["encoder_thread"]
            running = _CAPTURE["running"]
        if thread is not None and thread.is_alive() and running and not _CAPTURE["stop"].is_set():
            return
        if thread is not None and thread.is_alive():
            _CAPTURE["stop"].set()
            thread.join(timeout=3.0)
            if encoder is not None and encoder.is_alive():
                encoder.join(timeout=1.0)
        with _CAPTURE_LOCK:
            _CAPTURE["stop"].clear()
            _CAPTURE["frames"] = []
            _CAPTURE["preview"] = None
            _CAPTURE["frame_seq"] = 0
            _CAPTURE["jpeg"] = None
            _CAPTURE["jpeg_seq"] = 0
            _CAPTURE["overlay_hands"] = []
            _CAPTURE["overlay_label"] = None
            _CAPTURE["error"] = None
            _CAPTURE["stopped"] = False
            _CAPTURE["running"] = True

        def worker() -> None:
            import cv2

            cap = None
            failed_reads = 0
            reopen_attempts = 0
            try:
                cap, first_bgr = _open_camera()
                _store_captured_frame(cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB))
                while not _CAPTURE["stop"].is_set():
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        failed_reads += 1
                        if failed_reads >= 8:
                            cap.release()
                            cap = None
                            reopen_attempts += 1
                            if reopen_attempts >= 4:
                                break
                            time.sleep(0.2)
                            cap, first_bgr = _open_camera()
                            _store_captured_frame(cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB))
                            failed_reads = 0
                        else:
                            time.sleep(0.03)
                        continue
                    failed_reads = 0
                    reopen_attempts = 0
                    _store_captured_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            except Exception as exc:
                with _CAPTURE_LOCK:
                    _CAPTURE["error"] = exc
            finally:
                if cap is not None:
                    cap.release()
                with _CAPTURE_LOCK:
                    _CAPTURE["running"] = False
                    _CAPTURE["stopped"] = _CAPTURE["stop"].is_set()

        thread = threading.Thread(target=worker, daemon=True)
        encoder = threading.Thread(target=_preview_encoder_loop, daemon=True)
        with _CAPTURE_LOCK:
            _CAPTURE["thread"] = thread
            _CAPTURE["encoder_thread"] = encoder
        thread.start()
        encoder.start()


def request_stop_capture() -> None:
    with _CAPTURE_CONTROL_LOCK:
        _CAPTURE["stop"].set()
        thread = None
        encoder = None
        with _CAPTURE_LOCK:
            thread = _CAPTURE["thread"]
            encoder = _CAPTURE["encoder_thread"]
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        if encoder is not None and encoder.is_alive():
            encoder.join(timeout=1.0)
        with _CAPTURE_LOCK:
            _CAPTURE["running"] = False
            _CAPTURE["stopped"] = True
            _CAPTURE["preview"] = None
            _CAPTURE["frames"] = []
            _CAPTURE["jpeg"] = None
        set_live_overlay([], None)


def camera_snapshot() -> dict:
    with _CAPTURE_LOCK:
        return {
            "running": _CAPTURE["running"],
            "error": _CAPTURE["error"],
            "stopped": _CAPTURE["stopped"],
            "has_frame": _CAPTURE["preview"] is not None,
            "n_frames": len(_CAPTURE["frames"]),
        }


def capture_preview() -> dict:
    with _CAPTURE_LOCK:
        preview = None if _CAPTURE["preview"] is None else _CAPTURE["preview"].copy()
        return {
            "running": _CAPTURE["running"],
            "preview": preview,
            "error": _CAPTURE["error"],
            "stopped": _CAPTURE["stopped"],
            "n_frames": len(_CAPTURE["frames"]),
        }


def capture_frames() -> list:
    with _CAPTURE_LOCK:
        return [frame.copy() for frame in _CAPTURE["frames"]]


def clear_capture_frames() -> None:
    with _CAPTURE_LOCK:
        _CAPTURE["frames"] = []


def capture_status() -> dict:
    status = capture_preview()
    status["frames"] = capture_frames()
    return status


_LIVE_RECOG_LOCK = threading.Lock()
_LIVE_RECOG = {
    "thread": None,
    "stop": threading.Event(),
    "mode": None,
    "model_key": None,
    "seq": 0,
    "state": "waiting",
    "remaining": 0,
    "result": None,
    "analyze": False,
    "handedness": None,
}


def _subsample_frames(frames: list, limit: int = 12) -> list:
    if len(frames) <= limit:
        return frames
    indexes = np.linspace(0, len(frames) - 1, limit).astype(int)
    return [frames[int(index)] for index in indexes]


def start_live_recognition(
    mode: str,
    model_key: str,
    models: dict,
    landmarkers: dict,
    class_table: list[dict],
) -> None:
    with _LIVE_RECOG_LOCK:
        thread = _LIVE_RECOG["thread"]
        same = (
            thread is not None
            and thread.is_alive()
            and _LIVE_RECOG["mode"] == mode
            and _LIVE_RECOG["model_key"] == model_key
            and not _LIVE_RECOG["stop"].is_set()
        )
        if same:
            return
    stop_live_recognition()

    with _LIVE_RECOG_LOCK:
        _LIVE_RECOG["stop"].clear()
        _LIVE_RECOG["mode"] = mode
        _LIVE_RECOG["model_key"] = model_key
        _LIVE_RECOG["seq"] = 0
        _LIVE_RECOG["state"] = "waiting"
        _LIVE_RECOG["remaining"] = 0
        _LIVE_RECOG["result"] = None
        _LIVE_RECOG["analyze"] = False
        _LIVE_RECOG["handedness"] = None

    def publish_result(result: dict, overlay_label: str, hands: list[dict]) -> None:
        with _LIVE_RECOG_LOCK:
            previous = _LIVE_RECOG["result"]
            same = (
                previous is not None
                and previous.get("ok") == result.get("ok")
                and previous.get("gesture") == result.get("gesture")
                and previous.get("reason") == result.get("reason")
                and _LIVE_RECOG["state"] == "ready"
            )
            _LIVE_RECOG["result"] = result
            _LIVE_RECOG["state"] = "ready"
            _LIVE_RECOG["remaining"] = 0
            if not same:
                _LIVE_RECOG["seq"] += 1
        set_live_overlay(hands, overlay_label)

    def worker() -> None:
        no_hand_count = 0
        hand_since = None
        last_detect = 0.0
        hands: list[dict] = []
        preview = None
        samples: list[dict] = []
        motion_samples: list[dict] = []
        motion_armed = None
        motion_since = None
        pose_streak = 0
        votes: list[str] = []
        shown_label = None
        overlay_label = "Montrez votre main"
        while not _LIVE_RECOG["stop"].is_set():
            now = time.time()
            fresh = False
            with _LIVE_RECOG_LOCK:
                analyze = bool(_LIVE_RECOG["analyze"])
            if preview is None or now - last_detect >= DETECT_INTERVAL:
                status = capture_preview()
                preview = status["preview"]
                if preview is None:
                    set_live_overlay([], "Ouverture de la camera...")
                    time.sleep(0.05)
                    continue
                last_detect = now
                allow_padding = no_hand_count > 0 and no_hand_count % 4 == 0
                try:
                    hands = detect_live_hands(preview, landmarkers, allow_padding)
                except Exception:
                    hands = []

                if not hands:
                    no_hand_count += 1
                    if no_hand_count >= 3:
                        lost_during_motion = (
                            motion_armed is not None
                            and analyze
                            and shown_label not in {"J", "Z", "I", "D"}
                        )
                        hand_since = None
                        samples = []
                        motion_samples = []
                        motion_armed = None
                        motion_since = None
                        pose_streak = 0
                        votes = []
                        shown_label = None
                        overlay_label = "Montrez votre main"
                        with _LIVE_RECOG_LOCK:
                            _LIVE_RECOG["handedness"] = None
                            if lost_during_motion:
                                _LIVE_RECOG["result"] = {
                                    "ok": False,
                                    "reason": "motion_unclear",
                                    "message": (
                                        "La main a été perdue pendant le mouvement. "
                                        "Recommencez : maintenez la position initiale, puis faites le geste."
                                    ),
                                    "n_hands": 0,
                                }
                                _LIVE_RECOG["state"] = "ready"
                                _LIVE_RECOG["remaining"] = 0
                                _LIVE_RECOG["seq"] += 1
                            elif _LIVE_RECOG["result"] is not None or _LIVE_RECOG["state"] != "waiting":
                                _LIVE_RECOG["result"] = None
                                _LIVE_RECOG["state"] = "waiting"
                                _LIVE_RECOG["remaining"] = 0
                                _LIVE_RECOG["seq"] += 1
                    set_live_overlay([], overlay_label)
                    time.sleep(0.03)
                    continue

                no_hand_count = 0
                sample = sample_from_hands(hands)
                if sample is not None:
                    samples.append(sample)
                    if len(samples) > LIVE_BUFFER_FRAMES:
                        samples = samples[-LIVE_BUFFER_FRAMES:]
                if hand_since is None:
                    hand_since = now
                    samples = [sample] if sample is not None else []
                    motion_samples = []
                    motion_armed = None
                    motion_since = None
                    pose_streak = 0
                    votes = []
                    shown_label = None
                with _LIVE_RECOG_LOCK:
                    _LIVE_RECOG["handedness"] = hands[0].get("handedness")
                fresh = True

            if not hands:
                time.sleep(0.03)
                continue

            if not analyze:
                overlay_label = "Caméra en direct"
                with _LIVE_RECOG_LOCK:
                    if _LIVE_RECOG["state"] != "live":
                        _LIVE_RECOG["state"] = "live"
                        _LIVE_RECOG["result"] = None
                        _LIVE_RECOG["remaining"] = 0
                        _LIVE_RECOG["seq"] += 1
                set_live_overlay(hands, overlay_label)
                time.sleep(0.03)
                continue

            if not fresh:
                time.sleep(0.02)
                continue

            elapsed = now - hand_since

            if mode == "letters":
                pose = samples[-1]["pose"] if samples else None
                if pose in {"I", "D"}:
                    pose_streak += 1
                else:
                    pose_streak = 0
                if shown_label in {"J", "Z"} and pose not in {"I", "D"}:
                    motion_armed = None
                    motion_since = None
                    motion_samples = []
                    votes = []
                    shown_label = None
                just_armed = False
                if pose_streak >= POSE_ARM_FRAMES and pose in {"I", "D"}:
                    if motion_armed != pose:
                        motion_armed = pose
                        motion_since = now
                        motion_samples = list(samples[-POSE_ARM_FRAMES:])
                        just_armed = True
                # Keep recording after I/D: the J/Z stroke leaves the start pose.
                if motion_armed in {"I", "D"} and samples and not just_armed:
                    motion_samples.append(samples[-1])
                    if len(motion_samples) > LIVE_BUFFER_FRAMES:
                        motion_samples = motion_samples[-LIVE_BUFFER_FRAMES:]

                tracked = motion_samples if motion_armed in {"I", "D"} else samples
                motion = interpret_letter_motion(tracked) if tracked else "unclear"
                if motion == "j":
                    result = _letter_result(
                        "J",
                        {
                            "n_hands": len(hands),
                            "used_padding": False,
                            "overlay": draw_landmarks(preview, hands),
                            "hands": hands,
                            "model": MODEL_LABELS[model_key],
                        },
                        "j",
                    )
                    overlay_label = "Lettre J"
                    shown_label = "J"
                    publish_result(result, overlay_label, hands)
                    time.sleep(0.03)
                    continue
                if motion == "z":
                    result = _letter_result(
                        "Z",
                        {
                            "n_hands": len(hands),
                            "used_padding": False,
                            "overlay": draw_landmarks(preview, hands),
                            "hands": hands,
                            "model": MODEL_LABELS[model_key],
                        },
                        "z",
                    )
                    overlay_label = "Lettre Z"
                    shown_label = "Z"
                    publish_result(result, overlay_label, hands)
                    time.sleep(0.03)
                    continue

                waiting_motion = motion_armed in {"I", "D"}
                if waiting_motion:
                    wait_elapsed = 0.0 if motion_since is None else now - motion_since
                    wait_limit = MOTION_WAIT_SECONDS
                    remaining = max(0, int(wait_limit - wait_elapsed + 0.999))
                    if wait_elapsed < wait_limit:
                        overlay_label = (
                            "Bougez le petit doigt pour J"
                            if motion_armed == "I"
                            else "Dessinez Z avec l'index"
                        )
                        with _LIVE_RECOG_LOCK:
                            if _LIVE_RECOG["state"] != "holding" or _LIVE_RECOG["remaining"] != remaining:
                                _LIVE_RECOG["state"] = "holding"
                                _LIVE_RECOG["remaining"] = remaining
                                if shown_label is None:
                                    _LIVE_RECOG["result"] = None
                                _LIVE_RECOG["seq"] += 1
                        set_live_overlay(hands, overlay_label)
                        time.sleep(0.03)
                        continue
                    if motion == "unclear":
                        result = {
                            "ok": False,
                            "reason": "motion_unclear",
                            "message": (
                                "Le mouvement n'est pas assez clair. Recommencez : "
                                "maintenez la position initiale, puis faites le geste. "
                                "Petit doigt pour J, index pour Z."
                            ),
                            "n_hands": len(hands),
                            "overlay": draw_landmarks(preview, hands),
                            "hands": hands,
                        }
                        overlay_label = "Refaites le mouvement"
                        shown_label = None
                        publish_result(result, overlay_label, hands)
                        motion_armed = None
                        motion_since = None
                        motion_samples = []
                        pose_streak = 0
                        votes = []
                        time.sleep(0.03)
                        continue

                try:
                    result = recognize_from_hands(
                        hands,
                        preview,
                        model_key=model_key,
                        models=models,
                        class_table=class_table,
                        mode="letters",
                    )
                except Exception:
                    result = {
                        "ok": False,
                        "reason": "error",
                        "n_hands": 0,
                        "overlay": preview,
                    }
                if result.get("ok"):
                    votes.append(str(result["gesture"]))
                    votes = votes[-VOTE_WINDOW:]
                    winner = majority_vote(votes)
                    if elapsed < STATIC_HOLD_SECONDS and shown_label is None:
                        overlay_label = "Analyse en cours"
                        remaining = max(0, int(STATIC_HOLD_SECONDS - elapsed + 0.999))
                        with _LIVE_RECOG_LOCK:
                            if _LIVE_RECOG["state"] != "holding" or _LIVE_RECOG["remaining"] != remaining:
                                _LIVE_RECOG["state"] = "holding"
                                _LIVE_RECOG["remaining"] = remaining
                                _LIVE_RECOG["result"] = None
                                _LIVE_RECOG["seq"] += 1
                        set_live_overlay(hands, overlay_label)
                        time.sleep(0.03)
                        continue
                    if winner is None:
                        if shown_label is None:
                            overlay_label = "Analyse en cours"
                            set_live_overlay(hands, overlay_label)
                        time.sleep(0.03)
                        continue
                    if winner != result.get("gesture"):
                        result = dict(result)
                        result["gesture"] = winner
                    overlay_label = f"Lettre {winner}"
                    shown_label = winner
                elif result.get("reason") == "motion_required":
                    overlay_label = "J et Z demandent un mouvement"
                    shown_label = None
                else:
                    overlay_label = "Resultat incertain"
                    shown_label = None
            else:
                try:
                    result = recognize_from_hands(
                        hands,
                        preview,
                        model_key=model_key,
                        models=models,
                        class_table=class_table,
                        mode="gestures",
                    )
                except Exception:
                    result = {
                        "ok": False,
                        "reason": "error",
                        "n_hands": 0,
                        "overlay": preview,
                    }
                if result.get("ok"):
                    votes.append(str(result["gesture"]))
                    votes = votes[-VOTE_WINDOW:]
                    winner = majority_vote(votes)
                    if elapsed < HOLD_SECONDS and shown_label is None:
                        overlay_label = "Analyse en cours"
                        remaining = max(0, int(HOLD_SECONDS - elapsed + 0.999))
                        with _LIVE_RECOG_LOCK:
                            if _LIVE_RECOG["state"] != "holding" or _LIVE_RECOG["remaining"] != remaining:
                                _LIVE_RECOG["state"] = "holding"
                                _LIVE_RECOG["remaining"] = remaining
                                _LIVE_RECOG["result"] = None
                                _LIVE_RECOG["seq"] += 1
                        set_live_overlay(hands, overlay_label)
                        time.sleep(0.03)
                        continue
                    if winner is None:
                        if shown_label is None:
                            overlay_label = "Analyse en cours"
                            set_live_overlay(hands, overlay_label)
                        time.sleep(0.03)
                        continue
                    if winner != result.get("gesture"):
                        result = dict(result)
                        result["gesture"] = winner
                    overlay_label = OVERLAY_GESTURE_LABELS.get(winner, str(winner).replace("_", " "))
                    shown_label = winner
                else:
                    overlay_label = "Resultat incertain"
                    shown_label = None

            publish_result(result, overlay_label, hands)
            time.sleep(0.03)

    thread = threading.Thread(target=worker, daemon=True)
    with _LIVE_RECOG_LOCK:
        _LIVE_RECOG["thread"] = thread
    thread.start()


def set_live_analysis(enabled: bool) -> None:
    with _LIVE_RECOG_LOCK:
        _LIVE_RECOG["analyze"] = bool(enabled)
        if not enabled:
            _LIVE_RECOG["result"] = None
            _LIVE_RECOG["state"] = "live" if _LIVE_RECOG["thread"] is not None else "waiting"
            _LIVE_RECOG["remaining"] = 0
            _LIVE_RECOG["seq"] += 1


def stop_live_recognition() -> None:
    _LIVE_RECOG["stop"].set()
    thread = None
    with _LIVE_RECOG_LOCK:
        thread = _LIVE_RECOG["thread"]
    if thread is not None and thread.is_alive():
        thread.join(timeout=3.0)
    with _LIVE_RECOG_LOCK:
        _LIVE_RECOG["thread"] = None
        _LIVE_RECOG["result"] = None
        _LIVE_RECOG["state"] = "waiting"
        _LIVE_RECOG["remaining"] = 0
        _LIVE_RECOG["mode"] = None
        _LIVE_RECOG["model_key"] = None
        _LIVE_RECOG["analyze"] = False
        _LIVE_RECOG["handedness"] = None


def live_recognition_snapshot() -> dict:
    with _LIVE_RECOG_LOCK:
        result = _LIVE_RECOG["result"]
        return {
            "seq": _LIVE_RECOG["seq"],
            "state": _LIVE_RECOG["state"],
            "remaining": _LIVE_RECOG["remaining"],
            "analyze": bool(_LIVE_RECOG["analyze"]),
            "handedness": _LIVE_RECOG["handedness"],
            "result": None if result is None else dict(result),
        }
