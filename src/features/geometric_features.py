"""Caracteristiques geometriques a partir des landmarks MediaPipe valides.

Ne relance pas MediaPipe, ne modifie aucune image et n'entraine aucun modele.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "datasets" / "prepared"
LANDMARKS_DIR = ROOT / "datasets" / "landmarks"
FEATURES_DIR = ROOT / "datasets" / "features"
HAGRID_LANDMARKS = LANDMARKS_DIR / "hagrid_mediapipe.parquet"
ASL_LANDMARKS = LANDMARKS_DIR / "asl_mediapipe.parquet"
OUTPUT_PATH = FEATURES_DIR / "geometric_features.parquet"

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_JOINTS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
TIP_IDS = (4, 8, 12, 16, 20)
PALM_IDS = (0, 5, 9, 13, 17)
MIN_PALM = 1e-6


def load_class_names() -> dict[str, str]:
    data = json.loads((PREPARED / "classes.json").read_text(encoding="utf-8"))
    return {item["id"]: item["name"] for item in data["classes"]}


def load_references() -> list[dict]:
    with (PREPARED / "references.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def hand_array(hand: dict) -> np.ndarray:
    pts = hand["landmarks"]
    return np.array([[p["x"], p["y"], p["z"]] for p in pts], dtype=np.float64)


def palm_length(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[9] - pts[0]))


def palm_center(pts: np.ndarray) -> np.ndarray:
    return pts[list(PALM_IDS)].mean(axis=0)


def hand_orientation(pts: np.ndarray) -> float:
    delta = pts[9] - pts[0]
    return float(math.atan2(delta[0], -delta[1]))


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < MIN_PALM or n2 < MIN_PALM:
        return math.nan
    cosine = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


def normalize_hand(pts: np.ndarray) -> tuple[np.ndarray, float, float]:
    scale = palm_length(pts)
    orient = hand_orientation(pts)
    centered = pts - pts[0]
    if scale < MIN_PALM:
        return centered, scale, orient
    scaled = centered / scale
    # Aligne poignet -> MCP majeur vers le haut, sans perdre l'orientation globale
    # qui est conservee a part.
    cos_a = math.cos(-orient)
    sin_a = math.sin(-orient)
    rotated = scaled.copy()
    x = scaled[:, 0]
    y = scaled[:, 1]
    rotated[:, 0] = cos_a * x - sin_a * y
    rotated[:, 1] = sin_a * x + cos_a * y
    return rotated, scale, orient


def hand_feature_names(slot: int) -> list[str]:
    prefix = f"h{slot}"
    names = [f"{prefix}_orient"]
    for idx in range(1, 21):
        names.extend([f"{prefix}_lm{idx}_x", f"{prefix}_lm{idx}_y", f"{prefix}_lm{idx}_z"])
    names.extend([f"{prefix}_ext_{name}" for name in FINGER_NAMES])
    for name in FINGER_NAMES:
        names.extend([f"{prefix}_ang_{name}_mcp", f"{prefix}_ang_{name}_pip", f"{prefix}_ang_{name}_dip"])
    for i, left in enumerate(FINGER_NAMES):
        for right in FINGER_NAMES[i + 1 :]:
            names.append(f"{prefix}_tip_{left}_{right}")
    for name in FINGER_NAMES:
        names.append(f"{prefix}_tip_palm_{name}")
    return names


PAIR_FEATURE_NAMES = (
    "pair_rel_x",
    "pair_rel_y",
    "pair_rel_z",
    "pair_orient_diff",
    "pair_palm_dist",
)
FEATURE_NAMES = hand_feature_names(0) + hand_feature_names(1) + list(PAIR_FEATURE_NAMES)
H0_MODEL_FEATURE_NAMES = [name for name in hand_feature_names(0) if name != "h0_lm9_x"]
CLASSICAL_FEATURE_NAMES = H0_MODEL_FEATURE_NAMES + ["h0_handedness_code", "n_hands"]

# Seuils valides sur le train uniquement. Representation experimentale,
# distincte des 97 variables du SVM de reference.
COND_PAIR_CLOSE = 3.75
COND_PAIR_FAR = 4.75
COND_DY_BIMANUAL = 0.05
COND_DY_ONE_HAND = 0.08
PAIR_HAND_ORDER = "left_then_right"


def compute_hand_features(hand: dict) -> dict[str, float]:
    pts = hand_array(hand)
    norm, scale, orient = normalize_hand(pts)
    out: dict[str, float] = {"orient": orient}
    if scale < MIN_PALM or not np.isfinite(norm).all():
        for name in hand_feature_names(0):
            key = name[3:]
            out[key] = math.nan
        out["orient"] = math.nan
        return out

    for idx in range(1, 21):
        out[f"lm{idx}_x"] = float(norm[idx, 0])
        out[f"lm{idx}_y"] = float(norm[idx, 1])
        out[f"lm{idx}_z"] = float(norm[idx, 2])

    wrist = pts[0]
    for name, tip in zip(FINGER_NAMES, TIP_IDS):
        out[f"ext_{name}"] = float(np.linalg.norm(pts[tip] - wrist) / scale)

    for name, joints in FINGER_JOINTS.items():
        a, b, c, d = joints
        out[f"ang_{name}_mcp"] = joint_angle(pts[0], pts[a], pts[b])
        out[f"ang_{name}_pip"] = joint_angle(pts[a], pts[b], pts[c])
        out[f"ang_{name}_dip"] = joint_angle(pts[b], pts[c], pts[d])

    for i, left in enumerate(FINGER_NAMES):
        for j, right in enumerate(FINGER_NAMES[i + 1 :], start=i + 1):
            out[f"tip_{left}_{right}"] = float(np.linalg.norm(pts[TIP_IDS[i]] - pts[TIP_IDS[j]]) / scale)

    center = palm_center(pts)
    for name, tip in zip(FINGER_NAMES, TIP_IDS):
        out[f"tip_palm_{name}"] = float(np.linalg.norm(pts[tip] - center) / scale)
    return out


def compute_pair_features(hand0: dict, hand1: dict) -> dict[str, float]:
    """Caracteristiques relationnelles dans le repere image d'origine.

    hand0 et hand1 sont pris dans l'ordre d'extraction stable: Left, puis Right,
    puis poignet le plus a gauche. Aucune correction de lateralite n'est
    appliquee avant ce calcul.

    Repere:
    - x croit vers la droite de l'image, y croit vers le bas, z est la
      profondeur MediaPipe;
    - pair_rel_x = (poignet_1.x - poignet_0.x) / taille_moyenne_des_paumes.
      Une valeur positive signifie que la seconde main est a droite de la
      premiere dans l'image d'origine, sans miroir Left/Right;
    - pair_rel_y et pair_rel_z suivent le meme delta de poignets, normalise;
    - pair_orient_diff = orientation(hand1) - orientation(hand0), ramene
      dans [-pi, pi]. L'orientation d'une main est atan2(dx, -dy) du vecteur
      poignet -> MCP majeur, dans le meme repere image d'origine;
    - pair_palm_dist est la distance entre centres de paume, normalisee par
      la taille moyenne des paumes. Elle est independante de l'ordre.
    """
    pts0 = hand_array(hand0)
    pts1 = hand_array(hand1)
    scale = 0.5 * (palm_length(pts0) + palm_length(pts1))
    if scale < MIN_PALM:
        return {name: math.nan for name in PAIR_FEATURE_NAMES}
    delta = (pts1[0] - pts0[0]) / scale
    orient_diff = hand_orientation(pts1) - hand_orientation(pts0)
    orient_diff = (orient_diff + math.pi) % (2 * math.pi) - math.pi
    palm_dist = float(np.linalg.norm(palm_center(pts1) - palm_center(pts0)) / scale)
    return {
        "pair_rel_x": float(delta[0]),
        "pair_rel_y": float(delta[1]),
        "pair_rel_z": float(delta[2]),
        "pair_orient_diff": float(orient_diff),
        "pair_palm_dist": palm_dist,
    }


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


# Right = 0, Left = 1. Encodage stable pour RF et SVM.
HANDEDNESS_CODE = {"Right": 0, "Left": 1}
H0_X_NAMES = tuple(f"h0_lm{idx}_x" for idx in range(1, 21))
H0_MIRROR_INVARIANT_NAMES = tuple(
    name
    for name in hand_feature_names(0)
    if name not in H0_X_NAMES and name != "h0_orient"
)


def encode_handedness(handedness: str) -> int:
    if handedness not in HANDEDNESS_CODE:
        raise ValueError(f"lateralite inconnue: {handedness}")
    return HANDEDNESS_CODE[handedness]


def mirror_hand_landmarks_x(hand: dict) -> dict:
    """Reflexion horizontale dans le plan image: (x, y, z) -> (-x, y, z)."""
    mirrored = {
        "handedness": "Right" if hand.get("handedness") == "Left" else "Left",
        "handedness_score": hand.get("handedness_score"),
        "mp_index": hand.get("mp_index"),
        "slot": hand.get("slot"),
        "landmarks": [
            {
                "x": -float(point["x"]),
                "y": float(point["y"]),
                "z": None if point["z"] is None else float(point["z"]),
            }
            for point in hand["landmarks"]
        ],
    }
    return mirrored


def hand_x_names(slot: int) -> tuple[str, ...]:
    return tuple(f"h{slot}_lm{idx}_x" for idx in range(1, 21))


def canonicalize_hand_features(features: dict, slot: int, handedness: str) -> dict:
    """Place une main Left du slot demande dans le repere canonique Right.

    La correction est independante pour chaque main. Les NaN restent NaN.
    Les caracteristiques pair_* ne sont pas modifiees ici: elles restent
    dans le repere image d'origine.
    """
    encode_handedness(handedness)
    out = dict(features)
    if handedness != "Left":
        return out
    orient_name = f"h{slot}_orient"
    orient = out.get(orient_name)
    if not is_missing(orient):
        out[orient_name] = -float(orient)
    for name in hand_x_names(slot):
        value = out.get(name)
        if not is_missing(value):
            out[name] = -float(value)
    return out


def canonicalize_h0_features(features: dict, handedness: str) -> dict:
    """Place une main Left dans le repere canonique des mains Right.

    Apres centrage, echelle et rotation, la reflexion horizontale equivaudrait a:
    - h0_lm*_x -> -h0_lm*_x
    - h0_orient -> -h0_orient
    - y, z, distances, angles et extensions inchanges
    Les mains Right restent inchangees. Les NaN restent NaN.
    """
    return canonicalize_hand_features(features, 0, handedness)


def attach_h0_laterality(features: dict, handedness: str | None) -> dict:
    out = dict(features)
    if handedness is None:
        out["h0_handedness"] = None
        out["h0_handedness_code"] = math.nan
        return out
    out["h0_handedness"] = handedness
    out["h0_handedness_code"] = encode_handedness(handedness)
    return out


def load_h0_handedness() -> dict[str, str | None]:
    mapping: dict[str, str | None] = {}
    for path in (HAGRID_LANDMARKS, ASL_LANDMARKS):
        rows = pq.read_table(path, columns=["sample_id", "hands"]).to_pylist()
        for rec in rows:
            hands = rec["hands"] or []
            mapping[rec["sample_id"]] = None if not hands else hands[0].get("handedness")
    return mapping


def apply_h0_laterality_correction(features: dict, handedness: str | None) -> dict:
    """Corrige h0 a la lecture. N'ecrit aucun fichier."""
    if handedness is None:
        return attach_h0_laterality(features, None)
    return attach_h0_laterality(canonicalize_h0_features(features, handedness), handedness)


def attach_slot_laterality(features: dict, slot: int, handedness: str | None) -> dict:
    out = dict(features)
    prefix = f"h{slot}"
    if handedness is None:
        out[f"{prefix}_handedness"] = None
        out[f"{prefix}_handedness_code"] = math.nan
        return out
    out[f"{prefix}_handedness"] = handedness
    out[f"{prefix}_handedness_code"] = encode_handedness(handedness)
    return out


def apply_slot_laterality_correction(features: dict, slot: int, handedness: str | None) -> dict:
    """Corrige une main a la lecture, independamment de l'autre slot."""
    if handedness is None:
        return attach_slot_laterality(features, slot, None)
    corrected = canonicalize_hand_features(features, slot, handedness)
    return attach_slot_laterality(corrected, slot, handedness)


def empty_features() -> dict[str, float]:
    return {name: math.nan for name in FEATURE_NAMES}


def hand_is_valid(hand: dict | None) -> bool:
    """Une main est valide si ses 21 landmarks produisent des caracteristiques finies."""
    if not hand or not isinstance(hand, dict):
        return False
    landmarks = hand.get("landmarks")
    if landmarks is None or len(landmarks) < 21:
        return False
    try:
        pts = hand_array(hand)
    except (TypeError, ValueError, KeyError, IndexError):
        return False
    if pts.shape != (21, 3) or not np.isfinite(pts[:, :2]).all():
        return False
    scale = palm_length(pts)
    if not math.isfinite(scale) or scale < MIN_PALM:
        return False
    computed = compute_hand_features(hand)
    return all(not is_missing(computed[key]) and math.isfinite(computed[key]) for key in computed)


def wrist_y(hand: dict) -> float:
    return float(hand["landmarks"][0]["y"])


def select_higher_wrist_index(hand0: dict, hand1: dict) -> int:
    """Poignet le plus haut: y image plus petit. En cas d'egalite, slot 0."""
    return 0 if wrist_y(hand0) <= wrist_y(hand1) else 1


def decide_two_hand_status(hand0: dict, hand1: dict, pair_palm_dist) -> str:
    """Decision geometrique pour deux mains. Aucune annotation n'est utilisee.

    - invalid: au moins une main est invalide ou degeneree;
    - ambiguous: mains valides mais pair_palm_dist manquant, ou signaux
      intermediaires;
    - bimanual / one_hand_selected: regles a seuils valides sur le train.
    """
    if not hand_is_valid(hand0) or not hand_is_valid(hand1):
        return "invalid"
    if is_missing(pair_palm_dist):
        return "ambiguous"
    dist = float(pair_palm_dist)
    dy = abs(wrist_y(hand0) - wrist_y(hand1))
    if dist <= COND_PAIR_CLOSE:
        return "bimanual"
    if dy <= COND_DY_BIMANUAL:
        return "bimanual"
    if dist >= COND_PAIR_FAR and dy >= COND_DY_ONE_HAND:
        return "one_hand_selected"
    return "ambiguous"


def _write_hand_features(features: dict, slot: int, hand: dict) -> None:
    computed = compute_hand_features(hand)
    for key, value in computed.items():
        features[f"h{slot}_{key}"] = value


def _empty_representation(n_hands_detected: int, status: str) -> dict:
    features = empty_features()
    features = attach_slot_laterality(features, 0, None)
    features = attach_slot_laterality(features, 1, None)
    return {
        "n_hands_detected": n_hands_detected,
        "representation_status": status,
        "active_slot": None,
        "pair_order": PAIR_HAND_ORDER,
        "features": features,
    }


def represent_hands_conditional(hands: list[dict] | None) -> dict:
    """Representation conditionnelle experimentale, sans annotation.

    n_hands=1: representation actuelle, lateralite de cette main.
    n_hands=2: regles conditionnelles. Les pair_* sont calculees dans le
    repere d'origine, avant correction individuelle de lateralite.
    Cette sortie n'est pas le vecteur de 97 variables du SVM de reference.
    """
    detected = [] if hands is None else list(hands)
    n_detected = len(detected)
    if n_detected == 0:
        return _empty_representation(0, "no_hand")

    if n_detected == 1:
        hand = detected[0]
        if not hand_is_valid(hand):
            return _empty_representation(1, "invalid")
        features = empty_features()
        _write_hand_features(features, 0, hand)
        features = apply_slot_laterality_correction(features, 0, hand.get("handedness"))
        features = attach_slot_laterality(features, 1, None)
        return {
            "n_hands_detected": 1,
            "representation_status": "one_hand",
            "active_slot": 0,
            "pair_order": PAIR_HAND_ORDER,
            "features": features,
        }

    hand0, hand1 = detected[0], detected[1]
    if not hand_is_valid(hand0) or not hand_is_valid(hand1):
        return _empty_representation(n_detected, "invalid")

    # pair_* dans l'ordre d'extraction, avant toute correction de lateralite.
    pair = compute_pair_features(hand0, hand1)
    status = decide_two_hand_status(hand0, hand1, pair.get("pair_palm_dist"))
    if status == "invalid":
        return _empty_representation(n_detected, "invalid")

    features = empty_features()
    if status == "one_hand_selected":
        active_slot = select_higher_wrist_index(hand0, hand1)
        active = detected[active_slot]
        _write_hand_features(features, 0, active)
        features = apply_slot_laterality_correction(features, 0, active.get("handedness"))
        features = attach_slot_laterality(features, 1, None)
        return {
            "n_hands_detected": n_detected,
            "representation_status": "one_hand_selected",
            "active_slot": active_slot,
            "pair_order": PAIR_HAND_ORDER,
            "features": features,
        }

    _write_hand_features(features, 0, hand0)
    _write_hand_features(features, 1, hand1)
    features.update(pair)
    features = apply_slot_laterality_correction(features, 0, hand0.get("handedness"))
    features = apply_slot_laterality_correction(features, 1, hand1.get("handedness"))
    return {
        "n_hands_detected": n_detected,
        "representation_status": status,
        "active_slot": None,
        "pair_order": PAIR_HAND_ORDER,
        "features": features,
    }


def features_from_hands(hands: list[dict]) -> tuple[dict[str, float], str]:
    feats = empty_features()
    n_hands = len(hands)
    if n_hands == 0:
        return feats, "no_hand"
    status = "one_hand" if n_hands == 1 else "two_hands"
    for slot, hand in enumerate(hands[:2]):
        computed = compute_hand_features(hand)
        if any(math.isnan(computed[key]) for key in computed):
            status = "degenerate_hand"
        for key, value in computed.items():
            feats[f"h{slot}_{key}"] = value
    if n_hands >= 2:
        feats.update(compute_pair_features(hands[0], hands[1]))
    return feats, status


def load_landmark_rows() -> list[dict]:
    rows = []
    for path in (HAGRID_LANDMARKS, ASL_LANDMARKS):
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def build_table() -> pa.Table:
    class_names = load_class_names()
    landmark_rows = load_landmark_rows()
    records = []
    for rec in landmark_rows:
        hands = rec["hands"] or []
        feats, feature_status = features_from_hands(hands)
        row = {
            "sample_id": rec["sample_id"],
            "source": rec["dataset"],
            "class_id": rec["class_id"],
            "class_name": class_names[rec["class_id"]],
            "class_index": int(rec["class_index"]),
            "split": rec["split"],
            "subject_id": rec["subject_id"],
            "sha256": rec["sha256"],
            "parquet_path": rec["parquet_path"],
            "row_index": int(rec["row_index"]),
            "image_id": rec["image_id"],
            "n_hands": int(rec["n_hands"]),
            "feature_status": feature_status,
            "usable_for_landmarks": feature_status in {"one_hand", "two_hands"},
        }
        row.update(feats)
        records.append(row)

    fields = [
        pa.field("sample_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("class_id", pa.string()),
        pa.field("class_name", pa.string()),
        pa.field("class_index", pa.int16()),
        pa.field("split", pa.string()),
        pa.field("subject_id", pa.string()),
        pa.field("sha256", pa.string()),
        pa.field("parquet_path", pa.string()),
        pa.field("row_index", pa.int32()),
        pa.field("image_id", pa.string()),
        pa.field("n_hands", pa.int8()),
        pa.field("feature_status", pa.string()),
        pa.field("usable_for_landmarks", pa.bool_()),
    ]
    fields.extend(pa.field(name, pa.float32()) for name in FEATURE_NAMES)
    schema = pa.schema(fields)
    return pa.Table.from_pylist(records, schema=schema)


def verify_features(table: pa.Table) -> dict:
    rows = table.to_pylist()
    refs = load_references()
    ref_by_id = {r["sample_id"]: r for r in refs}
    problems = []
    if len(FEATURE_NAMES) != len(set(FEATURE_NAMES)):
        problems.append("noms de caracteristiques dupliques")
    if table.num_rows != len(refs):
        problems.append(f"effectif {table.num_rows} != references {len(refs)}")
    ids = [r["sample_id"] for r in rows]
    if set(ids) != set(ref_by_id):
        problems.append("sample_id differents des references preparees")
    if len(ids) != len(set(ids)):
        problems.append("sample_id dupliques")

    n_inf = 0
    n_bad_missing = 0
    n_geom = 0
    n_image_missing = 0
    status_counts = Counter()
    split_ids = defaultdict(set)
    source_split_subject = defaultdict(lambda: defaultdict(set))
    by_source_class = defaultdict(lambda: Counter())

    for rec in rows:
        ref = ref_by_id.get(rec["sample_id"])
        status_counts[rec["feature_status"]] += 1
        split_ids[rec["split"]].add(rec["sample_id"])
        source_split_subject[rec["source"]][rec["split"]].add(rec["subject_id"])
        by_source_class[rec["source"]][rec["class_id"]] += 1
        if ref is None:
            problems.append(f"reference absente pour {rec['sample_id']}")
            break
        for key in ("split", "class_id", "subject_id", "sha256", "parquet_path", "image_id"):
            left = rec[key] if key != "source" else rec["source"]
            right = ref["dataset"] if key == "source" else ref[key]
            if key == "source":
                continue
            if str(rec[key]) != str(ref[key]):
                problems.append(f"{key} incoherent pour {rec['sample_id']}")
                break
        if rec["source"] != ref["dataset"] or int(rec["row_index"]) != int(ref["row_index"]):
            problems.append(f"lien image incoherent pour {rec['sample_id']}")
            break
        image_path = ROOT / rec["parquet_path"]
        if not image_path.exists():
            n_image_missing += 1

        values = [rec[name] for name in FEATURE_NAMES]
        if any((not is_missing(v)) and (not math.isfinite(v)) for v in values):
            n_inf += 1
        if rec["n_hands"] == 0:
            if rec["feature_status"] != "no_hand" or rec["usable_for_landmarks"]:
                n_bad_missing += 1
            if any(not is_missing(v) for v in values):
                n_bad_missing += 1
        elif rec["n_hands"] == 1:
            if rec["feature_status"] not in {"one_hand", "degenerate_hand"}:
                n_bad_missing += 1
            hand1 = [rec[name] for name in FEATURE_NAMES if name.startswith("h1_")]
            pair = [rec[name] for name in PAIR_FEATURE_NAMES]
            if rec["feature_status"] == "one_hand":
                if any(is_missing(rec[name]) for name in FEATURE_NAMES if name.startswith("h0_")):
                    n_bad_missing += 1
                if any(not is_missing(v) for v in hand1 + pair):
                    n_bad_missing += 1
        elif rec["n_hands"] == 2:
            if rec["feature_status"] not in {"two_hands", "degenerate_hand"}:
                n_bad_missing += 1
            if rec["feature_status"] == "two_hands" and any(is_missing(v) for v in values):
                n_bad_missing += 1

        if rec["usable_for_landmarks"]:
            # Paume normalisee: distance lm9-origine ~= 1 apres mise a l'echelle.
            x, y, z = rec["h0_lm9_x"], rec["h0_lm9_y"], rec["h0_lm9_z"]
            palm = math.sqrt(x * x + y * y + z * z)
            if abs(palm - 1.0) > 0.05:
                n_geom += 1
            for finger in FINGER_NAMES:
                for joint in ("mcp", "pip", "dip"):
                    angle = rec[f"h0_ang_{finger}_{joint}"]
                    if is_missing(angle) or angle < 0 or angle > 180:
                        n_geom += 1

    leak_ids = (split_ids["train"] & split_ids["val"]) | (split_ids["train"] & split_ids["test"]) | (
        split_ids["val"] & split_ids["test"]
    )
    if leak_ids:
        problems.append(f"{len(leak_ids)} sample_id presents dans plusieurs splits")
    for source, splits in source_split_subject.items():
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = splits[a] & splits[b]
            if overlap:
                problems.append(f"sujets communs {source} {a}/{b}: {len(overlap)}")
    if n_inf:
        problems.append(f"{n_inf} lignes avec valeur infinie ou non finie")
    if n_bad_missing:
        problems.append(f"{n_bad_missing} incoherences de valeurs manquantes")
    if n_geom:
        problems.append(f"{n_geom} incoherences geometriques")
    if n_image_missing:
        problems.append(f"{n_image_missing} liens image introuvables")

    usable = sum(1 for r in rows if r["usable_for_landmarks"])
    return {
        "n_rows": len(rows),
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "n_usable": usable,
        "n_unusable": len(rows) - usable,
        "feature_status": dict(status_counts),
        "n_hands": dict(Counter(r["n_hands"] for r in rows)),
        "by_source": {
            source: {
                "n": sum(by_source_class[source].values()),
                "n_hands": dict(Counter(r["n_hands"] for r in rows if r["source"] == source)),
                "usable": sum(1 for r in rows if r["source"] == source and r["usable_for_landmarks"]),
            }
            for source in sorted(by_source_class)
        },
        "problems": problems,
        "ok": not problems,
    }


def main() -> None:
    if not HAGRID_LANDMARKS.exists() or not ASL_LANDMARKS.exists():
        raise FileNotFoundError("Landmarks MediaPipe valides introuvables")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    table = build_table()
    tmp_path = OUTPUT_PATH.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(OUTPUT_PATH)
    verification = verify_features(pq.read_table(OUTPUT_PATH))
    summary = {
        "output": str(OUTPUT_PATH.relative_to(ROOT).as_posix()),
        "n_features": len(FEATURE_NAMES),
        "verification": {k: v for k, v in verification.items() if k != "feature_names"},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not verification["ok"]:
        raise RuntimeError("Verification des caracteristiques echouee")


if __name__ == "__main__":
    main()
