"""Application Streamlit de demonstration — Hand Gesture Recognition."""

from __future__ import annotations

import hashlib
import sys
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "inference"))

from recognize import (  # noqa: E402
    camera_snapshot,
    live_recognition_snapshot,
    load_class_table,
    load_landmarkers,
    load_reference_models,
    live_preview_url,
    recognize_rgb,
    request_stop_capture,
    rgb_from_image,
    set_live_analysis,
    start_live_camera,
    start_live_recognition,
    stop_live_recognition,
)

NO_HAND_MESSAGE = (
    "Nous n'avons pas réussi à détecter une main. "
    "Essayez de mieux la positionner face à la caméra."
)
RECOGNITION_ERROR_MESSAGE = (
    "La reconnaissance n'a pas pu aboutir. Essayez avec une photo plus nette, "
    "en gardant votre main bien visible."
)
MOTION_REQUIRED_MESSAGE = (
    "Les lettres J et Z demandent un mouvement. "
    "Une seule photo ne permet pas de les confirmer. "
    "Utilisez la caméra : le petit doigt pour J, l'index pour Z."
)
MOTION_UNCLEAR_MESSAGE = (
    "Le mouvement n'est pas assez clair. Refaites le geste : "
    "petit doigt pour J, index pour Z."
)
MODE_OPTIONS = {
    "Lettres": "letters",
    "Gestes": "gestures",
}
GESTURE_LABELS = {
    "call": "appel téléphonique",
    "dislike": "pouce vers le bas",
    "fist": "poing",
    "four": "quatre",
    "grabbing": "saisie",
    "grip": "prise",
    "hand_heart": "cœur avec les mains",
    "hand_heart2": "cœur avec les mains",
    "holy": "mains jointes",
    "like": "pouce vers le haut",
    "little_finger": "auriculaire",
    "middle_finger": "majeur",
    "mute": "silence",
    "ok": "OK",
    "one": "un",
    "palm": "paume",
    "peace": "paix",
    "peace_inverted": "paix inversée",
    "point": "pointer",
    "rock": "rock",
    "stop": "stop",
    "stop_inverted": "stop inversé",
    "take_picture": "prendre une photo",
    "three": "trois",
    "three2": "trois",
    "three3": "trois",
    "three_gun": "pistolet à trois doigts",
    "thumb_index": "pouce et index",
    "thumb_index2": "pouce et index",
    "timeout": "temps mort",
    "two_up": "deux doigts",
    "two_up_inverted": "deux doigts inversés",
    "xsign": "croix",
}

st.set_page_config(
    page_title="Hand Gesture Recognition",
    page_icon="✋",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1280px;}
    h1 {letter-spacing: -0.02em;}
    [data-testid="stSidebar"] {display: none;}
    .live-preview-wrap img {
        width: 100%;
        max-height: min(42vh, 340px);
        object-fit: contain;
        border-radius: 12px;
        display: block;
        background: #111;
    }
    .live-result-panel {
        background: #ffffff;
        border: 1px solid #d9e4de;
        border-radius: 16px;
        padding: 1.15rem 1.2rem 1.25rem 1.2rem;
        min-height: 220px;
        box-shadow: 0 8px 24px rgba(23, 63, 54, 0.06);
        position: sticky;
        top: 0.8rem;
    }
    .live-result-panel .gesture-name {
        font-size: 2.7rem;
        line-height: 1.15;
    }
    .hero {
        background: linear-gradient(135deg, #173f36 0%, #1f6f5b 100%);
        color: #f7f5f2;
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
    }
    .hero p {margin: 0.45rem 0 0 0; color: #e4efe9; max-width: 52rem;}
    .steps {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.8rem;
        margin: 0.4rem 0 1.2rem 0;
    }
    .step {
        background: #ffffff;
        border: 1px solid #d9e4de;
        border-radius: 16px;
        padding: 1rem 1.05rem;
    }
    .step strong {color: #173f36;}
    .result-card {
        background: #ffffff;
        border: 1px solid #d9e4de;
        border-radius: 16px;
        padding: 1.1rem 1.2rem 1.2rem 1.2rem;
        box-shadow: 0 8px 24px rgba(23, 63, 54, 0.06);
    }
    .gesture-name {
        font-size: 2.4rem;
        font-weight: 700;
        color: #173f36;
        margin: 0.15rem 0 0.4rem 0;
    }
    .muted {color: #5b675f; font-size: 0.95rem;}
    .metric-table {width: 100%; border-collapse: collapse;}
    .metric-table th, .metric-table td {
        text-align: left;
        padding: 0.55rem 0.4rem;
        border-bottom: 1px solid #e4ece8;
    }
    @media (max-width: 800px) {
        .steps {grid-template-columns: 1fr;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Préparation de l'application...")
def cached_resources():
    return {
        "models": load_reference_models(),
        "landmarkers": load_landmarkers(),
        "classes": load_class_table(),
    }


def display_result_name(name: str, mode: str) -> str:
    if mode == "letters":
        return name
    return GESTURE_LABELS.get(name, name.replace("_", " "))


def image_key(image_bytes: bytes, prefix: str) -> str:
    digest = hashlib.sha256(image_bytes).hexdigest()
    return f"{prefix}:{digest}"


def render_live_preview() -> None:
    host = "127.0.0.1"
    try:
        host_header = st.context.headers.get("Host", "127.0.0.1")
        host = str(host_header).split(":")[0]
    except Exception:
        host = "127.0.0.1"
    st.markdown(
        f"""
        <div class="live-preview-wrap">
            <img src="{live_preview_url(host)}" alt="Caméra en direct" />
            <p style="text-align:center; color:#5b675f; margin:0.45rem 0 0.2rem 0;">Caméra en direct</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(result: dict) -> None:
    if not result["ok"]:
        if result["reason"] == "no_hand":
            message = NO_HAND_MESSAGE
        elif result["reason"] == "motion_required":
            message = result.get("message") or MOTION_REQUIRED_MESSAGE
        elif result["reason"] == "motion_unclear":
            message = result.get("message") or MOTION_UNCLEAR_MESSAGE
        elif result.get("message"):
            message = result["message"]
        else:
            message = RECOGNITION_ERROR_MESSAGE
        st.warning(message)
        return

    mode = result.get("mode", "gestures")
    shown_name = display_result_name(result["gesture"], mode)
    if result.get("still_note"):
        st.info(result["still_note"])
    if result.get("uncertain"):
        if mode == "letters":
            st.warning(
                "Le résultat est incertain. La lettre proposée est "
                f"{shown_name}, mais une autre lettre est très proche. "
                "Réessayez en montrant mieux votre main."
            )
            caption = "Lettre proposée"
        else:
            st.warning(
                "Le résultat est incertain. Le geste proposé est "
                f"{shown_name}, mais un autre geste est très proche. "
                "Réessayez en montrant mieux votre main."
            )
            caption = "Geste proposé"
    elif mode == "letters":
        caption = "Voici la lettre reconnue"
    else:
        caption = "Voici le geste reconnu"

    st.markdown(
        f"""
        <div class="result-card live-result-panel">
            <div class="muted">{caption}</div>
            <div class="gesture-name">{shown_name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_recognition(image: Image.Image, model_key: str, mode: str, resources: dict) -> dict:
    rgb = rgb_from_image(image)
    return recognize_rgb(
        rgb,
        model_key=model_key,
        models=resources["models"],
        landmarkers=resources["landmarkers"],
        class_table=resources["classes"],
        mode=mode,
    )


@st.fragment(run_every=0.2)
def live_camera_panel(recognition_mode: str) -> None:
    if not st.session_state.get("webcam_mode_active") or not st.session_state.get("live_camera_on"):
        return

    status = camera_snapshot()
    if status["error"] is not None:
        st.warning("La caméra n'a pas pu être utilisée.")
        return

    if not status["has_frame"]:
        st.info("Ouverture de la caméra...")
        return

    snapshot = live_recognition_snapshot()
    if snapshot.get("handedness") in {"Left", "Right"}:
        hand_label = "main gauche" if snapshot["handedness"] == "Left" else "main droite"
        st.caption(f"Main détectée : {hand_label}.")

    if not snapshot.get("analyze"):
        st.info("Caméra en direct. Cliquez sur Commencer la reconnaissance.")
        return

    if snapshot["result"] is not None:
        render_result(snapshot["result"])
        return

    if snapshot["state"] == "holding":
        title = "Analyse en cours"
        remaining = snapshot.get("remaining") or 0
        detail = (
            "Si c'est un J, bougez le petit doigt. Si c'est un Z, dessinez avec l'index."
            if recognition_mode == "letters"
            else "Gardez le geste visible."
        )
        if recognition_mode == "letters" and remaining:
            detail = f"{detail} Encore {remaining} s."
    elif recognition_mode == "letters":
        title = "Montrez la lettre"
        detail = "Pour J, partez de I. Pour Z, partez de D."
    else:
        title = "Montrez le geste"
        detail = "Une ou deux mains, bien visibles."

    st.markdown(
        f"""
        <div class="live-result-panel">
            <div class="muted">Résultat</div>
            <div class="gesture-name">{title}</div>
            <div class="muted">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


resources = cached_resources().copy()

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.result_key = None
if "result_image_key" not in st.session_state:
    st.session_state.result_image_key = None
if "live_camera_on" not in st.session_state:
    st.session_state.live_camera_on = False
if "webcam_mode_active" not in st.session_state:
    st.session_state.webcam_mode_active = False
if "live_analysis_on" not in st.session_state:
    st.session_state.live_analysis_on = False
if "model_label" not in st.session_state:
    st.session_state.model_label = "SVM"
if "recognition_mode_label" not in st.session_state:
    st.session_state.recognition_mode_label = "Gestes"
st.session_state.model_key = "svm" if st.session_state.model_label == "SVM" else "rf"

camera_focus = bool(st.session_state.get("live_camera_on"))
if camera_focus:
    st.markdown(
        """
        <div class="hero" style="padding:0.9rem 1.2rem; margin-bottom:0.8rem;">
            <h1 style="margin:0; color:#f7f5f2; font-size:1.7rem;">Hand Gesture Recognition</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="hero">
            <h1 style="margin:0; color:#f7f5f2;">Hand Gesture Recognition</h1>
            <p>
                Choisissez Lettres ou Gestes, montrez votre main, puis découvrez le résultat.
                Aucune connaissance technique n'est nécessaire.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Comment ça marche ?")
    st.markdown(
        """
        <div class="steps">
            <div class="step"><strong>1.</strong> Choisissez Lettres ou Gestes.</div>
            <div class="step"><strong>2.</strong> Importez une photo ou utilisez la caméra.</div>
            <div class="step"><strong>3.</strong> Découvrez la lettre ou le geste reconnu.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("Prétraitements avant détection"):
    locked = st.session_state.live_camera_on
    if locked:
        st.caption("Arrêtez la caméra pour modifier les réglages.")
    restore = st.checkbox("Déconvolution de Landweber", disabled=locked)
    length = st.slider("Longueur du flou (pixels)", 3, 21, 7, 2, disabled=locked or not restore)
    angle = st.slider("Direction du flou (degrés)", 0, 179, 0, disabled=locked or not restore)
    clahe = st.checkbox("Contraste local (CLAHE)", disabled=locked)
options = (restore, clahe, length, angle)
resources["landmarkers"] = dict(resources["landmarkers"], options=options)


st.radio(
    "Que voulez-vous reconnaître ?",
    options=list(MODE_OPTIONS),
    horizontal=True,
    key="recognition_mode_label",
)
recognition_mode = MODE_OPTIONS[st.session_state.recognition_mode_label]

mode = st.radio(
    "Comment voulez-vous montrer votre main ?",
    options=["Choisir une photo", "Utiliser la caméra"],
    horizontal=True,
)

current_image = None
current_key = None
webcam_mode = mode == "Utiliser la caméra"

if webcam_mode:
    st.session_state.webcam_mode_active = True
else:
    st.session_state.webcam_mode_active = False
    st.session_state.live_analysis_on = False
    stop_live_recognition()
    if st.session_state.live_camera_on or camera_snapshot()["running"]:
        request_stop_capture()
    st.session_state.live_camera_on = False

if mode == "Choisir une photo":
    uploaded = st.file_uploader("Choisir une photo", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        current_image = Image.open(BytesIO(image_bytes))
        current_key = image_key(image_bytes, "photo")
        st.image(current_image, caption="Photo choisie", width="stretch")
        if recognition_mode == "letters":
            st.caption(
                "Les lettres J et Z demandent un mouvement. "
                "Une seule photo ne permet pas de les confirmer."
            )
else:
    if recognition_mode == "letters":
        st.write(
            "Démarrez la caméra pour voir votre main en direct. "
            "Pour une lettre fixe, gardez la forme. "
            "Pour J, maintenez la forme I puis bougez le petit doigt. "
            "Pour Z, maintenez la forme D puis dessinez un Z avec l'index."
        )
    else:
        st.write(
            "Démarrez la caméra pour voir votre main en direct, "
            "puis lancez la reconnaissance. "
            "Montrez le geste, avec une ou deux mains."
        )

    start_col, analyze_col, stop_col = st.columns(3)
    start_clicked = start_col.button("Démarrer", type="primary", disabled=st.session_state.live_camera_on)
    analyze_clicked = analyze_col.button(
        "Commencer la reconnaissance",
        disabled=(not st.session_state.live_camera_on) or st.session_state.live_analysis_on,
    )
    stop_clicked = stop_col.button("Arrêter", disabled=not st.session_state.live_camera_on)

    if start_clicked:
        start_live_camera()
        start_live_recognition(
            recognition_mode,
            st.session_state.model_key,
            resources["models"],
            resources["landmarkers"],
            resources["classes"],
        )
        set_live_analysis(False)
        st.session_state.live_camera_on = True
        st.session_state.live_analysis_on = False
        st.rerun()

    if analyze_clicked and st.session_state.live_camera_on:
        start_live_recognition(
            recognition_mode,
            st.session_state.model_key,
            resources["models"],
            resources["landmarkers"],
            resources["classes"],
        )
        set_live_analysis(True)
        st.session_state.live_analysis_on = True
        st.rerun()

    if stop_clicked:
        st.session_state.live_analysis_on = False
        st.session_state.live_camera_on = False
        stop_live_recognition()
        request_stop_capture()
        st.rerun()

    if st.session_state.live_camera_on:
        if not camera_snapshot()["running"]:
            start_live_camera()
        start_live_recognition(
            recognition_mode,
            st.session_state.model_key,
            resources["models"],
            resources["landmarkers"],
            resources["classes"],
        )
        set_live_analysis(st.session_state.live_analysis_on)
        preview_col, result_col = st.columns([1.15, 0.85], gap="large")
        with preview_col:
            render_live_preview()
        with result_col:
            live_camera_panel(recognition_mode)
    else:
        st.info("Cliquez sur Démarrer pour ouvrir la caméra.")

if not webcam_mode:
    result_key = (
        None
        if current_key is None
        else f"{current_key}:{st.session_state.model_key}:{recognition_mode}:{options}"
    )
    recognize_label = (
        "Reconnaître la lettre" if recognition_mode == "letters" else "Reconnaître le geste"
    )
    recognize_clicked = st.button(
        recognize_label,
        type="primary",
        disabled=current_image is None,
    )

    should_recognize = recognize_clicked and current_image is not None
    if (
        current_image is not None
        and result_key != st.session_state.result_key
        and st.session_state.result is not None
        and st.session_state.result_image_key == current_key
    ):
        should_recognize = True

    if result_key != st.session_state.result_key and not should_recognize:
        st.session_state.result = None

    if should_recognize and current_image is not None:
        try:
            st.session_state.result = run_recognition(
                current_image,
                st.session_state.model_key,
                recognition_mode,
                resources,
            )
        except Exception:
            st.session_state.result = {
                "ok": False,
                "reason": "error",
                "n_hands": 0,
                "overlay": current_image.convert("RGB"),
            }
        st.session_state.result_key = result_key
        st.session_state.result_image_key = current_key

if st.session_state.result is not None and current_image is not None:
    render_result(st.session_state.result)

if not camera_focus:
    st.divider()
    st.subheader("Quelques conseils")
    st.markdown(
        """
- Gardez votre main entièrement visible.
- Évitez les endroits sombres.
- Placez votre main devant un arrière-plan dégagé.
- À la caméra, cliquez sur Démarrer, puis sur Commencer la reconnaissance.
- Pour un geste à deux mains, gardez les deux mains visibles.
- Pour J, maintenez la forme I puis bougez le petit doigt.
- Pour Z, maintenez la forme D puis dessinez un Z avec l'index.
- Si le mouvement est incomplet, recommencez depuis la position initiale.
        """
    )

with st.expander("À propos du projet"):
    st.markdown(
        """
Cette application reconnaît une lettre ou un geste de la main à partir d'une photo.

- **Lettres** reconnaît les lettres A à Z. J et Z demandent un mouvement observé à la caméra.
- **Gestes** reconnaît uniquement les gestes de la main, sans les lettres.
- **MediaPipe** repère la main dans l'image et place des points sur les doigts et la paume.
- **SVM** est le moteur principal. Il compare la forme de la main à des exemples déjà appris.
- **Random Forest** est un second moteur, utilisé pour comparer les résultats.

Les deux moteurs ont été préparés à l'avance. L'application ne les réentraîne pas pendant la démonstration. Le mode choisi limite les réponses possibles, sans changer le moteur.
        """
    )
    st.radio(
        "Moteur utilisé pour la reconnaissance",
        options=["SVM", "Random Forest"],
        horizontal=True,
        key="model_label",
    )

    st.markdown("**Performances déjà mesurées**")
    st.write(
        "Ces résultats concernent des images de test où une main a été détectée. "
        "Ils n'ont pas été recalculés dans l'application."
    )
    st.markdown(
        """
        <table class="metric-table">
            <thead>
                <tr><th>Modèle</th><th>Accuracy</th><th>Macro-F1</th></tr>
            </thead>
            <tbody>
                <tr><td>Random Forest</td><td>72,1 %</td><td>72,9 %</td></tr>
                <tr><td>SVM linéaire</td><td>86,7 %</td><td>84,0 %</td></tr>
            </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Limites**")
    st.markdown(
        """
- La détection peut manquer un pouce replié, des doigts croisés, ou se tromper de main.
- Les images ASL-HG sont plus petites et plus difficiles que les scènes HaGRID.
- Le chiffre ASL `0` reste très mal reconnu.
- Certaines lettres ASL restent proches : O/grip, S/fist, Z/D, R/U, U/V.
- Les gestes à deux mains sont moins bien reconnus, car le système s'appuie surtout sur la première main retenue.
        """
    )
