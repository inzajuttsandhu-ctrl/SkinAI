"""
SkinAI – AI engine
All the "thinking" parts of the app live here, separate from the web UI:

  1. preprocess            – resize the photo to the model's 224 x 224 input
  2. predict_tta           – Test-Time Augmentation (average of 5 views of the photo)
  3. mc_dropout_uncertainty– Monte Carlo Dropout: how unsure the model is
  4. grad_cam / overlay    – Explainable AI: where the model looked
  5. detect_skin           – "Is this even skin?" (out-of-distribution check)
  6. affected_area         – K-Means clustering to estimate the affected area %
  7. image_quality         – sharpness (Laplacian) and brightness check
  8. bayesian_fusion       – combine image result with the patient's symptoms (Bayes' rule)
"""
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)


# ---------------------------------------------------------------------------
# 1. Pre-processing
# ---------------------------------------------------------------------------
def to_model_size(image: Image.Image) -> Image.Image:
    return image.convert("RGB").resize(IMG_SIZE)


def preprocess(image: Image.Image) -> np.ndarray:
    """PIL image -> batch of 1, float32 0-255 (the model rescales to [-1, 1] itself)."""
    return np.expand_dims(np.asarray(to_model_size(image), dtype=np.float32), axis=0)


# ---------------------------------------------------------------------------
# Helpers to run the model in pieces (needed for Grad-CAM and MC Dropout)
# ---------------------------------------------------------------------------
def find_base_model(model):
    """The pretrained CNN (MobileNetV2) sits inside our model as one big layer."""
    subs = [l for l in model.layers
            if isinstance(l, tf.keras.Model) and not isinstance(l, tf.keras.Sequential)]
    return max(subs, key=lambda l: len(l.layers))


def _layers_before_base(model, x):
    base = find_base_model(model)
    for layer in model.layers[:model.layers.index(base)]:
        # skip the input layer and the augmentation block (it does nothing at prediction time)
        if isinstance(layer, (tf.keras.layers.InputLayer, tf.keras.Sequential)):
            continue
        x = layer(x, training=False)
    return x


def _head_layers(model):
    base = find_base_model(model)
    return model.layers[model.layers.index(base) + 1:]


# ---------------------------------------------------------------------------
# 2. Test-Time Augmentation
# ---------------------------------------------------------------------------
def tta_views(image: Image.Image):
    """Same kinds of changes the model saw during training (flip, small rotation, zoom)."""
    img = to_model_size(image)
    w, h = img.size
    crop = img.crop((int(w * 0.06), int(h * 0.06), int(w * 0.94), int(h * 0.94))).resize(IMG_SIZE)
    return [
        img,
        img.transpose(Image.FLIP_LEFT_RIGHT),
        img.rotate(15, resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
        img.rotate(-15, resample=Image.BILINEAR, fillcolor=(0, 0, 0)),
        crop,
    ]


def predict_tta(model, image: Image.Image):
    """Returns (single-view probabilities, TTA-averaged probabilities)."""
    batch = np.stack([np.asarray(v, dtype=np.float32) for v in tta_views(image)])
    probs = model.predict(batch, verbose=0)
    return probs[0], probs.mean(axis=0)


# ---------------------------------------------------------------------------
# 3. Monte Carlo Dropout (uncertainty estimation)
# ---------------------------------------------------------------------------
def mc_dropout_uncertainty(model, img_batch, runs=30):
    """
    Keep Dropout ON at prediction time and predict `runs` times.
    If the answers change a lot, the model is unsure.
    Only the small classifier head is re-run, so this is fast.
    """
    x = _layers_before_base(model, tf.convert_to_tensor(img_batch, dtype=tf.float32))
    features = find_base_model(model)(x, training=False)
    features = tf.repeat(features, runs, axis=0)
    y = features
    for layer in _head_layers(model):
        is_dropout = isinstance(layer, tf.keras.layers.Dropout)
        y = layer(y, training=is_dropout)
    samples = y.numpy()                                   # (runs, n_classes)
    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    entropy = -np.sum(mean * np.log(mean + 1e-12)) / np.log(len(mean))   # 0 = sure, 1 = clueless
    certainty = float(1.0 - entropy)
    if certainty >= 0.55:
        level = "High"
    elif certainty >= 0.25:
        level = "Medium"
    else:
        level = "Low"
    return {"mean": mean, "std": std, "certainty": certainty, "level": level, "runs": runs}


# ---------------------------------------------------------------------------
# 4. Grad-CAM (Explainable AI)
# ---------------------------------------------------------------------------
def grad_cam(model, img_batch, class_idx):
    """Which parts of the image pushed the model towards class_idx."""
    base = find_base_model(model)
    x = tf.convert_to_tensor(img_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        x = _layers_before_base(model, x)
        conv_maps = base(x, training=False)          # last conv feature maps (7 x 7 x 1280)
        y = conv_maps
        for layer in _head_layers(model):
            y = layer(y, training=False)
        score = y[:, class_idx]
    grads = tape.gradient(score, conv_maps)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))     # importance of each feature map
    cam = tf.nn.relu(tf.reduce_sum(conv_maps[0] * weights, axis=-1)).numpy()
    return cam / (cam.max() + 1e-8)


def _jet(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def heatmap_overlay(image, cam, alpha=0.45):
    base = np.asarray(to_model_size(image), dtype=np.float32)
    heat = Image.fromarray(np.uint8(cam * 255)).resize(IMG_SIZE, Image.BICUBIC)
    colored = _jet(np.asarray(heat, dtype=np.float32) / 255.0) * 255
    return Image.fromarray(np.uint8(base * (1 - alpha) + colored * alpha))


# ---------------------------------------------------------------------------
# 5. Skin detection (is this a skin photo at all?)
# ---------------------------------------------------------------------------
SKIN_MIN_PERCENT = 20.0


def detect_skin(image: Image.Image):
    """
    Classic colour rule in YCbCr colour space: skin pixels of all tones fall in
    a known Cb/Cr range. If too few pixels look like skin, the photo is probably
    not a skin image (a chair, a screen, a pet...).
    """
    ycc = np.asarray(to_model_size(image).convert("YCbCr"), dtype=np.int16)
    cb, cr = ycc[..., 1], ycc[..., 2]
    mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 180)
    percent = float(mask.mean() * 100)
    return {"is_skin": percent >= SKIN_MIN_PERCENT, "percent": percent, "mask": mask}


# ---------------------------------------------------------------------------
# 6. Affected area with K-Means clustering (unsupervised learning)
# ---------------------------------------------------------------------------
def kmeans(points, k=3, iters=15, seed=42):
    """Plain K-Means: assign each point to the nearest centre, move centres, repeat."""
    rng = np.random.default_rng(seed)
    centers = points[rng.choice(len(points), k, replace=False)]
    for _ in range(iters):
        dists = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        new = np.array([points[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                        for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return labels, centers


def affected_area(image: Image.Image, skin_mask=None, k=3, highlight=(76, 209, 126)):
    """
    Group pixels by colour (CIE-Lab) into k clusters. The cluster that is most
    red/inflamed compared with normal skin is treated as the affected region.
    """
    img = to_model_size(image)
    lab = np.asarray(img.convert("LAB"), dtype=np.float32).reshape(-1, 3)
    labels, centers = kmeans(lab / np.array([2.55, 1.0, 1.0]), k=k)   # L scaled to 0-100
    redness = centers[:, 1]                                           # a* channel = red-green
    lesion = int(redness.argmax())
    baseline = np.median(lab[:, 1])
    region = (labels == lesion).reshape(IMG_SIZE[1], IMG_SIZE[0])
    if redness[lesion] - baseline < 3:          # no cluster clearly redder than the rest
        region[:] = False
    if skin_mask is not None and skin_mask.sum() > 0.2 * skin_mask.size:
        # inflamed patches can be too red for the skin colour rule, so count them in too
        percent = float(region.sum() / (skin_mask | region).sum() * 100)
    else:
        percent = float(region.mean() * 100)

    arr = np.asarray(img, dtype=np.float32)
    tint = np.array(highlight, dtype=np.float32)          # highlight colour (matches the app theme)
    arr[region] = arr[region] * 0.45 + tint * 0.55
    return {"percent": min(percent, 100.0), "overlay": Image.fromarray(np.uint8(arr))}


# ---------------------------------------------------------------------------
# 7. Image quality
# ---------------------------------------------------------------------------
BLUR_LIMIT = 15.0                      # Laplacian variance below this = blurry photo
DARK_LIMIT, BRIGHT_LIMIT = 45, 225     # average brightness limits (0-255)


def image_quality(image):
    g = np.asarray(image.convert("L").resize(IMG_SIZE), dtype=np.float32)
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1])
    sharpness, brightness = float(lap.var()), float(g.mean())
    return {
        "sharpness": sharpness, "brightness": brightness,
        "sharp_ok": sharpness >= BLUR_LIMIT,
        "light_ok": DARK_LIMIT <= brightness <= BRIGHT_LIMIT,
        "light_label": ("Lighting OK" if DARK_LIMIT <= brightness <= BRIGHT_LIMIT
                        else "Too dark" if brightness < DARK_LIMIT else "Too bright"),
    }


# ---------------------------------------------------------------------------
# 8. Symptom questionnaire + Bayesian fusion
# ---------------------------------------------------------------------------
# P(answer | condition). Approximate values based on the typical textbook picture
# of each condition — for demonstration in an educational project, not clinical use.
NOT_SURE = "Not sure / skip"

SYMPTOM_QUESTIONS = {
    "itching": {
        "question": "How itchy is it?",
        "likelihood": {
            "None":   {"Acne": 0.55, "Eczema": 0.05, "Psoriasis": 0.25},
            "Mild":   {"Acne": 0.35, "Eczema": 0.30, "Psoriasis": 0.45},
            "Severe": {"Acne": 0.10, "Eczema": 0.65, "Psoriasis": 0.30},
        },
    },
    "location": {
        "question": "Where on the body is it?",
        "likelihood": {
            "Face, chest or back":                      {"Acne": 0.80, "Eczema": 0.15, "Psoriasis": 0.10},
            "Elbows, knees or scalp (outer side)":      {"Acne": 0.05, "Eczema": 0.15, "Psoriasis": 0.60},
            "Hands, inner elbows or behind the knees":  {"Acne": 0.05, "Eczema": 0.50, "Psoriasis": 0.15},
            "Somewhere else":                           {"Acne": 0.10, "Eczema": 0.20, "Psoriasis": 0.15},
        },
    },
    "duration": {
        "question": "How long has it been there?",
        "likelihood": {
            "Less than 2 weeks":  {"Acne": 0.30, "Eczema": 0.30, "Psoriasis": 0.10},
            "2 to 8 weeks":       {"Acne": 0.40, "Eczema": 0.35, "Psoriasis": 0.30},
            "More than 2 months": {"Acne": 0.30, "Eczema": 0.35, "Psoriasis": 0.60},
        },
    },
    "pimples": {
        "question": "Are there pimples, whiteheads or blackheads?",
        "likelihood": {
            "Yes": {"Acne": 0.90, "Eczema": 0.05, "Psoriasis": 0.05},
            "No":  {"Acne": 0.10, "Eczema": 0.95, "Psoriasis": 0.95},
        },
    },
    "scales": {
        "question": "Are there thick, silvery-white scales?",
        "likelihood": {
            "Yes": {"Acne": 0.03, "Eczema": 0.10, "Psoriasis": 0.75},
            "No":  {"Acne": 0.97, "Eczema": 0.90, "Psoriasis": 0.25},
        },
    },
    "dry": {
        "question": "Is the skin dry, cracked or oozing?",
        "likelihood": {
            "Yes": {"Acne": 0.05, "Eczema": 0.70, "Psoriasis": 0.35},
            "No":  {"Acne": 0.95, "Eczema": 0.30, "Psoriasis": 0.65},
        },
    },
}


def bayesian_fusion(image_probs, class_names, answers):
    """
    Naive Bayes update:
        P(condition | image, symptoms)  ∝  P(condition | image) × Π P(symptom | condition)
    Questions answered "Not sure" are ignored.
    """
    posterior = np.array(image_probs, dtype=np.float64)
    used = 0
    for key, answer in answers.items():
        if not answer or answer == NOT_SURE:
            continue
        table = SYMPTOM_QUESTIONS[key]["likelihood"].get(answer)
        if table is None:
            continue
        posterior *= np.array([table.get(c, 1.0) for c in class_names])
        used += 1
    posterior = posterior / posterior.sum() if posterior.sum() > 0 else np.array(image_probs)
    return posterior, used
