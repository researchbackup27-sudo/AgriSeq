"""Reference implementation of the AgriSeq checks from

    Reading the Leaf or Reading the Clock? What Test Accuracy Hides in Leaf Disease Classification

Each function corresponds to an equation or a named step of the paper. The settings that the
paper varies or names are module constants or arguments; the remaining ones (Adam constants, strength of the
augmentation) are the values given in the paper or the defaults of Keras and stand next to their use.

    capture times from file names or photos .. time_from_name, counter_from_name, time_from_photo
    the clock ................................ clock, clock_cv, balanced_accuracy
    the clock on rounded times ............... clock_rounded
    sessions ................................. sessions, sessions_per_class
    random and session splits ................ random_folds, session_folds
    same photos with and without neighbors ... paired_conditions
    from the leaf to the time ................ predict_time, share_within, same_class_guess,
                                               fixed_time_guess
    few sessions or many ..................... few_and_many_sessions
    size of a choice ......................... effect_size
    training the last layer .................. train_layer, SCHEDULES, select_learning_rate
    changed diagnoses, averaged layers ....... disagreement, average_layers
    intervals over sessions .................. session_interval
    frozen networks and their features ....... build_extractor, photo_features
    export and start-up timing ............... export_models, export_onnx, time_keras_stages, time_tflite_stages,
                                               time_onnx_stages
    Edge-Efficiency Score .................... ees
    rules of the audit ....................... audit, same_photos

Run the clock on your own dataset with a text file that holds one path per line, for example
"Healthy/IMG_20241104_101500.jpg" (the folder before the file name is the class):

    python agriseq.py names.txt
"""
import os
import re
import sys
import time
from datetime import datetime

import numpy as np

SEEDS = (1, 42, 123, 270, 789)
FOLDS = 5
SESSION_PAUSE = 60            # seconds; the paper repeats the analysis with 300
MIN_PHOTOS_PER_CLASS = 20     # audit rule
IMG, BATCH, PATIENCE, MAX_EPOCHS = 224, 32, 3, 50
LEARNING_RATE = {"adam": 1e-3, "sgd": 1e-2}
SGD_MOMENTUM = 0.9
LR_GRID = {"adam": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2), "sgd": (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)}
SCHEDULES = {                 # (optimizer, share of the epoch limit) per phase
    "adam": (("adam", 1.0),),
    "sgd": (("sgd", 1.0),),
    "adam_sgd": (("adam", 0.5), ("sgd", 0.5)),
    "sgd_adam": (("sgd", 0.5), ("adam", 0.5)),
}
NETWORKS = {"nasnetmobile": ("NASNetMobile", True), "mobilenetv2": ("MobileNetV2", True),
            "efficientnetb0": ("EfficientNetB0", False)}      # (Keras name, scale input to [-1, 1])
GFLOPS = {"nasnetmobile": 1.1461, "mobilenetv2": 0.6130, "efficientnetb0": 0.8008}

_TIME = re.compile(r"(?<!\d)(20[12]\d)[-_.]?(0[1-9]|1[0-2])[-_.]?([0-2]\d|3[01])[-_ .T]*(?:at[ _])?"
                   r"([01]\d|2[0-3])[-_.: ]?([0-5]\d)[-_.: ]?([0-5]\d)")
_COUNTER = re.compile(r"(?:^|^20\d\d(?:[-_]\d\d){2,5}_)(?:IMG_|DSC_|DSC|DSCN|DSCF|_MG_|IMAG|DJI_)(\d{4,5})(?!\d)")
_AUGMENTED = re.compile(r"aug(?!ust)|agument|flip|rotat|[-_]rot(?:15|30|45|90|180|270)(?!\d)|(?<![a-z])zoom|bright|nois|enhanc|blur|cropped|"
                        r"cropping|(?<![a-z])(?:random|center|centre)[-_ ]?crop|shear|mirror|contrast|resiz[^/]*_\d+_|"
                        r"_original_.*_[0-9a-f]{8}-[0-9a-f]{4}-", re.I)
_NOT_AUGMENTED = re.compile(r"(?:without|with ?out|non|not|before|un)[-_ ]*aug", re.I)
_NOT_CAPTURE = re.compile(r"whatsapp|telegram|(?<![a-z])photo_\d|screenshot|^signal|received|fb_img|snapchat|messenger|-wa\d{3,}"
                          r"|img_20\d{6}_\d{6}_\d{3}(?!\d)", re.I)       # names that hold the time of sending or saving


# ------------------------------------------------------------------ capture times
def time_from_name(name):
    """Capture time in seconds from a file name such as IMG_20241031_162216.jpg, or None."""
    m = _TIME.search(os.path.basename(name))
    if not m:
        return None
    try:
        return (datetime(*map(int, m.groups())) - datetime(2000, 1, 1)).total_seconds()
    except ValueError:                                 # for example 31 February
        return None


def counter_from_name(name):
    """Running camera number from a file name such as DSC_0123.jpg, or None."""
    m = _COUNTER.match(os.path.basename(name))
    return int(m[1]) if m else None


def time_from_photo(path):
    """Capture time in seconds stored inside a photo, or None. Reads the EXIF tag DateTimeOriginal and, if it is
    missing, DateTime, which some programs overwrite when a photo is edited. Needs Pillow."""
    from PIL import Image
    with Image.open(path) as im:
        exif = im.getexif()
        stamp = exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)
    try:
        return (datetime.strptime(str(stamp), "%Y:%m:%d %H:%M:%S") - datetime(2000, 1, 1)).total_seconds()
    except ValueError:
        return None


# ------------------------------------------------------------------ the clock
def balanced_accuracy(true, predicted):
    """Mean of the recalls of all classes that occur in `true`."""
    true, predicted = np.asarray(true), np.asarray(predicted)
    return float(np.mean([(predicted[true == c] == c).mean() for c in np.unique(true)]))


def clock(train_times, train_labels, test_times):
    """Label of the training photo closest in time to each test photo. Two photos equally close: the
    earlier one counts. Several photos taken at that same time: the last one in the training order."""
    t, y = np.asarray(train_times, float), np.asarray(train_labels)
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    q = np.asarray(test_times, float)
    after = np.clip(np.searchsorted(t, q), 0, len(t) - 1)
    before = np.clip(np.searchsorted(t, q) - 1, 0, len(t) - 1)
    return y[np.where(np.abs(q - t[before]) <= np.abs(q - t[after]), before, after)]


def clock_rounded(train_times, train_labels, test_times, seconds):
    """The clock when all times are rounded down to a multiple of `seconds`: the most common class among
    all training photos that share the nearest rounded time."""
    t = np.floor(np.asarray(train_times, float) / seconds)
    classes, y = np.unique(np.asarray(train_labels), return_inverse=True)
    values, where = np.unique(t, return_inverse=True)
    counts = np.zeros((len(values), len(classes)))
    np.add.at(counts, (where, y), 1)
    return clock(values, classes[counts.argmax(1)], np.floor(np.asarray(test_times, float) / seconds))


def clock_cv(times, labels, folds):
    """Clock prediction for every photo; the training set is every fold except the photo's own, as in the audit
    of public datasets. Where a network is trained on the same folds, the paper lets the clock use its three
    training folds only: clock(times[train], labels[train], times[test]) with `train` from train_val_test."""
    times, labels, folds = np.asarray(times, float), np.asarray(labels), np.asarray(folds)
    out = labels.copy()
    for k in np.unique(folds):
        out[folds == k] = clock(times[folds != k], labels[folds != k], times[folds == k])
    return out


# ------------------------------------------------------------------ sessions and splits
def sessions(times, camera=None, pause=SESSION_PAUSE):
    """Session number of each photo: a new session starts when the same camera pauses for more than
    `pause` seconds, and whenever the camera changes."""
    times = np.asarray(times, float)
    camera = np.zeros(len(times), int) if camera is None else np.unique(np.asarray(camera), return_inverse=True)[1]
    order = np.lexsort((times, camera))
    new = np.r_[True, (np.diff(times[order]) > pause) | (np.diff(camera[order]) != 0)]
    out = np.empty(len(times), int)
    out[order] = np.cumsum(new) - 1
    return out


def sessions_per_class(session, labels):
    """Number of sessions in which each class was photographed."""
    session, labels = np.asarray(session), np.asarray(labels)
    return {c: len(np.unique(session[labels == c])) for c in np.unique(labels)}


def random_folds(labels, n_folds=FOLDS, seed=0):
    """Stratified folds, drawn photo by photo."""
    from sklearn.model_selection import StratifiedKFold
    out = np.empty(len(labels), int)
    for k, (_, test) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(labels, labels)):
        out[test] = k
    return out


def session_folds(labels, session, n_folds=FOLDS, seed=0):
    """Folds that keep every session whole, with class shares as equal as the sessions allow."""
    from sklearn.model_selection import StratifiedGroupKFold
    out = np.empty(len(labels), int)
    cv = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(cv.split(labels, labels, session)):
        out[test] = k
    return out


def train_val_test(folds, k):
    """Index arrays of cross-validation round k: fold k is tested, the next fold stops the training."""
    folds = np.asarray(folds)
    n = folds.max() + 1
    return (np.where(~np.isin(folds, [k, (k + 1) % n]))[0], np.where(folds == (k + 1) % n)[0],
            np.where(folds == k)[0])


def paired_conditions(labels, folds, k, rng, keep=20):
    """Same test photos, two training sets. Half of a session-kept test fold is scored. `without` holds no
    photo of its sessions; `with_` also holds the other half of the fold, and as many photos of each
    class are removed, but at least `keep` photos of a class stay. Returns (scored, val, without, with_)."""
    labels = np.asarray(labels)
    train, val, test = train_val_test(folds, k)
    half = rng.random(len(test)) < 0.5
    scored, added = test[half], test[~half]
    removed = [rng.choice(pool, max(min((labels[added] == c).sum(), len(pool) - keep), 0), replace=False)
               for c in np.unique(labels[added]) for pool in [train[labels[train] == c]]]
    return scored, val, train, np.r_[np.setdiff1d(train, np.concatenate(removed)), added]


def few_and_many_sessions(labels, session, train, share, rng):
    """Two training sets with the same number of photos of every class, a `share` of what `train` holds (at least
    five). `few` takes all photos of randomly chosen sessions until the number is reached, `many` draws photos at
    random from all training sessions of the class. Returns (few, many) as index arrays."""
    labels, session, train = np.asarray(labels), np.asarray(session), np.asarray(train)
    few, many = [], []
    for c in np.unique(labels[train]):
        pool = train[labels[train] == c]
        n = min(max(int(round(share * len(pool))), 5), len(pool))
        chosen = rng.permutation(np.unique(session[pool]))
        few.append(np.concatenate([rng.permutation(pool[session[pool] == s]) for s in chosen])[:n])
        many.append(rng.choice(pool, n, replace=False))
    return np.concatenate(few), np.concatenate(many)


def session_interval(per_photo, session, n_resamples=10000, seed=0):
    """95% percentile interval of a mean over photos when whole sessions are resampled. Pass per-photo
    differences between two conditions to get the interval of a loss or a gain."""
    _, s = np.unique(session, return_inverse=True)
    total, count = np.bincount(s, per_photo), np.bincount(s)
    pick = np.random.default_rng(seed).integers(0, len(count), (n_resamples, len(count)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


# ------------------------------------------------------------------ from the leaf to the time
def predict_time(train_features, train_times, test_features, groups=60, ridge=300.0, test_times=None, bar=0):
    """Capture time of the training photo that lies closest after a linear map which ridge regression fits
    from standardized features to groups of consecutive capture times (closest: cosine similarity). There are
    fewer groups where a group would hold fewer than 20 photos. Control for shots in quick succession: with
    `test_times` and `bar`, training photos taken within `bar` seconds of a test photo cannot be chosen for it (NaN if none is left)."""
    X, T = np.asarray(train_features, float), np.asarray(train_times, float)
    if len(T) < 40:
        raise ValueError("at least 40 training photos are needed")
    mean, sd = X.mean(0), X.std(0) + 1e-6
    A, B = (X - mean) / sd, (np.asarray(test_features, float) - mean) / sd
    groups = min(groups, len(T) // 20)
    g = np.argsort(np.argsort(T)) * groups // len(T)
    Y = np.eye(groups)[g]
    W = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ (Y - Y.mean(0)))
    U, V = A @ W, B @ W
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    similarity = V @ U.T
    if test_times is not None and bar > 0:
        similarity[np.abs(np.asarray(test_times, float)[:, None] - T[None]) <= bar] = -np.inf
    nearest = T[similarity.argmax(1)]
    nearest[np.isneginf(similarity.max(1))] = np.nan
    return nearest


def same_class_guess(train_times, train_labels, test_labels, rng):
    """Baseline that knows the disease only: the time of a random training photo of the same class."""
    train_times, train_labels = np.asarray(train_times, float), np.asarray(train_labels)
    return np.array([rng.choice(train_times[train_labels == c]) for c in test_labels])


def fixed_time_guess(train_times, train_labels, test_labels, buffer):
    """Baseline that knows the disease only: one time per class, the center of the window of width 2 * buffer
    (seconds) that holds the most training photos of the class (the earliest window if several hold as many)."""
    train_times, train_labels, fixed = np.asarray(train_times, float), np.asarray(train_labels), {}
    for c in np.unique(train_labels):
        T = np.sort(train_times[train_labels == c])
        inside = np.searchsorted(T, T + 2 * buffer, side="right") - np.arange(len(T))
        i = inside.argmax()
        fixed[c] = (T[i] + T[i + inside[i] - 1]) / 2
    return np.array([fixed[c] for c in test_labels])


def share_within(predicted_times, true_times, buffer):
    """Share of photos dated within `buffer` seconds of the true time."""
    return float((np.abs(np.asarray(predicted_times) - np.asarray(true_times)) <= buffer).mean())


# ------------------------------------------------------------------ training the last layer
def _cross_entropy(logits, y):
    z = logits - logits.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]))


def train_layer(features, copies, labels, train, val, schedule="adam", seed=1, lr=None,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, batch=BATCH):
    """Train one Dense layer (softmax cross-entropy) on stored features and return (weights, bias).

    features: (photos, d) of the unchanged photos; copies: (n, photos, d) of n augmented versions, one of
    which is used per epoch. A phase ends after `patience` epochs without a lower validation loss, and
    its best weights are restored; if the epoch limit comes first, the last weights are kept.
    """
    if len(copies) == 0:
        raise ValueError("copies is empty; pass features[None] to train without augmentation")
    lr = {**LEARNING_RATE, **(lr or {})}
    rng = np.random.default_rng(seed)
    d, K = features.shape[1], int(labels.max()) + 1
    limit = np.sqrt(6 / (d + K))                                      # Glorot uniform
    W, b = rng.uniform(-limit, limit, (d, K)).astype("f4"), np.zeros(K, "f4")
    order_of_copies, train, epoch = rng.permutation(len(copies)), np.array(train), 0
    for kind, share in SCHEDULES[schedule]:
        mW, mb, vW, vb, step = np.zeros_like(W), np.zeros_like(b), np.zeros_like(W), np.zeros_like(b), 0
        best, kept, wait = np.inf, (W.copy(), b.copy()), 0
        for _ in range(int(max_epochs * share)):
            rng.shuffle(train)
            X, Y = copies[order_of_copies[epoch % len(copies)]][train].astype("f4"), labels[train]
            epoch += 1
            for i in range(0, len(train), batch):
                x, y = X[i:i + batch], Y[i:i + batch]
                z = x @ W + b
                p = np.exp(z - z.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                p[np.arange(len(y)), y] -= 1
                gW, gb = x.T @ p / len(y), p.mean(0)
                step += 1
                if kind == "adam":
                    mW += 0.1 * (gW - mW)
                    mb += 0.1 * (gb - mb)
                    vW += 0.001 * (gW ** 2 - vW)
                    vb += 0.001 * (gb ** 2 - vb)
                    a = lr["adam"] * np.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step)
                    W -= a * mW / (np.sqrt(vW) + 1e-7)
                    b -= a * mb / (np.sqrt(vb) + 1e-7)
                else:
                    mW = SGD_MOMENTUM * mW - lr["sgd"] * gW
                    mb = SGD_MOMENTUM * mb - lr["sgd"] * gb
                    W += mW
                    b += mb
            loss = _cross_entropy(features[val] @ W + b, labels[val])
            if loss < best:
                best, kept, wait = loss, (W.copy(), b.copy()), 0
            else:
                wait += 1
                if wait >= patience:
                    W, b = kept[0].copy(), kept[1].copy()
                    break
    return W, b


def select_learning_rate(val_loss):
    """val_loss: {rate: [lowest validation loss of each tuning run]}. Lowest mean; ties go to the smaller rate."""
    return min(sorted(val_loss), key=lambda r: np.mean(val_loss[r]))


def average_layers(layers):
    """Average several trained last layers of the same network into one layer."""
    return np.mean([w for w, _ in layers], 0), np.mean([b for _, b in layers], 0)


def disagreement(predicted_a, predicted_b):
    """Share of photos that receive different diagnoses from two models."""
    return float((np.asarray(predicted_a) != np.asarray(predicted_b)).mean())


def effect_size(accuracy, axis):
    """Largest difference between level means of one factor in a fully crossed array of accuracies."""
    others = tuple(i for i in range(accuracy.ndim) if i != axis % accuracy.ndim)
    return float(np.ptp(accuracy.mean(others)))


# ------------------------------------------------------------------ frozen networks (TensorFlow)
def build_extractor(network, weights="imagenet"):
    """Frozen network with global average pooling. Input: photos with pixel values in [0, 255]."""
    import keras
    name, scale = NETWORKS[network]
    base = getattr(keras.applications, name)(include_top=False, weights=weights, input_shape=(IMG, IMG, 3),
                                             pooling="avg")
    base.trainable = False
    x = inputs = keras.Input((IMG, IMG, 3))
    if scale:
        x = keras.layers.Rescaling(1 / 127.5, offset=-1.0)(x)
    return keras.Model(inputs, base(x, training=False))


def photo_features(extractor, photos, copies=0, seed=0):
    """Features of the unchanged photos and of `copies` augmented versions: (photos, d), (copies, photos, d)."""
    import keras
    keras.utils.set_random_seed(seed)
    augment = [keras.layers.RandomFlip("horizontal_and_vertical"), keras.layers.RandomRotation(0.2),
               keras.layers.RandomZoom(0.2), keras.layers.RandomContrast(0.2)]

    def run(change):
        out = []
        for i in range(0, len(photos), BATCH):
            x = keras.ops.convert_to_tensor(photos[i:i + BATCH], "float32")
            for layer in augment if change else ():
                x = layer(x, training=True)
            out.append(np.asarray(extractor(x, training=False)))
        return np.concatenate(out)
    plain = run(False)
    return plain, np.stack([run(True) for _ in range(copies)]) if copies else np.empty((0, *plain.shape))


def with_last_layer(extractor, weights, bias):
    """One Keras model from a frozen network and a trained last layer."""
    import keras
    layer = keras.layers.Dense(len(bias))
    model = keras.Model(extractor.input, layer(extractor.output))
    layer.set_weights([weights, bias])
    return model


# ------------------------------------------------------------------ export, timing, score
def export_models(model, folder):
    """Save a model as a Keras file and as TensorFlow Lite files with float32 and INT8 weights."""
    import tensorflow as tf
    os.makedirs(folder, exist_ok=True)
    paths = {k: os.path.join(folder, f) for k, f in
             (("keras", "model.keras"), ("float32", "float32.tflite"), ("int8", "int8.tflite"))}
    model.save(paths["keras"])
    saved = os.path.join(folder, "saved_model")
    model.export(saved, verbose=False)
    for kind in ("float32", "int8"):
        converter = tf.lite.TFLiteConverter.from_saved_model(saved)
        if kind == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        with open(paths[kind], "wb") as f:
            f.write(converter.convert())
    return paths


def export_onnx(saved_model, folder):
    """Convert the SavedModel written by export_models to ONNX files with float32 and INT8 weights (dynamic
    quantization). Needs tf2onnx and onnxruntime; tf2onnx 1.16 needs NumPy below version 2."""
    import subprocess
    from onnxruntime.quantization import QuantType, quantize_dynamic
    paths = {"float32": os.path.join(folder, "float32.onnx"), "int8": os.path.join(folder, "int8.onnx")}
    run = subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--saved-model", saved_model, "--opset", "17",
                          "--output", paths["float32"]], capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError("tf2onnx failed:\n" + run.stderr[-2000:])
    quantize_dynamic(paths["float32"], paths["int8"], weight_type=QuantType.QUInt8)
    return paths


def time_keras_stages(path, photo, later=15):
    """Seconds to load a Keras file, to answer first and to answer later (median). Call in a new process."""
    import keras
    t0 = time.perf_counter()
    model = keras.models.load_model(path)
    t1 = time.perf_counter()
    model.predict(photo, verbose=0)
    t2 = time.perf_counter()
    warm = []
    for _ in range(later):
        t = time.perf_counter()
        model.predict(photo, verbose=0)
        warm.append(time.perf_counter() - t)
    return dict(load=t1 - t0, first=t2 - t1, start=t2 - t0, later=float(np.median(warm)))


def time_tflite_stages(path, photo, threads=4, later=15):
    """Seconds to load a TensorFlow Lite file, allocate memory, answer first and later (median). Call in a
    new process."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    photo = np.asarray(photo, "float32")
    t0 = time.perf_counter()
    net = Interpreter(model_path=path, num_threads=threads)
    t1 = time.perf_counter()
    net.allocate_tensors()
    i, o = net.get_input_details()[0]["index"], net.get_output_details()[0]["index"]
    t2 = time.perf_counter()

    def answer():
        net.set_tensor(i, photo)
        net.invoke()
        return net.get_tensor(o)
    answer()
    t3 = time.perf_counter()
    warm = []
    for _ in range(later):
        t = time.perf_counter()
        answer()
        warm.append(time.perf_counter() - t)
    return dict(load=t1 - t0, allocate=t2 - t1, first=t3 - t2, start=t3 - t0, later=float(np.median(warm)))


def time_onnx_stages(path, photo, threads=4, later=15):
    """Seconds to load an ONNX file (this includes the graph optimization of ONNX Runtime), to answer first and to
    answer later (median). Call in a new process."""
    import onnxruntime
    photo = np.asarray(photo, "float32")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    t0 = time.perf_counter()
    net = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    t1 = time.perf_counter()
    name = net.get_inputs()[0].name
    net.run(None, {name: photo})
    t2 = time.perf_counter()
    warm = []
    for _ in range(later):
        t = time.perf_counter()
        net.run(None, {name: photo})
        warm.append(time.perf_counter() - t)
    return dict(load=t1 - t0, first=t2 - t1, start=t2 - t0, later=float(np.median(warm)))


def ees(accuracy_percent, gflops, start_s, later_s, requests):
    """Edge-Efficiency Score for a number of requests answered during one server run."""
    return accuracy_percent / (np.log10(gflops + 1) * (start_s + (requests - 1) * later_s))


# ------------------------------------------------------------------ audit of a list of file names
def same_photos(names_a, names_b):
    """True if two lists of paths hold mostly the same photos: more than half of the shorter list occurs in the
    other one, augmented copies left out. Names with a capture time are compared as they are. The same camera number occurs in many cameras,
    so for these names the number and the class both have to agree."""
    def content(names):
        rows = [n.replace("\\", "/").rstrip("/").split("/") for n in names if n.strip()]
        rows = [r for r in rows if not _AUGMENTED.search(_NOT_AUGMENTED.sub(" ", "/".join(r)))]
        timed = [r[-1] for r in rows if not _NOT_CAPTURE.search(r[-1]) and time_from_name(r[-1]) is not None]
        if rows and len(timed) >= 0.3 * len(rows):
            return set(timed)
        return {(counter_from_name(r[-1]), re.sub(r"[\W_]", "", r[-2].lower())) for r in rows
                if len(r) > 1 and counter_from_name(r[-1]) is not None}
    a, b = content(names_a), content(names_b)
    return len(a & b) > 0.5 * min(len(a), len(b))


def audit(names, repeats=3, min_photos=200, min_share=0.3):
    """Apply the audit rules of the paper to a list of paths and score the clock. Names of augmented copies are
    left out, names written by messengers and screenshot programs are not capture times, a file name that occurs
    in two classes is dropped with all its copies, and photos of the same class and second count once. Classes with
    fewer than 20 photos left after these rules are not scored; `classes_not_scored` names those that had at least
    20 original photos. Returns a dictionary, or a string that says why the dataset cannot be scored."""
    rows = [(n.replace("\\", "/").rstrip("/").split("/")) for n in names if n.strip()]
    rows = [(r[-2] if len(r) > 1 else "", r[-1]) for r in rows if not _AUGMENTED.search(_NOT_AUGMENTED.sub(" ", "/".join(r)))]
    if len(rows) < min_photos:
        return f"fewer than {min_photos} original photos"
    reason = "no capture time or camera number in the names"
    for kind, read in (("time", time_from_name), ("counter", counter_from_name)):
        found = [(c, n, None if kind == "time" and _NOT_CAPTURE.search(n) else read(n)) for c, n in rows]
        found = [x for x in found if x[2] is not None]
        share, classes_of, used = len(found) / len(rows), {}, []
        for c, n, _ in found:
            classes_of.setdefault(n, set()).add(c)
        names_seen, seen = set(), set()
        for c, n, t in found:                          # one photo per file name, class and second
            if len(classes_of[n]) > 1 or n in names_seen:
                continue
            names_seen.add(n)
            if (c, t) not in seen:
                seen.add((c, t))
                used.append((c, t))
        size = {c: sum(1 for x in used if x[0] == c) for c in {x[0] for x in used}}
        used = [x for x in used if size[x[0]] >= MIN_PHOTOS_PER_CLASS]
        y, t = np.array([x[0] for x in used]), np.array([x[1] for x in used], float)
        if len(used) < min_photos or len(np.unique(y)) < 2 or share < min_share:
            if share >= min_share and len(found) >= min_photos:
                reason = "times or camera numbers in the names, but not in two classes with enough photos"
            continue
        if kind == "counter" and np.mean([t[y == c].min() <= 5 for c in np.unique(y)]) >= 0.5:
            reason = "the camera numbers restart in each class"
            continue
        rng, scores = np.random.default_rng(0), []
        for _ in range(repeats):
            scores.append(balanced_accuracy(y, clock_cv(t, y, rng.permutation(len(y)) % FOLDS)))
        original = {}
        for c, n in set(rows):
            original[c] = original.get(c, 0) + 1
        missed = sorted(c for c, k in original.items() if k >= MIN_PHOTOS_PER_CLASS and size.get(c, 0) < MIN_PHOTOS_PER_CLASS)
        out = dict(clock=kind, photos=len(y), classes=len(np.unique(y)), balanced_accuracy=float(np.mean(scores)),
                   guessing=1 / len(np.unique(y)), share_with_time=share,
                   classes_not_scored=", ".join(c or "(no folder)" for c in missed) or "none")
        if kind == "time":
            s = sessions(t)
            out["sessions"], out["fewest_sessions_in_a_class"] = int(s.max()) + 1, min(sessions_per_class(s, y).values())
        return out
    return reason


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        with open(sys.argv[1], encoding="utf-8-sig") as f:
            result = audit(f.read().splitlines())
    except (OSError, UnicodeDecodeError) as error:
        sys.exit(f"Cannot read {sys.argv[1]} as a UTF-8 text file: {error}")
    if isinstance(result, str):
        sys.exit("Cannot be scored: " + result)
    for key, value in result.items():
        print(f"{key:28s} {value:.3f}" if isinstance(value, float) else f"{key:28s} {value}")
