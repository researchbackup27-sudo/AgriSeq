"""Runs the AgriSeq checks on synthetic data. It needs no photos, no TensorFlow and no network connection, and
takes a few seconds on a laptop. Every printed number is computed by the functions in agriseq.py.

The synthetic "photos" are feature vectors with a disease signal, a signal shared by all photos of a session,
and noise. Each session shows one disease, as in many public leaf datasets, so the session gives the
disease away. The numbers illustrate the methods and are not results of the paper.
"""
import numpy as np

import agriseq as ag


def make_photos(rng, classes=4, sessions=60, d=64):
    """Capture times, labels and features of photos taken in single-disease sessions on two days."""
    t, y, X = [], [], []
    disease, now = rng.normal(0, 1, (classes, d)), 0.0
    for s in range(sessions):
        c, n = int(rng.integers(classes)) if s >= 5 * classes else s % classes, int(rng.integers(8, 40))
        look = rng.normal(0, 1.6, d)                          # light, background and camera of the session
        times = now + np.cumsum(rng.integers(1, 12, n))
        now = times[-1] + rng.integers(90, 1500) + (50000 if s == sessions // 2 else 0)
        t += list(times)
        y += [c] * n
        X.append(0.55 * disease[c] + look + rng.normal(0, 1.6, (n, d)))
    return np.array(t, float), np.array(y), np.concatenate(X)


def main():
    rng = np.random.default_rng(0)
    t, y, X = make_photos(rng)
    copies = X[None] + rng.normal(0, 0.3, (12, *X.shape))     # stand-in for augmented photos
    print(f"{len(y)} synthetic photos, {len(np.unique(y))} classes\n")

    print("[1/6] The clock on a random split")
    s, random = ag.sessions(t), ag.random_folds(y)
    kept = ag.session_folds(y, s)
    print(f"  sessions: {s.max() + 1}; per class: {[int(v) for v in ag.sessions_per_class(s, y).values()]}")
    print(f"  balanced accuracy, random folds:      {ag.balanced_accuracy(y, ag.clock_cv(t, y, random)):.3f}")
    print(f"  balanced accuracy, sessions together: {ag.balanced_accuracy(y, ag.clock_cv(t, y, kept)):.3f}")
    test = random == 0
    for name, sec in (("minute", 60), ("hour", 3600), ("day", 86400)):
        p = ag.clock_rounded(t[~test], y[~test], t[test], sec)
        print(f"  times rounded to the {name:6s}          {ag.balanced_accuracy(y[test], p):.3f}")

    print("\n[2/6] A trained last layer on both kinds of split")
    schedules, seeds = ("adam", "sgd"), (1, 42)
    right = np.zeros((2, len(schedules), len(seeds), len(y)))
    for a, folds in enumerate((random, kept)):
        for k in range(ag.FOLDS):
            train, val, te = ag.train_val_test(folds, k)
            for i, schedule in enumerate(schedules):
                for j, seed in enumerate(seeds):
                    W, b = ag.train_layer(X, copies, y, train, val, schedule, seed)
                    right[a, i, j, te] = (X[te] @ W + b).argmax(1) == y[te]
    acc, loss = right.mean(-1), (right[0] - right[1]).mean((0, 1))
    low, high = ag.session_interval(loss, s)
    print(f"  accuracy {acc[0].mean():.3f} (random) and {acc[1].mean():.3f} (sessions together)")
    print(f"  loss {loss.mean():.3f}, 95% interval over sessions [{low:.3f}, {high:.3f}]")
    print(f"  size of each choice: split {ag.effect_size(acc, 0):.3f}, schedule {ag.effect_size(acc, 1):.3f}, "
          f"seed {ag.effect_size(acc, 2):.3f}")

    print("\n[3/6] The same photos with and without neighbors from their session")
    gain, r = [], np.random.default_rng(0)
    for k in range(ag.FOLDS):
        scored, val, without, with_ = ag.paired_conditions(y, kept, k, r)
        a, b = (((X[scored] @ W + c).argmax(1) == y[scored]).astype(float)
                for W, c in (ag.train_layer(X, copies, y, tr, val, "adam", 1) for tr in (without, with_)))
        gain.append((b - a).mean())
    print(f"  mean gain from neighbors: {np.mean(gain):.3f}")

    diff, r = [], np.random.default_rng(0)
    for k in range(ag.FOLDS):
        train, val, te = ag.train_val_test(kept, k)
        a, b = (((X[te] @ W + c).argmax(1) == y[te]).mean()
                for W, c in (ag.train_layer(X, copies, y, tr, val, "adam", 1)
                             for tr in ag.few_and_many_sessions(y, s, train, 0.25, r)))
        diff.append(b - a)
    print(f"  a quarter of the training photos, from many sessions instead of few: {np.mean(diff):+.3f}")

    print("\n[4/6] From the photo to the time")
    for name, folds in (("random folds", random), ("sessions together", kept)):
        predicted, guess, fixed = np.empty(len(t)), np.empty(len(t)), np.empty(len(t))
        for k in range(ag.FOLDS):
            te = folds == k
            predicted[te] = ag.predict_time(X[~te], t[~te], X[te])
            guess[te] = ag.same_class_guess(t[~te], y[~te], y[te], rng)
            fixed[te] = ag.fixed_time_guess(t[~te], y[~te], y[te], 300)
        print(f"  {name:18s} within 5 minutes: {ag.share_within(predicted, t, 300):.3f} "
              f"(knows only the disease: {ag.share_within(guess, t, 300):.3f} random photo, "
              f"{ag.share_within(fixed, t, 300):.3f} fixed time)")
    te = random == 0
    for bar in (0, 3):
        p = ag.predict_time(X[~te], t[~te], X[te], test_times=t[te], bar=bar)
        print(f"  one random fold, within 1 minute, {'photos within 3 s barred:' if bar else 'all photos allowed:      '} "
              f"{ag.share_within(p, t[te], 60):.3f}")

    print("\n[5/6] Changed diagnoses and averaged layers")
    train, val, te = ag.train_val_test(random, 0)
    layers = [ag.train_layer(X, copies, y, train, val, "adam", seed) for seed in range(8)]
    label = lambda layer: (X[te] @ layer[0] + layer[1]).argmax(1)
    print(f"  two single runs disagree on {ag.disagreement(label(layers[0]), label(layers[4])):.3f} of the photos, two "
          f"averages of four on {ag.disagreement(label(ag.average_layers(layers[:4])), label(ag.average_layers(layers[4:]))):.3f}")
    slow, fast = (ag.ees(90, 1.0, start, 0.03, 10) for start in (5.0, 0.05))
    print(f"  Edge-Efficiency Score for 10 requests: {slow:.1f} with a 5 s start, {fast:.1f} with a 0.05 s start")

    print("\n[6/6] Implementation checks")
    verdict = lambda ok: "IDENTICAL" if ok else "*** DIFFERS ***"
    a, b = np.where(~test)[0], np.where(test)[0]
    same = True
    for times in (t, np.floor(t / 40) * 40):                  # the second set has many photos with equal times
        naive = []
        for i in b:
            gap = np.abs(times[a] - times[i])
            near = a[gap == gap.min()]
            naive.append(y[near[times[near] == times[near].min()][-1]])
        same &= (ag.clock(times[a], y[a], times[b]) == naive).all()
    print("  clock against a direct search ............", verdict(same))
    count = 1 + sum(t2 - t1 > ag.SESSION_PAUSE for t1, t2 in zip(np.sort(t)[:-1], np.sort(t)[1:]))
    print("  sessions against counting pauses .........", verdict(count == s.max() + 1))
    print("  no session on two sides of a split .......", verdict(all(len(set(kept[s == i])) == 1 for i in set(s))))
    scored, _, without, with_ = ag.paired_conditions(y, kept, 0, np.random.default_rng(1))
    print("  paired training sets, class counts .......", verdict((np.bincount(y[without]) == np.bincount(y[with_])).all()))
    few, many = ag.few_and_many_sessions(y, s, a, 0.25, np.random.default_rng(1))
    print("  few and many sessions, class counts ......", verdict((np.bincount(y[few]) == np.bincount(y[many])).all()
                                                                 and len(set(s[few])) < len(set(s[many]))))
    T = np.sort(t[a][y[a] == 0])
    covered = max(((T >= start) & (T <= start + 600)).sum() for start in T)
    fixed = ag.fixed_time_guess(t[a], y[a], np.zeros(len(T), int), 300)
    print("  fixed time against trying every window ...", verdict(round(ag.share_within(fixed, T, 300) * len(T)) == covered))
    mean_scores = np.mean([X[te] @ W + c for W, c in layers], 0)
    W, c = ag.average_layers(layers)
    print("  averaged layer against averaged scores ...", verdict(np.allclose(X[te] @ W + c, mean_scores, atol=1e-4)))
    names = [f"class{c}/IMG_20250101_{hour:02d}{minute:02d}{sec:02d}.jpg" for c, hour in enumerate((9, 11))
             for minute in range(3) for sec in range(60)]
    extra = ["class0/WhatsApp Image 2025-01-01 at 10.00.00.jpg", "class0/IMG_20250101_100500.jpg",
             "class1/IMG_20250101_100500.jpg", "class0/IMG_20250101_090000_flip.jpg", "class1/IMG_20250101_110001 (1).jpg",
             "class0/IMG_20250101_101500_123.jpg", "class1/noisy_IMG_20250101_111500.jpg"]
    result = ag.audit(names + extra)                           # none of the seven extra names may be counted
    print("  audit of a list of file names ............",
          verdict(result["balanced_accuracy"] == 1.0 and result["photos"] == len(names)
                  and result["classes_not_scored"] == "none"))
    untimed = [f"class2/leaf_{i}.jpg" for i in range(40)]      # a third class whose names hold no time
    print("  class that cannot be scored is named .....", verdict(ag.audit(names + untimed)["classes_not_scored"] == "class2"))
    first = [f"rust/IMG_{i}.jpg" for i in range(1000, 1300)]
    print("  two datasets with the same photos ........",
          verdict(ag.same_photos(names, names[:250] + [f"class0/flip_{i}.jpg" for i in range(2000)]) and ag.same_photos(first, [n.replace("rust", "Rust") for n in first])
                  and not ag.same_photos(first, [n.replace("rust", "mildew") for n in first])))
    p = ag.predict_time(X[a], t[a], X[b], test_times=t[b], bar=3)
    print("  barred training photos are never chosen ..", verdict((np.abs(p - t[b]) > 3).all()
                  and np.isnan(ag.predict_time(X[a], t[a], X[b], test_times=t[b], bar=1e9)).all()))


if __name__ == "__main__":
    main()
