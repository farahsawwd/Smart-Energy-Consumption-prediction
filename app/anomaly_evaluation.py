"""Test anomaly detection with artificial changes to consumption."""
import numpy as np
import pandas as pd

from app.anomaly_detection import detect_anomalies
from app.features import prepare_features
from app.prediction import predict_features


def summarize_injections(flags, event_mask, follow_on_mask, events):
    """Score injected events and count later alerts separately.

    Background readings are assumed negative only for this synthetic test."""
    flags, event_mask, follow_on_mask = map(lambda x: np.asarray(x, dtype=bool),
                                           (flags, event_mask, follow_on_mask))
    if not (flags.shape == event_mask.shape == follow_on_mask.shape):
        raise ValueError("Synthetic flags and masks must align.")
    follow_on_mask = follow_on_mask & ~event_mask
    background = ~event_mask & ~follow_on_mask
    tp = int((flags & event_mask).sum())
    fn = int((~flags & event_mask).sum())
    fp = int((flags & background).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    delays = []
    for start, end in events:
        hits = np.flatnonzero(flags[start:end])
        if len(hits):
            delays.append(int(hits[0]) * 10)
    return {"injected_readings": int(event_mask.sum()), "tp": tp, "fn": fn,
            "background_alerts": fp, "background_readings": int(background.sum()),
            "synthetic_precision": precision, "synthetic_recall": recall,
            "synthetic_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "events": len(events), "events_detected": len(delays),
            "event_recall": len(delays) / len(events) if events else 0.0,
            "median_detection_delay_minutes": float(np.median(delays)) if delays else None,
            "follow_on_alerts": int((flags & follow_on_mask).sum()),
            "follow_on_readings": int(follow_on_mask.sum())}


def synthetic_evaluation(processed, test_index, bundle, detector, config):
    """Inject each scenario into a fresh copy and rebuild its history features."""
    n = len(test_index)
    if config["follow_on_readings"] != 144:
        raise ValueError("Follow-on tracking must cover the model's 144-reading history.")
    rng = np.random.default_rng(config["synthetic_seed"])
    starts = np.linspace(144, n - 144 - 12 - 1, config["events_per_scenario"], dtype=int)
    starts += rng.integers(-12, 13, size=len(starts))
    if starts.min() < 0 or starts.max() + 12 + 144 >= n or (np.diff(starts) <= 156).any():
        raise ValueError("Test period is too short for separated synthetic events.")
    scenarios = [("spike", value, 1) for value in config["spike_add_wh"]]
    scenarios += [("drop", value, 1) for value in config["drop_multipliers"]]
    scenarios += [("sustained", value, config["sustained_duration_readings"])
                  for value in config["sustained_add_wh"]]
    scenarios += [("flatline", duration, duration) for duration in config["flatline_duration_readings"]]
    summaries, event_records = [], []
    for kind, severity, duration in scenarios:
        modified = processed.set_index("date").copy()
        event_mask, follow_on = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        events = []
        for start in starts:
            end = int(start + duration)
            times = test_index[start:end]
            original = modified.loc[times, "Appliances"].to_numpy(dtype=float)
            if kind in ("spike", "sustained"):
                replacement = original + severity
            elif kind == "drop":
                replacement = original * severity
            else:
                replacement = np.repeat(float(modified.loc[test_index[start - 1], "Appliances"]), duration)
            modified.loc[times, "Appliances"] = replacement
            event_mask[start:end] = True
            follow_on[end:end + 144] = True
            events.append((int(start), end))
        features = prepare_features(modified.reset_index())
        X, actual = features.X.loc[test_index], features.y.loc[test_index]
        result = pd.DataFrame({"actual_wh": actual, "predicted_wh": predict_features(bundle, X)})
        result = detect_anomalies(bundle, detector, result)
        flags = result.is_anomaly.to_numpy(dtype=bool)
        summaries.append({"type": kind, "severity": severity, "duration_readings": duration,
                          **summarize_injections(flags, event_mask, follow_on, events)})
        for number, (start, end) in enumerate(events, 1):
            hits = np.flatnonzero(flags[start:end])
            event_records.append({"type": kind, "severity": severity, "event": number,
                                  "start": str(test_index[start]), "end": str(test_index[end - 1]),
                                  "detected": bool(len(hits)),
                                  "delay_minutes": int(hits[0]) * 10 if len(hits) else None,
                                  "max_score_wh": float(result.anomaly_score.iloc[start:end].max())})
    return pd.DataFrame(summaries), pd.DataFrame(event_records)
