import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

TPR_TARGET = 0.95  # usability budget: accept >= 95% of genuine attempts
TNR_TARGET = 0.99  # security budget: reject >= 99% of impostor attempts


def operating_points(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    # FPR @ TPR: lowest FPR among thresholds that reach TPR >= target
    fpr_at_tpr = fpr[np.argmax(tpr >= TPR_TARGET)]
    # FNR @ TNR: lowest FNR among thresholds that keep TNR >= target
    fnr_at_tnr = 1 - tpr[fpr <= 1 - TNR_TARGET].max()
    # EER: point where FPR and FNR cross
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    eer = (fpr[i] + 1 - tpr[i]) / 2
    return {"auc": roc_auc_score(y, s), "fpr@tpr0.95": fpr_at_tpr,
            "fnr@tnr0.99": fnr_at_tnr, "eer": eer}


def evaluate(df):
    rows = []
    for k, g in df.groupby("enroll_k"):
        pooled = operating_points(g.label.values, g.score.values)
        if pooled["auc"] < 0.5:
            print(f"WARNING k={k}: AUC {pooled['auc']:.3f} < 0.5 - is the score sign inverted? "
                  "Higher must mean more likely genuine.")
        per_subject = pd.DataFrame(
            [operating_points(h.label.values, h.score.values) for _, h in g.groupby("subject")])
        rows.append({"enroll_k": k, "view": "pooled (one global threshold)", **pooled})
        rows.append({"enroll_k": k, "view": "per-subject mean", **per_subject.mean().to_dict()})
        rows.append({"enroll_k": k, "view": "per-subject worst", **{
            c: (per_subject[c].min() if c == "auc" else per_subject[c].max()) for c in per_subject}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = evaluate(pd.read_csv(sys.argv[1]))
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
