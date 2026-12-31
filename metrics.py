import math

import numpy as np
from scipy import stats


def pearson_r(y_true, y_pred):
    r, _ = stats.pearsonr(y_true, y_pred)
    return r


def rmse(y_true, y_pred):
    return math.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def concordance_index(y_true, y_pred):
    """Harrell's Concordance Index, vectorized O(n^2)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    i, j = np.triu_indices(len(y_true), k=1)
    dt = y_true[i] - y_true[j]
    dp = y_pred[i] - y_pred[j]
    mask = dt != 0
    dt, dp = dt[mask], dp[mask]
    concordant = np.sum(dt * dp > 0)
    tied = np.sum(dp == 0) * 0.5
    total = len(dt)
    return (concordant + tied) / total if total > 0 else 0.5


def dta_sd(y_true, y_pred):
    """
    SD in many affinity papers: std of residuals after linear fit
    y_true ~= a * y_pred + b.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = y_true.size
    if n < 3:
        return float("nan")
    if np.std(y_pred) < 1e-12:
        return float("nan")
    a, b = np.polyfit(y_pred, y_true, deg=1)
    resid = y_true - (a * y_pred + b)
    return float(np.sqrt(np.sum(resid ** 2) / (n - 1)))


def dta_auc(y_true, y_pred, threshold=7.0):
    """
    ROC-AUC after binarizing affinity by threshold (default pK >= 7.0 as active).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_bin = (y_true >= float(threshold)).astype(np.int64)
    n_pos = int((y_bin == 1).sum())
    n_neg = int((y_bin == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(y_pred)
    sum_pos_ranks = float(ranks[y_bin == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def compute_metrics(y_true, y_pred, dta_auc_threshold=7.0):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    r = pearson_r(y_true, y_pred)
    return {
        "r": r,
        "pearson_r": r,  # keep backward compatibility for old logging/meta keys
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "ci": concordance_index(y_true, y_pred),
        "sd": dta_sd(y_true, y_pred),
        "auc": dta_auc(y_true, y_pred, threshold=dta_auc_threshold),
    }


def compute_bs_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.array(y_true).astype(np.int64)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + eps)
    mcc = ((tp * tn) - (fp * fn)) / mcc_den if mcc_den > 0 else 0.0
    pos_ratio = y_true.mean() if y_true.size > 0 else 0.0

    # ROC-AUC via rank statistic (equivalent to Mann-Whitney U based AUC).
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos > 0 and n_neg > 0:
        ranks = stats.rankdata(y_prob)
        sum_pos_ranks = float(ranks[y_true == 1].sum())
        roc_auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    else:
        roc_auc = float("nan")

    # PR-AUC as Average Precision (threshold-free).
    if n_pos > 0:
        order = np.argsort(-y_prob)
        y_sorted = y_true[order]
        tp_cum = np.cumsum(y_sorted == 1)
        fp_cum = np.cumsum(y_sorted == 0)
        precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1)
        ap = float(np.sum(precision_curve[y_sorted == 1]) / n_pos)
    else:
        ap = float("nan")

    return {
        "bs_mcc": float(mcc),
        "bs_precision": float(precision),
        "bs_recall": float(recall),
        "bs_f1": float(f1),
        "bs_pr_auc": float(ap),
        "bs_roc_auc": float(roc_auc),
        "bs_pos_ratio": float(pos_ratio),
    }
