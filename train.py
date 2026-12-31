import math
import json
import random
import argparse
import os
import csv
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import dgl
from scipy import stats

from biedgeDataset import MyHeteroDataSet
from model import BiGVRDTA


CHAR_SMI_SET = {
    "(": 1, ".": 2, "0": 3, "2": 4, "4": 5, "6": 6, "8": 7, "@": 8,
    "B": 9, "D": 10, "F": 11, "H": 12, "L": 13, "N": 14, "P": 15, "R": 16,
    "T": 17, "V": 18, "Z": 19, "\\": 20, "b": 21, "d": 22, "f": 23, "h": 24,
    "l": 25, "n": 26, "r": 27, "t": 28, "#": 29, "%": 30, ")": 31, "+": 32,
    "-": 33, "/": 34, "1": 35, "3": 36, "5": 37, "7": 38, "9": 39, "=": 40,
    "A": 41, "C": 42, "E": 43, "G": 44, "I": 45, "K": 46, "M": 47, "O": 48,
    "S": 49, "U": 50, "W": 51, "Y": 52, "[": 53, "]": 54, "a": 55, "c": 56,
    "e": 57, "g": 58, "i": 59, "m": 60, "o": 61, "s": 62, "u": 63, "y": 64,
}
CHARPROTSET = {
    "A": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": 7, "I": 8,
    "K": 9, "L": 10, "M": 11, "N": 12, "P": 13, "Q": 14, "R": 15,
    "S": 16, "T": 17, "V": 18, "W": 19, "Y": 20, "X": 21, "O": 22,
    "U": 23, "Z": 24,
}


def encode_smiles(smiles, max_len):
    arr = np.zeros(max_len, dtype=np.int64)
    for i, ch in enumerate(str(smiles)[:max_len]):
        arr[i] = CHAR_SMI_SET.get(ch, 0)
    return arr


def encode_sequence(sequence, max_len):
    arr = np.zeros(max_len, dtype=np.int64)
    for i, ch in enumerate(str(sequence).upper()[:max_len]):
        arr[i] = CHARPROTSET.get(ch, CHARPROTSET["X"])
    return arr


def parse_bool(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_seq_smi_metadata(path):
    metadata = {}
    if not path:
        return metadata
    if not os.path.exists(path):
        raise FileNotFoundError(f"Sequence/SMILES metadata not found: {path}")
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pdbid = str(row.get("pdbid", "")).strip().lower()
            if not pdbid:
                continue
            metadata[pdbid] = {
                "complete": parse_bool(row.get("complete", "")),
                "smiles": row.get("smiles", "") or "",
                "protein_sequence": row.get("protein_sequence", "") or "",
            }
    return metadata


def split_metadata_path(metadata_dir, split_name):
    if not metadata_dir:
        return None
    filenames = {
        "train": "train.csv",
        "val": "val.csv",
        "test2016": "test_casf2016.csv",
        "test2013": "test_casf2013.csv",
        "test_bdb2020": "test_bdb2020.csv",
    }
    return os.path.join(metadata_dir, filenames[split_name])


class PDBBindDataset(Dataset):
    """Load all .bin graph files from one split directory."""

    def __init__(self, data_dir, metadata_csv=None, use_seq_smi=False,
                 max_seq_len=1300, max_smi_len=120):
        self.samples = []
        self.use_seq_smi = bool(use_seq_smi)
        self.max_seq_len = int(max_seq_len)
        self.max_smi_len = int(max_smi_len)
        self.metadata = load_seq_smi_metadata(metadata_csv) if self.use_seq_smi else {}
        bin_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".bin")])

        if not bin_files:
            raise FileNotFoundError(f"No .bin files found in {data_dir}")

        for fname in bin_files:
            fpath = os.path.join(data_dir, fname)
            pdbid = os.path.splitext(fname)[0].lower()
            try:
                graphs, labels = MyHeteroDataSet.load(fpath)
                for g, lbl in zip(graphs, labels):
                    if self.use_seq_smi:
                        meta = self.metadata.get(pdbid, {})
                        has_modal = (
                            bool(meta.get("complete"))
                            and bool(meta.get("smiles"))
                            and bool(meta.get("protein_sequence"))
                        )
                        seq = encode_sequence(meta.get("protein_sequence", ""), self.max_seq_len)
                        smi = encode_smiles(meta.get("smiles", ""), self.max_smi_len)
                        self.samples.append((g, lbl.item(), seq, smi, float(has_modal)))
                    else:
                        self.samples.append((g, lbl.item()))
            except Exception as e:
                print(f"Warning: failed to load {fname}: {e}")

        print(f"Loaded {len(self.samples)} complexes from {data_dir}")
        if self.use_seq_smi:
            modal_count = sum(int(s[-1] > 0.0) for s in self.samples)
            print(f"  Sequence/SMILES complete: {modal_count}/{len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    if len(batch[0]) == 2:
        graphs, labels = zip(*batch)
        batched_g = dgl.batch(graphs)
        labels_t = torch.tensor(labels, dtype=torch.float32)
        return batched_g, labels_t

    graphs, labels, seqs, smis, masks = zip(*batch)
    batched_g = dgl.batch(graphs)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    seq_t = torch.tensor(np.stack(seqs), dtype=torch.long)
    smi_t = torch.tensor(np.stack(smis), dtype=torch.long)
    mask_t = torch.tensor(masks, dtype=torch.float32)
    return batched_g, labels_t, seq_t, smi_t, mask_t


def get_feat(batched_g):
    return {
        "ligand_atom": batched_g.nodes["ligand_atom"].data["feat"],
        "residue": batched_g.nodes["residue"].data["feat"],
    }


def get_bs_labels(batched_g):
    """Use precomputed all-atom residue labels stored in new processed data."""
    if "bs_label" not in batched_g.nodes["residue"].data:
        raise KeyError(
            "Missing residue bs_label in graph. Please use the newly processed "
            "dataset with precomputed all-atom BS labels."
        )
    return batched_g.nodes["residue"].data["bs_label"].to(batched_g.device)


def compute_bs_pos_weight_from_dataset(dataset):
    """Estimate BCE pos_weight = #negative / #positive from the training split."""
    pos_count = 0.0
    total_count = 0.0

    for sample in dataset.samples:
        graph = sample[0]
        if "bs_label" not in graph.nodes["residue"].data:
            raise KeyError(
                "Missing residue bs_label in graph. Please regenerate the dataset "
                "with binding-site labels before enabling --use_bs_task."
            )
        bs = graph.nodes["residue"].data["bs_label"].float()
        pos_count += float(bs.sum().item())
        total_count += float(bs.numel())

    neg_count = total_count - pos_count
    if pos_count <= 0:
        raise ValueError("Training split has no positive BS labels; cannot auto-compute bs_pos_weight.")

    pos_weight = neg_count / pos_count
    pos_ratio = pos_count / max(total_count, 1.0)
    return pos_weight, pos_ratio, pos_count, neg_count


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


def pairwise_rank_loss(y_pred, y_true, margin=0.1, min_label_diff=0.0):
    """
    Batch-wise pairwise ranking loss for DTA.
    It encourages higher-affinity samples to get higher predictions.
    """
    y_pred = y_pred.view(-1)
    y_true = y_true.view(-1)
    if y_pred.numel() < 2:
        return y_pred.new_zeros(())

    true_diff = y_true.unsqueeze(1) - y_true.unsqueeze(0)
    pred_diff = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)
    mask = true_diff > float(min_label_diff)
    if not torch.any(mask):
        return y_pred.new_zeros(())

    return F.relu(float(margin) - pred_diff[mask]).mean()


def build_dta_criterion(dta_loss, smooth_l1_beta=1.0):
    if dta_loss == "mse":
        return nn.MSELoss()
    if dta_loss == "smooth_l1":
        return nn.SmoothL1Loss(beta=float(smooth_l1_beta))
    raise ValueError(f"Unsupported dta_loss: {dta_loss}")


def format_float_for_tag(value):
    text = f"{float(value):g}"
    return text.replace("-", "m").replace(".", "p")


def build_run_tag(args):
    parts = ["mt" if args.use_bs_task else "dta"]
    if args.use_seq_smi_branch:
        parts.extend(["seqsmi", "featfc01"])
    else:
        parts.append("graph")
    if args.cross_attention_layers != "all":
        parts.append("crossattn3only")
    parts.extend([
        f"loss{args.dta_loss}",
        f"rank{format_float_for_tag(args.rank_loss_weight)}",
        f"lr{format_float_for_tag(args.lr)}",
        f"wd{format_float_for_tag(args.weight_decay)}",
        f"bs{format_float_for_tag(args.lambda_bs) if args.use_bs_task else 'off'}",
        f"bspool{format_float_for_tag(args.bs_pool_alpha)}",
        f"ep{args.epochs}",
        f"seed{args.seed}",
    ])
    return "_".join(parts)


def build_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _bs_f1(metrics):
    return float(metrics.get("bs_f1", 0.0))


def is_better_bs_f1(metrics, best_metrics, rmse_tol=0.01):
    """
    Checkpoint rule:
    1. Prefer higher BS-F1.
    2. If BS-F1 values are tied, prefer lower RMSE.
    """
    if best_metrics is None:
        return True

    f1 = _bs_f1(metrics)
    best_f1 = _bs_f1(best_metrics)
    rmse = float(metrics["rmse"])
    best_rmse = float(best_metrics["rmse"])

    if f1 > best_f1:
        return True
    if abs(f1 - best_f1) <= 1e-12 and rmse < best_rmse - rmse_tol:
        return True
    return False


def is_better_rmse_f1(metrics, best_metrics, rmse_tol=0.01):
    """
    Checkpoint rule:
    1. Prefer clearly lower RMSE.
    2. If RMSE values are close, prefer higher BS-F1.
    """
    if best_metrics is None:
        return True

    rmse = float(metrics["rmse"])
    best_rmse = float(best_metrics["rmse"])
    f1 = _bs_f1(metrics)
    best_f1 = _bs_f1(best_metrics)

    if rmse < best_rmse - rmse_tol:
        return True
    if abs(rmse - best_rmse) <= rmse_tol and f1 > best_f1:
        return True
    return False


def is_better_rmse(metrics, best_metrics):
    """Checkpoint rule: prefer lower validation RMSE."""
    if best_metrics is None:
        return True
    return float(metrics["rmse"]) < float(best_metrics["rmse"])


def is_better_r(metrics, best_metrics):
    """Checkpoint rule: prefer higher validation Pearson r."""
    if best_metrics is None:
        return True
    return float(metrics["r"]) > float(best_metrics["r"])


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


def unpack_model_output(model_output):
    if isinstance(model_output, tuple):
        if len(model_output) != 2:
            raise ValueError(f"Expected model to return 2 outputs, got {len(model_output)}")
        return model_output
    return model_output, None


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log_grad_norms(model, epoch):
    print(f"\n  [Grad Norms @ Epoch {epoch}]")
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        norm = p.grad.norm().item()
        tag = ""
        if norm < 1e-6:
            tag = "  <- vanishing"
        elif norm > 5.0:
            tag = "  <- large (will be clipped)"
        print(f"    {name:55s}  {norm:.3e}{tag}")


def train_one_epoch(model, loader, optimizer, criterion, device,
                    epoch=0, log_grad=False, lambda_bs=0.5, bs_pos_weight=4.0,
                    use_bs_task=False, scaler=None, rank_loss_weight=0.0,
                    rank_margin=0.1, rank_min_label_diff=0.0):
    model.train()
    total_loss = 0.0
    total_dta_loss = 0.0
    total_rank_loss = 0.0
    total_bs_loss = 0.0
    n = 0
    pw = torch.tensor([bs_pos_weight], device=device) if use_bs_task else None
    use_amp = scaler is not None and scaler.is_enabled()

    for batch_idx, batch in enumerate(loader):
        if len(batch) == 2:
            batched_g, labels = batch
            seq_tokens = smi_tokens = seq_smi_mask = None
        else:
            batched_g, labels, seq_tokens, smi_tokens, seq_smi_mask = batch
            seq_tokens = seq_tokens.to(device, non_blocking=True)
            smi_tokens = smi_tokens.to(device, non_blocking=True)
            seq_smi_mask = seq_smi_mask.to(device, non_blocking=True)
        batched_g = batched_g.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        feat = get_feat(batched_g)
        bs_labels = get_bs_labels(batched_g) if use_bs_task else None

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp):
            dta_pred, bs_logits = unpack_model_output(
                model(
                    batched_g,
                    feat,
                    seq_tokens=seq_tokens,
                    smi_tokens=smi_tokens,
                    seq_smi_mask=seq_smi_mask,
                )
            )
            loss_dta = criterion(dta_pred.squeeze(-1), labels)
            loss_rank = torch.zeros((), device=device)
            if rank_loss_weight > 0:
                loss_rank = pairwise_rank_loss(
                    dta_pred.squeeze(-1),
                    labels,
                    margin=rank_margin,
                    min_label_diff=rank_min_label_diff,
                )
            loss_bs = torch.zeros((), device=device)
            loss = loss_dta + rank_loss_weight * loss_rank
            if use_bs_task:
                if bs_logits is None:
                    raise ValueError("BS task is enabled, but model did not return bs_logits.")
                loss_bs = F.binary_cross_entropy_with_logits(bs_logits, bs_labels, pos_weight=pw)
                loss = loss + lambda_bs * loss_bs

        if use_amp:
            scaler.scale(loss).backward()
            if log_grad and batch_idx == 0:
                scaler.unscale_(optimizer)
                log_grad_norms(model, epoch)
            else:
                scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if log_grad and batch_idx == 0:
                log_grad_norms(model, epoch)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_loss += loss.item() * len(labels)
        total_dta_loss += loss_dta.item() * len(labels)
        total_rank_loss += loss_rank.item() * len(labels)
        total_bs_loss += loss_bs.item() * len(labels)
        n += len(labels)

    return {
        "train_total_loss": total_loss / n,
        "train_dta_loss": total_dta_loss / n,
        "train_rank_loss": total_rank_loss / n,
        "train_bs_loss": total_bs_loss / n,
    }


@torch.no_grad()
def evaluate(model, loader, device, criterion=None, use_bs_task=False, scaler=None, dta_auc_threshold=7.0):
    model.eval()
    all_pred = []
    all_true = []
    all_bs_prob = []
    all_bs_true = []
    total_dta_loss = 0.0
    total_dta_n = 0
    total_bs_bce = 0.0
    total_bs_n = 0
    use_amp = scaler is not None and scaler.is_enabled()

    for batch in loader:
        if len(batch) == 2:
            batched_g, labels = batch
            seq_tokens = smi_tokens = seq_smi_mask = None
        else:
            batched_g, labels, seq_tokens, smi_tokens, seq_smi_mask = batch
            seq_tokens = seq_tokens.to(device, non_blocking=True)
            smi_tokens = smi_tokens.to(device, non_blocking=True)
            seq_smi_mask = seq_smi_mask.to(device, non_blocking=True)
        batched_g = batched_g.to(device, non_blocking=True)
        labels_device = labels.to(device, non_blocking=True)
        feat = get_feat(batched_g)
        bs_labels = get_bs_labels(batched_g) if use_bs_task else None
        with torch.cuda.amp.autocast(enabled=use_amp):
            dta_pred, bs_logits = unpack_model_output(
                model(
                    batched_g,
                    feat,
                    seq_tokens=seq_tokens,
                    smi_tokens=smi_tokens,
                    seq_smi_mask=seq_smi_mask,
                )
            )

        if criterion is not None:
            dta_loss = criterion(dta_pred.squeeze(-1), labels_device)
            total_dta_loss += dta_loss.item() * labels_device.numel()
            total_dta_n += labels_device.numel()

        pred = dta_pred.squeeze(-1).cpu().numpy()
        all_pred.extend(pred.tolist())
        all_true.extend(labels.numpy().tolist())

        if use_bs_task:
            if bs_logits is None:
                raise ValueError("BS task is enabled, but model did not return bs_logits.")
            bs_prob = torch.sigmoid(bs_logits)
            all_bs_prob.extend(bs_prob.detach().cpu().numpy().tolist())
            all_bs_true.extend(bs_labels.detach().cpu().numpy().tolist())

            bs_bce = F.binary_cross_entropy_with_logits(bs_logits, bs_labels, reduction="mean")
            total_bs_bce += bs_bce.item() * bs_labels.numel()
            total_bs_n += bs_labels.numel()

    metrics = compute_metrics(all_true, all_pred, dta_auc_threshold=dta_auc_threshold)
    if criterion is not None:
        metrics["loss"] = total_dta_loss / max(total_dta_n, 1)
    if use_bs_task:
        metrics.update(compute_bs_metrics(all_bs_true, all_bs_prob))
        metrics["bs_bce"] = total_bs_bce / max(total_bs_n, 1)
    return metrics


def main(args):
    set_seed(args.seed)
    if not 0.0 <= args.bs_pool_alpha <= 1.0:
        raise ValueError("--bs_pool_alpha must be between 0 and 1.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")

    train_set = PDBBindDataset(
        args.train_dir,
        metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "train"),
        use_seq_smi=args.use_seq_smi_branch,
        max_seq_len=args.max_seq_len,
        max_smi_len=args.max_smi_len,
    )
    val_set = PDBBindDataset(
        args.val_dir,
        metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "val"),
        use_seq_smi=args.use_seq_smi_branch,
        max_seq_len=args.max_seq_len,
        max_smi_len=args.max_smi_len,
    ) if args.val_dir and os.path.isdir(args.val_dir) else None
    test16_set = PDBBindDataset(
        args.test2016_dir,
        metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "test2016"),
        use_seq_smi=args.use_seq_smi_branch,
        max_seq_len=args.max_seq_len,
        max_smi_len=args.max_smi_len,
    )
    test13_set = PDBBindDataset(
        args.test2013_dir,
        metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "test2013"),
        use_seq_smi=args.use_seq_smi_branch,
        max_seq_len=args.max_seq_len,
        max_smi_len=args.max_smi_len,
    ) if args.test2013_dir else None
    test_bdb2020_set = (
        PDBBindDataset(
            args.test_bdb2020_dir,
            metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "test_bdb2020"),
            use_seq_smi=args.use_seq_smi_branch,
            max_seq_len=args.max_seq_len,
            max_smi_len=args.max_smi_len,
        )
        if args.test_bdb2020_dir and os.path.isdir(args.test_bdb2020_dir)
        else None
    )

    if val_set is None:
        raise ValueError(
            "Validation set is required for model selection. "
            "Please provide a valid --val_dir."
        )

    nw = args.num_workers
    pin = nw > 0 and torch.cuda.is_available()
    loader_kwargs = dict(
        collate_fn=collate_fn,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        **loader_kwargs,
    )
    test16_loader = DataLoader(
        test16_set, batch_size=args.batch_size, shuffle=False,
        **loader_kwargs,
    )
    test13_loader = DataLoader(
        test13_set, batch_size=args.batch_size, shuffle=False,
        **loader_kwargs,
    ) if test13_set else None
    test_bdb2020_loader = DataLoader(
        test_bdb2020_set, batch_size=args.batch_size, shuffle=False,
        **loader_kwargs,
    ) if test_bdb2020_set else None

    model = BiGVRDTA(
        in_feat_ligand=108,
        in_feat_residue=128,
        ligand_edge_dim=23,
        residue_edge_dim=429,
        cross_num_heads=4,
        cross_dropout=0.1,
        bs_pool_alpha=args.bs_pool_alpha,
        cross_attention_layers=args.cross_attention_layers,
        use_seq_smi_branch=args.use_seq_smi_branch,
        seq_smi_beta=args.seq_smi_beta,
        seq_smi_fusion=args.seq_smi_fusion,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")
    print(f"Cross-attention layers: {args.cross_attention_layers}")
    print("Sequence/SMILES fusion operation: concatenation before fc01")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-5
    )
    criterion = build_dta_criterion(args.dta_loss, smooth_l1_beta=args.smooth_l1_beta)
    print(
        f"DTA loss: {args.dta_loss}"
        f"{f' (beta={args.smooth_l1_beta:g})' if args.dta_loss == 'smooth_l1' else ''}"
    )
    if args.rank_loss_weight > 0:
        print(
            "Rank loss enabled: "
            f"weight={args.rank_loss_weight:g}, margin={args.rank_margin:g}, "
            f"min_label_diff={args.rank_min_label_diff:g}"
        )
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    actual_bs_pos_weight = args.bs_pos_weight
    if args.use_bs_task:
        if actual_bs_pos_weight is None or actual_bs_pos_weight <= 0:
            actual_bs_pos_weight, train_bs_pos_ratio, train_bs_pos_count, train_bs_neg_count = \
                compute_bs_pos_weight_from_dataset(train_set)
            print(
                "Auto bs_pos_weight from training split: "
                f"{actual_bs_pos_weight:.4f} "
                f"(pos_ratio={train_bs_pos_ratio:.4f}, "
                f"pos={train_bs_pos_count:.0f}, neg={train_bs_neg_count:.0f})"
            )
        else:
            print(f"Using manual bs_pos_weight={actual_bs_pos_weight:.4f}")

    best_epoch = 0
    best_metrics = None
    best_val_loss = float("inf")
    os.makedirs(args.save_dir, exist_ok=True)
    run_timestamp = build_timestamp()
    run_tag = build_run_tag(args)
    run_name = f"best_model_{run_timestamp}_{run_tag}"
    run_save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(run_save_dir, exist_ok=True)
    best_ckpt_path = os.path.join(run_save_dir, f"{run_name}_best_model.pt")
    best_metrics_path = os.path.join(run_save_dir, f"{run_name}_best_model_metrics.json")
    print(f"Artifacts will be saved to: {run_save_dir}")

    if args.use_bs_task:
        print(
            f"\n{'Epoch':>6} {'TrainTot':>10} {'TrainDTA':>10} {'TrainRank':>10} {'TrainBS':>9} "
            f"{'ValLoss':>9} {'Val r':>10} {'RMSE':>7} {'MAE':>7} {'CI':>7} {'BS-F1':>7}"
        )
        print("-" * 116)
    else:
        print(
            f"\n{'Epoch':>6} {'TrainTot':>10} {'TrainDTA':>10} {'TrainRank':>10} "
            f"{'ValLoss':>9} {'Val r':>10} {'RMSE':>7} {'MAE':>7} {'CI':>7}"
        )
        print("-" * 96)

    for epoch in range(1, args.epochs + 1):
        log_grad = args.log_grad_every > 0 and epoch % args.log_grad_every == 0
        train_info = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch=epoch,
            log_grad=log_grad,
            lambda_bs=args.lambda_bs,
            bs_pos_weight=actual_bs_pos_weight,
            use_bs_task=args.use_bs_task,
            scaler=scaler,
            rank_loss_weight=args.rank_loss_weight,
            rank_margin=args.rank_margin,
            rank_min_label_diff=args.rank_min_label_diff,
        )
        metrics = evaluate(
            model, val_loader, device,
            criterion=criterion,
            use_bs_task=args.use_bs_task, scaler=scaler,
            dta_auc_threshold=args.dta_auc_threshold,
        )
        scheduler.step(metrics["rmse"])

        def _save_checkpoint_meta(path, best_epoch, monitor_name, monitor_metrics):
            meta = {
                "best_epoch": best_epoch,
                "monitor_name": monitor_name,
                "best_monitor_metrics": monitor_metrics,
                "run_name": run_name,
                "run_timestamp": run_timestamp,
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "dta_loss": args.dta_loss,
                "smooth_l1_beta": args.smooth_l1_beta,
                "rank_loss_weight": args.rank_loss_weight,
                "rank_margin": args.rank_margin,
                "rank_min_label_diff": args.rank_min_label_diff,
                "use_bs_task": args.use_bs_task,
                "bs_pos_weight": actual_bs_pos_weight,
                "lambda_bs": args.lambda_bs,
                "bs_pool_alpha": args.bs_pool_alpha,
                "cross_attention_layers": args.cross_attention_layers,
                "use_seq_smi_branch": args.use_seq_smi_branch,
                "seq_smi_fusion_stage": "concatenation_before_fc01",
                "seq_smi_fusion": args.seq_smi_fusion,
                "seq_smi_beta": args.seq_smi_beta,
                "seq_smi_fusion_effective": "concatenation",
                "seq_smi_beta_effective": None,
                "seq_smi_metadata_dir": args.seq_smi_metadata_dir,
                "max_seq_len": args.max_seq_len,
                "max_smi_len": args.max_smi_len,
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

        if float(metrics["loss"]) < best_val_loss:
            best_epoch = epoch
            best_metrics = dict(metrics)
            best_val_loss = float(metrics["loss"])
            torch.save(model.state_dict(), best_ckpt_path)
            _save_checkpoint_meta(
                best_metrics_path,
                best_epoch,
                "Val_loss",
                best_metrics,
            )

        if epoch % args.log_every == 0 or epoch == 1:
            if args.use_bs_task:
                print(
                    f"{epoch:>6} {train_info['train_total_loss']:>10.4f} "
                    f"{train_info['train_dta_loss']:>10.4f} {train_info['train_rank_loss']:>10.4f} "
                    f"{train_info['train_bs_loss']:>9.4f} "
                    f"{metrics['loss']:>9.4f} "
                    f"{metrics['r']:>10.4f} {metrics['rmse']:>7.4f} "
                    f"{metrics['mae']:>7.4f} {metrics['ci']:>7.4f} {metrics['bs_f1']:>7.4f}"
                )
                print(
                    f"{'':>6} {'':>10} {'':>10} {'':>10} {'':>9} {'':>9} "
                    f"{'':>10} {'':>7} {'':>7} {'':>7} "
                    f"BS: bce={metrics['bs_bce']:.4f}, mcc={metrics['bs_mcc']:.4f}, "
                    f"f1={metrics['bs_f1']:.4f}, pre={metrics['bs_precision']:.4f}, "
                    f"rec={metrics['bs_recall']:.4f}, pr_auc={metrics['bs_pr_auc']:.4f}, "
                    f"roc_auc={metrics['bs_roc_auc']:.4f}, pos={metrics['bs_pos_ratio']:.4f}"
                )
            else:
                print(
                    f"{epoch:>6} {train_info['train_total_loss']:>10.4f} "
                    f"{train_info['train_dta_loss']:>10.4f} {train_info['train_rank_loss']:>10.4f} "
                    f"{metrics['loss']:>9.4f} "
                    f"{metrics['r']:>10.4f} {metrics['rmse']:>7.4f} "
                    f"{metrics['mae']:>7.4f} {metrics['ci']:>7.4f}"
                )

    print(f"\nBest validation-loss model at epoch {best_epoch}")
    if best_metrics is not None:
        print(
            f"Best Val loss={best_metrics['loss']:.4f}, r={best_metrics['r']:.4f}, "
            f"rmse={best_metrics['rmse']:.4f}, mae={best_metrics['mae']:.4f}, "
            f"ci={best_metrics['ci']:.4f}, sd={best_metrics['sd']:.4f}, "
            f"auc={best_metrics['auc']:.4f}, "
            f"bs_mcc={best_metrics.get('bs_mcc', 0.0):.4f}, "
            f"bs_precision={best_metrics.get('bs_precision', 0.0):.4f}, "
            f"bs_recall={best_metrics.get('bs_recall', 0.0):.4f}, "
            f"bs_f1={best_metrics.get('bs_f1', 0.0):.4f}, "
            f"bs_pr_auc={best_metrics.get('bs_pr_auc', 0.0):.4f}, "
            f"bs_roc_auc={best_metrics.get('bs_roc_auc', 0.0):.4f}, "
            f"bs_pos_ratio={best_metrics.get('bs_pos_ratio', 0.0):.4f}, "
            f"bs_bce={best_metrics.get('bs_bce', 0.0):.4f}"
        )

    def _report_test_metrics(tag, checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

        print(f"\n===== Test2016 ({tag}) =====")
        m16 = evaluate(
            model, test16_loader, device,
            criterion=criterion,
            use_bs_task=args.use_bs_task, scaler=scaler,
            dta_auc_threshold=args.dta_auc_threshold,
        )
        for k, v in m16.items():
            print(f"  {k}: {v:.4f}")

        if test13_loader is not None:
            print(f"\n===== Test2013 ({tag}) =====")
            m13 = evaluate(
                model, test13_loader, device,
                criterion=criterion,
                use_bs_task=args.use_bs_task, scaler=scaler,
                dta_auc_threshold=args.dta_auc_threshold,
            )
            for k, v in m13.items():
                print(f"  {k}: {v:.4f}")

        if test_bdb2020_loader is not None:
            print(f"\n===== Test_bdb2020 ({tag}) =====")
            mbdb = evaluate(
                model, test_bdb2020_loader, device,
                criterion=criterion,
                use_bs_task=args.use_bs_task, scaler=scaler,
                dta_auc_threshold=args.dta_auc_threshold,
            )
            for k, v in mbdb.items():
                print(f"  {k}: {v:.4f}")

    if best_metrics is not None:
        _report_test_metrics("best_val_loss", best_ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    data_root = os.path.expanduser("~/baibai/HG/data/gp")
    parser.add_argument("--train_dir", type=str, default=os.path.join(data_root, "train"))
    parser.add_argument("--val_dir", type=str, default=os.path.join(data_root, "val"))
    parser.add_argument("--test2016_dir", type=str, default=os.path.join(data_root, "test2016"))
    parser.add_argument("--test2013_dir", type=str, default=os.path.join(data_root, "test2013"))
    parser.add_argument("--test_bdb2020_dir", type=str, default=os.path.join(data_root, "test_bdb2020"))
    parser.add_argument("--save_dir", type=str, default=os.path.expanduser("~/baibai/HG/checkpoints"))
    seq_smi_group = parser.add_mutually_exclusive_group()
    seq_smi_group.add_argument(
        "--use_seq_smi_branch", dest="use_seq_smi_branch", action="store_true",
        help="Use the protein-sequence and ligand-SMILES branch.",
    )
    seq_smi_group.add_argument(
        "--no_seq_smi_branch", dest="use_seq_smi_branch", action="store_false",
        help="Disable the protein-sequence and ligand-SMILES branch.",
    )
    parser.set_defaults(use_seq_smi_branch=True)
    parser.add_argument("--seq_smi_metadata_dir", type=str,
                        default=os.path.expanduser("~/baibai/HG/data/splits_csv_seq"),
                        help="Directory containing train/val/test metadata CSVs with sequence and SMILES.")
    parser.add_argument("--seq_smi_beta", type=float, default=0.03,
                        help="Legacy run-configuration value retained in checkpoint metadata.")
    parser.add_argument("--seq_smi_fusion", type=str, default="weighted",
                        choices=["residual", "weighted"],
                        help="Legacy run-configuration value. The implemented fusion is concatenation before fc01.")
    parser.add_argument("--max_seq_len", type=int, default=1300,
                        help="Max protein sequence length for the sequence/SMILES branch.")
    parser.add_argument("--max_smi_len", type=int, default=120,
                        help="Max SMILES length for the sequence/SMILES branch.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dta_loss", type=str, default="smooth_l1",
                        choices=["mse", "smooth_l1"],
                        help="DTA regression loss. smooth_l1 is more robust to noisy/outlier affinities.")
    parser.add_argument("--smooth_l1_beta", type=float, default=0.5,
                        help="Beta parameter for SmoothL1Loss when --dta_loss smooth_l1.")
    parser.add_argument("--rank_loss_weight", type=float, default=0.0,
                        help="Weight for optional batch-wise pairwise DTA ranking loss. 0 disables it.")
    parser.add_argument("--rank_margin", type=float, default=0.1,
                        help="Margin for pairwise DTA ranking loss.")
    parser.add_argument("--rank_min_label_diff", type=float, default=0.0,
                        help="Only rank sample pairs with true affinity difference above this value.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader worker processes. Set 0 to disable multiprocessing.")
    parser.add_argument("--log_grad_every", type=int, default=10,
                        help="Print gradient norms every N epochs. Use 0 to disable.")
    parser.add_argument("--amp", action="store_true",
                        help="Enable mixed precision training on CUDA. Default is off.")
    parser.add_argument("--use_bs_task", action="store_true",
                        help="Enable BS loss/metrics. By default, run DTA-only.")
    parser.add_argument("--lambda_bs", type=float, default=0.3,
                        help="Weight of the BS auxiliary loss.")
    parser.add_argument("--bs_pool_alpha", type=float, default=0.3,
                        help="Weight of the BS-guided residue pooling path.")
    parser.add_argument(
        "--cross_attention_layers",
        choices=["all", "third_only"],
        default="third_only",
        help="Use bidirectional cross-attention in all layers or only layer 3.",
    )
    parser.add_argument("--bs_pos_weight", type=float, default=None,
                        help="Positive weight for BS BCE loss. Default: auto-compute from the training split.")
    parser.add_argument("--r_f1_r_tol", type=float, default=0.001,
                        help="For r+F1 checkpoint selection: if Pearson r difference is within this tolerance, prefer higher BS-F1.")
    parser.add_argument("--rmse_f1_rmse_tol", type=float, default=0.01,
                        help="For RMSE+F1 checkpoint selection: if RMSE difference is within this tolerance, prefer higher BS-F1.")
    parser.add_argument("--dta_auc_threshold", type=float, default=7.0,
                        help="Threshold for DTA AUC after binarizing affinity (default: pK >= 7.0 as positive).")
    args = parser.parse_args()

    main(args)
