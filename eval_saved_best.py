import argparse
import csv
import importlib
import importlib.util
import inspect
import json
import math
import os
from itertools import combinations

import dgl
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, Dataset

from biedgeDataset import MyHeteroDataSet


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
        "val": "val.csv",
        "test2016": "test_casf2016.csv",
        "test2013": "test_casf2013.csv",
        "test_bdb2020": "test_bdb2020.csv",
    }
    return os.path.join(metadata_dir, filenames[split_name])


class PDBBindDataset(Dataset):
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
                    self.samples.append((g, float(lbl.item()), seq, smi, float(has_modal)))
                else:
                    self.samples.append((g, float(lbl.item())))
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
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


def get_bs_labels(batched_g, label_threshold=5.0, allow_ca_fallback=False):
    if "bs_label" in batched_g.nodes["residue"].data:
        return batched_g.nodes["residue"].data["bs_label"].to(batched_g.device)

    if not allow_ca_fallback:
        raise KeyError(
            "Missing precomputed residue bs_label in graph data. "
            "Rebuild the dataset with stored all-atom bs_label, or pass "
            "--allow_ca_fallback to opt into CA-distance fallback explicitly."
        )

    # fallback for old data without stored bs_label
    n_res = batched_g.num_nodes("residue")
    bs_label = torch.zeros(n_res, device=batched_g.device)
    src, _ = batched_g.edges(etype="r_to_l")
    if src.numel() == 0:
        return bs_label
    dist = batched_g.edges["r_to_l"].data["dist"].squeeze(-1)
    close_src = src[dist < label_threshold]
    if close_src.numel() > 0:
        bs_label[close_src.unique()] = 1.0
    return bs_label


def pearson_r(y_true, y_pred):
    r, _ = stats.pearsonr(y_true, y_pred)
    return float(r)


def rmse(y_true, y_pred):
    return float(math.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def concordance_index(y_true, y_pred):
    concordant = 0
    discordant = 0
    tied = 0
    n = len(y_true)
    for i, j in combinations(range(n), 2):
        diff_true = y_true[i] - y_true[j]
        diff_pred = y_pred[i] - y_pred[j]
        if diff_true == 0:
            continue
        if diff_true * diff_pred > 0:
            concordant += 1
        elif diff_true * diff_pred < 0:
            discordant += 1
        else:
            tied += 0.5
    total = concordant + discordant + tied
    return float((concordant + 0.5 * tied) / total if total > 0 else 0.5)


def dta_sd(y_true, y_pred):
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
        "pearson_r": r,  # backward compatibility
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

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos > 0 and n_neg > 0:
        ranks = stats.rankdata(y_prob)
        sum_pos_ranks = float(ranks[y_true == 1].sum())
        roc_auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    else:
        roc_auc = float("nan")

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


@torch.no_grad()
def evaluate(model, loader, device, bs_label_threshold=5.0, allow_ca_fallback=False,
             label_standardize=False, label_mean=0.0, label_std=1.0, dta_auc_threshold=7.0,
             evaluate_bs=False):
    model.eval()
    all_pred = []
    all_true = []
    all_bs_prob = []
    all_bs_true = []
    total_bs_bce = 0.0
    total_bs_n = 0

    for batch in loader:
        if len(batch) == 2:
            batched_g, labels = batch
            seq_tokens = smi_tokens = seq_smi_mask = None
        else:
            batched_g, labels, seq_tokens, smi_tokens, seq_smi_mask = batch
            seq_tokens = seq_tokens.to(device, non_blocking=True)
            smi_tokens = smi_tokens.to(device, non_blocking=True)
            seq_smi_mask = seq_smi_mask.to(device, non_blocking=True)
        batched_g = batched_g.to(device)
        feat = get_feat(batched_g)
        bs_labels = None
        if evaluate_bs:
            bs_labels = get_bs_labels(
                batched_g,
                label_threshold=bs_label_threshold,
                allow_ca_fallback=allow_ca_fallback,
            )
        dta_pred, bs_logits = model(
            batched_g,
            feat,
            seq_tokens=seq_tokens,
            smi_tokens=smi_tokens,
            seq_smi_mask=seq_smi_mask,
        )

        pred_t = dta_pred.squeeze(-1)
        if label_standardize:
            pred_t = pred_t * label_std + label_mean
        pred = pred_t.detach().cpu().numpy()
        all_pred.extend(pred.tolist())
        all_true.extend(labels.numpy().tolist())

        if evaluate_bs and bs_logits is not None:
            bs_prob = torch.sigmoid(bs_logits)
            all_bs_prob.extend(bs_prob.detach().cpu().numpy().tolist())
            all_bs_true.extend(bs_labels.detach().cpu().numpy().tolist())

            bs_bce = F.binary_cross_entropy_with_logits(bs_logits, bs_labels, reduction="mean")
            total_bs_bce += bs_bce.item() * bs_labels.numel()
            total_bs_n += bs_labels.numel()

    metrics = compute_metrics(all_true, all_pred, dta_auc_threshold=dta_auc_threshold)
    if all_bs_prob:
        metrics.update(compute_bs_metrics(all_bs_true, all_bs_prob))
        metrics["bs_bce"] = total_bs_bce / max(total_bs_n, 1)
    return metrics


def print_metrics(title, metrics):
    print(f"\n===== {title} =====")
    order = [
        "r",
        "rmse",
        "mae",
        "ci",
        "sd",
        "auc",
        "bs_mcc",
        "bs_precision",
        "bs_recall",
        "bs_f1",
        "bs_pr_auc",
        "bs_roc_auc",
        "bs_pos_ratio",
        "bs_bce",
    ]
    for k in order:
        if k in metrics:
            print(f"  {k}: {metrics[k]:.4f}")


def load_meta_json(save_dir, meta_name):
    if not meta_name:
        return None, None
    meta_path = os.path.join(save_dir, meta_name)
    if not os.path.exists(meta_path):
        return None, None
    with open(meta_path, "r", encoding="utf-8") as f:
        return meta_path, json.load(f)


def companion_meta_name(ckpt_name, requested_meta_name=""):
    """Return the checkpoint's matching training metadata filename when present."""
    if requested_meta_name:
        return requested_meta_name
    ckpt_stem, _ = os.path.splitext(os.path.basename(ckpt_name))
    if ckpt_stem.endswith("_best_model"):
        return f"{ckpt_stem}_metrics.json"
    return "best_metrics_v2.json"


def resolve_artifact_dir(save_dir, ckpt_name, run_name=None):
    """
    Prefer the new layout:
      <save_dir>/<run_name>/<files>
    or (auto by ckpt stem):
      <save_dir>/<ckpt_stem>/<files>
    Fallback to old flat layout:
      <save_dir>/<files>
    """
    save_dir = os.path.abspath(save_dir)
    ckpt_file = os.path.basename(ckpt_name)
    ckpt_stem, _ = os.path.splitext(ckpt_file)

    candidate_dirs = []
    if run_name:
        candidate_dirs.append(os.path.join(save_dir, run_name))
    if ckpt_stem:
        if ckpt_stem.endswith("_best_model"):
            run_dir_name = ckpt_stem[:-len("_best_model")]
            candidate_dirs.append(os.path.join(save_dir, run_dir_name))
        candidate_dirs.append(os.path.join(save_dir, ckpt_stem))

    # First pass: must contain the checkpoint file.
    for cdir in candidate_dirs:
        if os.path.isfile(os.path.join(cdir, ckpt_file)):
            return cdir

    # Second pass: allow existing dir even if ckpt file name may differ.
    for cdir in candidate_dirs:
        if os.path.isdir(cdir):
            return cdir

    return save_dir


def _build_model_from_module(module_name, device, args=None):
    mod = importlib.import_module(module_name)
    model_class = getattr(mod, "BiGVRDTA", None)
    if model_class is None:
        raise ImportError(
            f"Module {module_name!r} does not define the BiGVRDTA model class."
        )
    kwargs = {
        "in_feat_ligand": 108,
        "in_feat_residue": 128,
        "ligand_edge_dim": 23,
        "residue_edge_dim": 429,
    }
    if args is not None:
        kwargs.update(
            {
                "bs_pool_alpha": getattr(args, "bs_pool_alpha", 0.3),
                "cross_attention_layers": getattr(args, "cross_attention_layers", "third_only"),
                "use_max_mean_residue_pool": getattr(args, "use_max_mean_residue_pool", False),
                "disable_bs_head": getattr(args, "disable_bs_head", False),
                "use_seq_smi_branch": getattr(args, "use_seq_smi_branch", True),
                "seq_smi_beta": getattr(args, "seq_smi_beta", 0.03),
                "seq_smi_fusion": getattr(args, "seq_smi_fusion", "weighted"),
                "disable_protein_sequence": getattr(args, "disable_protein_sequence", False),
                "disable_ligand_smiles": getattr(args, "disable_ligand_smiles", False),
                "disable_layer1_cross_attn": getattr(args, "disable_layer1_cross_attn", False),
                "cross_interaction_mode": getattr(args, "cross_interaction_mode", ""),
                "bounded_distance_bias": getattr(args, "bounded_distance_bias", False),
                "distance_bias_scale_init": getattr(args, "distance_bias_scale_init", 0.5),
                "distance_bias_scale_max": getattr(args, "distance_bias_scale_max", 1.0),
                "distance_prior_attention": getattr(args, "distance_prior_attention", False),
                "distance_prior_tau": getattr(args, "distance_prior_tau", 5.0),
                "distance_prior_scale_init": getattr(args, "distance_prior_scale_init", 0.5),
                "distance_prior_scale_max": getattr(args, "distance_prior_scale_max", 1.0),
                "joint_gate": getattr(args, "joint_gate", False),
                "external_residual": getattr(args, "external_residual", False),
                "learnable_residual_alpha": getattr(args, "learnable_residual_alpha", False),
                "modality_weighted_concat": getattr(args, "modality_weighted_concat", False),
            }
        )
    supported = inspect.signature(model_class.__init__).parameters
    kwargs = {name: value for name, value in kwargs.items() if name in supported}
    model = model_class(**kwargs).to(device)
    return model, mod.__file__


def _infer_cross_mode_from_name(text):
    text = (text or "").lower()
    if "l1cross_global23" in text:
        return "l1cross_global23"
    if "bridge2_third_distance" in text:
        return "bridge2_third_distance"
    if "second_distance_third_bridge" in text:
        return "second_distance_third_bridge"
    if "global23_distance" in text:
        return "global23_distance"
    if "third_distance" in text:
        return "third_distance"
    if "distance_bias" in text:
        return "distance_bias"
    if "global23" in text:
        return "global23"
    return "baseline"


def _infer_bool_from_name(text, token):
    return token.lower() in (text or "").lower()


def _apply_inferred_model_args(args):
    name_blob = " ".join([str(args.ckpt_name or ""), str(args.run_name or "")]).lower()
    if args.seq_smi_fusion == "residual" and "seqfusiongraph_cross_residual" in name_blob:
        args.seq_smi_fusion = "graph_cross_residual"
    elif args.seq_smi_fusion == "residual" and "seqfusiongraph_anchored_residual" in name_blob:
        args.seq_smi_fusion = "graph_anchored_residual"
    elif args.seq_smi_fusion == "residual" and "seqfusiongated_additive" in name_blob:
        args.seq_smi_fusion = "gated_additive"
    elif args.seq_smi_fusion == "residual" and "seqfusiongated" in name_blob:
        args.seq_smi_fusion = "gated"
    if not getattr(args, "cross_interaction_mode", None):
        args.cross_interaction_mode = _infer_cross_mode_from_name(name_blob)
    if not getattr(args, "disable_layer1_cross_attn", False):
        args.disable_layer1_cross_attn = _infer_bool_from_name(name_blob, "nol1cross")
    if not getattr(args, "bounded_distance_bias", False):
        args.bounded_distance_bias = _infer_bool_from_name(name_blob, "dbscale") or \
            _infer_bool_from_name(name_blob, "dbwd")
    if not getattr(args, "distance_prior_attention", False):
        args.distance_prior_attention = _infer_bool_from_name(name_blob, "dprior")
    if not getattr(args, "joint_gate", False):
        args.joint_gate = _infer_bool_from_name(name_blob, "jointgate")
    if not getattr(args, "external_residual", False):
        args.external_residual = _infer_bool_from_name(name_blob, "extres")
    if not getattr(args, "learnable_residual_alpha", False):
        args.learnable_residual_alpha = _infer_bool_from_name(name_blob, "learnalpha")
    if not getattr(args, "modality_weighted_concat", False):
        args.modality_weighted_concat = _infer_bool_from_name(name_blob, "mwconcat")
    return args


def _unwrap_state_dict(obj):
    if isinstance(obj, dict):
        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            return obj["model_state_dict"]
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"]
    return obj


def _strip_prefix_if_all(state_dict, prefix):
    keys = list(state_dict.keys())
    if not keys:
        return state_dict
    if all(k.startswith(prefix) for k in keys):
        out = {}
        for k, v in state_dict.items():
            out[k[len(prefix):]] = v
        return out
    return state_dict


def _normalize_state_dict(state_dict):
    # Common wrappers from DataParallel/Lightning/custom saver
    state_dict = _strip_prefix_if_all(state_dict, "module.")
    state_dict = _strip_prefix_if_all(state_dict, "model.")
    return state_dict


def _module_available(module_name):
    return importlib.util.find_spec(module_name) is not None


def _dedupe_candidates(candidates):
    out = []
    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        out.append(c)
    return out


def _infer_candidate_order(state_dict):
    # Heuristic by checkpoint signature:
    # - model_2: fc01.in_features = 864, usually no ligand_edge_proj keys
    # - model  : fc01.in_features = 1120, has ligand_edge_proj/residue_edge_proj keys
    fc01_in = None
    if "fc01.weight" in state_dict and len(state_dict["fc01.weight"].shape) == 2:
        fc01_in = int(state_dict["fc01.weight"].shape[1])
    has_edge_proj = any(k.startswith("ligand_edge_proj.") for k in state_dict.keys())

    if fc01_in == 1120 or has_edge_proj:
        preferred = ["model", "model_2"]
    elif fc01_in == 864 and not has_edge_proj:
        preferred = ["model_2", "model"]
    else:
        preferred = ["model", "model_2"]

    # User usually keeps the active architecture in `model.py`, so keep it
    # first when no strong evidence points otherwise.
    if preferred[0] == "model_2" and _module_available("model"):
        preferred = ["model", "model_2"]

    return _dedupe_candidates([m for m in preferred if _module_available(m)])


def _auto_pick_model_module(state_dict, device, args=None):
    candidates = _infer_candidate_order(state_dict)
    if not candidates:
        candidates = ["model", "model_2"]
    errors = {}
    for cand in candidates:
        try:
            model, _ = _build_model_from_module(cand, device, args)
            model.load_state_dict(state_dict, strict=True)
            return cand, candidates, None
        except Exception as e:
            errors[cand] = str(e)
    return None, candidates, errors


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    args = _apply_inferred_model_args(args)
    print(
        "Inferred model args: "
        f"cross_interaction_mode={args.cross_interaction_mode}, "
        f"disable_layer1_cross_attn={args.disable_layer1_cross_attn}, "
        f"bounded_distance_bias={args.bounded_distance_bias}, "
        f"distance_prior_attention={args.distance_prior_attention}, "
        f"joint_gate={args.joint_gate}, "
        f"external_residual={args.external_residual}, "
        f"learnable_residual_alpha={args.learnable_residual_alpha}, "
        f"modality_weighted_concat={args.modality_weighted_concat}"
    )

    artifact_dir = resolve_artifact_dir(args.save_dir, args.ckpt_name, args.run_name)
    ckpt_path = os.path.join(artifact_dir, args.ckpt_name)
    if not os.path.exists(ckpt_path):
        legacy_ckpt_path = os.path.join(os.path.abspath(args.save_dir), args.ckpt_name)
        if os.path.exists(legacy_ckpt_path):
            artifact_dir = os.path.abspath(args.save_dir)
            ckpt_path = legacy_ckpt_path
    print(f"Resolved artifact dir: {artifact_dir}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    try:
        raw_obj = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        raw_obj = torch.load(ckpt_path, map_location=device)
    state_dict = _normalize_state_dict(_unwrap_state_dict(raw_obj))
    if "fc01.weight" in state_dict and len(state_dict["fc01.weight"].shape) == 2:
        print(f"Checkpoint fc01.in_features = {int(state_dict['fc01.weight'].shape[1])}")

    model_module = args.model_module
    if model_module == "auto":
        picked, candidates, errors = _auto_pick_model_module(state_dict, device, args)
        print(f"Auto candidates order: {candidates}")
        if picked is None:
            err_lines = []
            for cand in candidates:
                err_lines.append(f"[{cand}]")
                err_lines.append(errors.get(cand, "N/A"))
                err_lines.append("")
            raise RuntimeError(
                "Auto model-module detection failed.\n"
                f"Tried modules: {candidates}\n\n"
                + "\n".join(err_lines)
        )
        model_module = picked
    model, mod_file = _build_model_from_module(model_module, device, args)
    print(f"Using model module: {model_module} ({mod_file})")

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        ckpt_fc01_in = None
        if "fc01.weight" in state_dict and len(state_dict["fc01.weight"].shape) == 2:
            ckpt_fc01_in = int(state_dict["fc01.weight"].shape[1])
        model_fc01_in = None
        if hasattr(model, "fc01") and hasattr(model.fc01, "in_features"):
            model_fc01_in = int(model.fc01.in_features)
        raise RuntimeError(
            "Checkpoint and model architecture do not match.\n"
            f"checkpoint fc01.in_features = {ckpt_fc01_in}\n"
            f"current   fc01.in_features = {model_fc01_in}\n"
            f"details:\n{e}"
        ) from e
    print(f"Loaded checkpoint: {ckpt_path}")

    meta_name = companion_meta_name(args.ckpt_name, args.meta_name)
    meta_path, meta = load_meta_json(artifact_dir, meta_name)
    label_standardize = bool(args.label_standardize)
    label_mean = float(args.label_mean)
    label_std = float(args.label_std)
    if meta is not None:
        print(f"Loaded meta: {meta_path}")
        if "best_epoch" in meta:
            print(f"  best_epoch: {meta['best_epoch']}")
        if "monitor_name" in meta:
            print(f"  monitor_name: {meta['monitor_name']}")
        if "best_monitor_metrics" in meta:
            bm = meta["best_monitor_metrics"]
            print("  saved best monitor metrics:")
            for k in ["pearson_r", "rmse", "mae", "ci", "bs_f1", "bs_bce"]:
                if k in bm:
                    print(f"    {k}: {bm[k]:.4f}")
        if args.use_meta_label_stats:
            if "label_standardize" in meta:
                label_standardize = bool(meta.get("label_standardize", False))
            if "label_mean" in meta:
                label_mean = float(meta.get("label_mean", 0.0))
            if "label_std" in meta:
                label_std = float(meta.get("label_std", 1.0))
    else:
        print(f"Meta json not found: {os.path.join(artifact_dir, args.meta_name)}")

    if label_standardize and label_std <= 0:
        raise ValueError(f"Invalid label_std={label_std}. It must be > 0 when label standardization is enabled.")
    print(
        "DTA label de-normalization: "
        f"enabled={label_standardize}, mean={label_mean:.6f}, std={label_std:.6f}"
    )

    # val (optional)
    if args.val_dir and os.path.isdir(args.val_dir):
        val_set = PDBBindDataset(
            args.val_dir,
            metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "val"),
            use_seq_smi=args.use_seq_smi_branch,
            max_seq_len=args.max_seq_len,
            max_smi_len=args.max_smi_len,
        )
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0
        )
        m_val = evaluate(
            model,
            val_loader,
            device,
            bs_label_threshold=args.bs_label_threshold,
            allow_ca_fallback=args.allow_ca_fallback,
            label_standardize=label_standardize,
            label_mean=label_mean,
            label_std=label_std,
            dta_auc_threshold=args.dta_auc_threshold,
            evaluate_bs=args.evaluate_bs,
        )
        print_metrics("Val (Re-eval)", m_val)

    # test2016
    test16_set = PDBBindDataset(
        args.test2016_dir,
        metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "test2016"),
        use_seq_smi=args.use_seq_smi_branch,
        max_seq_len=args.max_seq_len,
        max_smi_len=args.max_smi_len,
    )
    test16_loader = DataLoader(
        test16_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0
    )
    m16 = evaluate(
        model,
        test16_loader,
        device,
        bs_label_threshold=args.bs_label_threshold,
        allow_ca_fallback=args.allow_ca_fallback,
        label_standardize=label_standardize,
        label_mean=label_mean,
        label_std=label_std,
        dta_auc_threshold=args.dta_auc_threshold,
        evaluate_bs=args.evaluate_bs,
    )
    print_metrics("Test2016", m16)

    # test2013 (optional)
    if args.test2013_dir and os.path.isdir(args.test2013_dir):
        test13_set = PDBBindDataset(
            args.test2013_dir,
            metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "test2013"),
            use_seq_smi=args.use_seq_smi_branch,
            max_seq_len=args.max_seq_len,
            max_smi_len=args.max_smi_len,
        )
        test13_loader = DataLoader(
            test13_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0
        )
        m13 = evaluate(
            model,
            test13_loader,
            device,
            bs_label_threshold=args.bs_label_threshold,
            allow_ca_fallback=args.allow_ca_fallback,
            label_standardize=label_standardize,
            label_mean=label_mean,
            label_std=label_std,
            dta_auc_threshold=args.dta_auc_threshold,
            evaluate_bs=args.evaluate_bs,
        )
        print_metrics("Test2013", m13)

    # test_bdb2020 (optional)
    if args.test_bdb2020_dir and os.path.isdir(args.test_bdb2020_dir):
        test_bdb2020_set = PDBBindDataset(
            args.test_bdb2020_dir,
            metadata_csv=split_metadata_path(args.seq_smi_metadata_dir, "test_bdb2020"),
            use_seq_smi=args.use_seq_smi_branch,
            max_seq_len=args.max_seq_len,
            max_smi_len=args.max_smi_len,
        )
        test_bdb2020_loader = DataLoader(
            test_bdb2020_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0
        )
        mbdb = evaluate(
            model,
            test_bdb2020_loader,
            device,
            bs_label_threshold=args.bs_label_threshold,
            allow_ca_fallback=args.allow_ca_fallback,
            label_standardize=label_standardize,
            label_mean=label_mean,
            label_std=label_std,
            dta_auc_threshold=args.dta_auc_threshold,
            evaluate_bs=args.evaluate_bs,
        )
        print_metrics("Test_bdb2020", mbdb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved best checkpoint without retraining.")
    _base = os.path.expanduser("~/baibai/HG/data/gp")
    parser.add_argument("--val_dir", type=str, default=os.path.join(_base, "val"))
    parser.add_argument("--test2016_dir", type=str, default=os.path.join(_base, "test2016"))
    parser.add_argument("--test2013_dir", type=str, default=os.path.join(_base, "test2013"))
    parser.add_argument("--test_bdb2020_dir", type=str, default=os.path.join(_base, "test_bdb2020"))
    parser.add_argument("--save_dir", type=str, default=os.path.expanduser("~/baibai/HG/checkpoints"))
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional run folder under --save_dir for new checkpoint layout. "
             "If omitted, auto-infer from --ckpt_name stem.",
    )
    parser.add_argument("--ckpt_name", type=str, default="best_model_v2.pt")
    parser.add_argument("--meta_name", type=str, default="",
                        help="Checkpoint metadata JSON. By default, use the JSON saved beside the checkpoint.")
    parser.add_argument("--model_module", type=str, default="model", choices=["auto", "model"])
    parser.add_argument("--batch_size", type=int, default=32)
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
                        help="Directory containing split metadata CSVs with sequence and SMILES.")
    parser.add_argument("--seq_smi_beta", type=float, default=0.03,
                        help="Legacy run-configuration value retained for compatibility.")
    parser.add_argument("--seq_smi_fusion", type=str, default="weighted",
                        choices=["residual", "weighted"],
                        help="Legacy run-configuration value. The implemented fusion is concatenation before fc01.")
    parser.add_argument("--bs_pool_alpha", type=float, default=0.3,
                        help="Weight of the BS-weighted residue pooling path.")
    parser.add_argument(
        "--cross_attention_layers",
        choices=["all", "third_only"],
        default="third_only",
        help="Use bidirectional cross-attention in all layers or only layer 3.",
    )
    parser.add_argument(
        "--use_max_mean_residue_pool",
        action="store_true",
        help="Use fixed residue readout: 0.7 * max pooling + 0.3 * mean pooling.",
    )
    parser.add_argument(
        "--disable_bs_head",
        action="store_true",
        help="Disable bs_head forward computation; requires --use_max_mean_residue_pool.",
    )
    parser.add_argument("--disable_protein_sequence", action="store_true",
                        help="Evaluate modality ablation with protein-sequence features replaced by zeros.")
    parser.add_argument("--disable_ligand_smiles", action="store_true",
                        help="Evaluate modality ablation with ligand-SMILES features replaced by zeros.")
    parser.add_argument("--disable_layer1_cross_attn", action="store_true",
                        help="Disable only the first ligand-residue cross-attention layer.")
    parser.add_argument(
        "--cross_interaction_mode",
        type=str,
        default="",
        choices=["", "baseline", "global23", "l1cross_global23", "distance_bias", "global23_distance",
                 "third_distance", "bridge2_third_distance", "second_distance_third_bridge"],
        help="Cross-interaction layout. If omitted, infer from checkpoint/run name.",
    )
    parser.add_argument("--bounded_distance_bias", action="store_true",
                        help="Enable bounded distance-bias scaling for distance-aware checkpoints.")
    parser.add_argument("--distance_bias_scale_init", type=float, default=0.5)
    parser.add_argument("--distance_bias_scale_max", type=float, default=1.0)
    parser.add_argument("--distance_prior_attention", action="store_true",
                        help="Enable the weak distance-prior attention term for distance-aware checkpoints.")
    parser.add_argument("--distance_prior_tau", type=float, default=5.0)
    parser.add_argument("--distance_prior_scale_init", type=float, default=0.5)
    parser.add_argument("--distance_prior_scale_max", type=float, default=1.0)
    parser.add_argument("--joint_gate", action="store_true",
                        help="Compute gates from concatenated internal and external messages.")
    parser.add_argument("--external_residual", action="store_true",
                        help="Use residual fusion instead of convex gate fusion.")
    parser.add_argument("--learnable_residual_alpha", action="store_true",
                        help="Enable learnable residual scaling.")
    parser.add_argument("--modality_weighted_concat", action="store_true",
                        help="Use modality-weighted concat for graph/sequence fusion.")
    parser.add_argument("--max_seq_len", type=int, default=1300)
    parser.add_argument("--max_smi_len", type=int, default=120)
    parser.add_argument("--label_standardize", action="store_true",
                        help="Enable DTA prediction de-normalization: y = y_norm * std + mean.")
    parser.add_argument("--label_mean", type=float, default=0.0,
                        help="Mean used for DTA label z-score normalization.")
    parser.add_argument("--label_std", type=float, default=1.0,
                        help="Std used for DTA label z-score normalization.")
    parser.add_argument("--use_meta_label_stats", action="store_true",
                        help="Read label_standardize/mean/std from --meta_name when available.")
    parser.add_argument("--bs_label_threshold", type=float, default=5.0,
                        help="Fallback CA-distance threshold (A), only used when --allow_ca_fallback is enabled.")
    parser.add_argument("--allow_ca_fallback", action="store_true",
                        help="Allow CA-distance fallback when graphs do not contain precomputed bs_label.")
    parser.add_argument("--evaluate_bs", action="store_true",
                        help="Also compute BS metrics. By default, evaluate DTA metrics only.")
    parser.add_argument("--dta_auc_threshold", type=float, default=7.0,
                        help="Threshold for DTA AUC after binarizing affinity (default: pK >= 7.0 as positive).")
    args = parser.parse_args()
    main(args)
