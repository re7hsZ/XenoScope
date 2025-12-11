#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
benchmark.py - Evaluation and visualization for HGT detection.

Generates:
1. Confusion matrix (2-class: Host vs Foreign)
2. ROC curve with AUC
3. Posterior probability heatmap
4. Top foreign candidates bar plot

Usage:
    python src/benchmark.py \\
        --predictions results/predictions.tsv \\
        --truth data/Legionella/processed/distant/hgt_truth.tsv \\
        --output results/benchmark
"""

import argparse
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from Bio import SeqIO
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False


# State definitions for 2-state model
STATE_ORDER = [0, 1]
STATE_LABELS = {0: "Host", 1: "Foreign"}


def ensure_dir(path: str) -> None:
    """Create output directory if needed."""
    os.makedirs(path, exist_ok=True)


def load_predictions(path: str) -> pd.DataFrame:
    """Load and validate predictions file."""
    df = pd.read_csv(path, sep="\t")
    
    # Handle both 2-state and legacy 3-state formats
    required = ["GeneID", "State"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Predictions file missing columns: {missing}")
    
    # Normalize column names
    if "Prob_Foreign" not in df.columns and "Prob_Ameliorated" in df.columns:
        # Legacy 3-state format: combine Ameliorated + Foreign
        df["Prob_Foreign"] = df["Prob_Ameliorated"] + df.get("Prob_Foreign", 0)
    
    if "Prob_Host" not in df.columns:
        raise ValueError("Predictions must have Prob_Host column")
    
    if "Prob_Foreign" not in df.columns:
        # Calculate from Prob_Host
        df["Prob_Foreign"] = 1 - df["Prob_Host"]
    
    # Convert state to binary (0=Host, 1=Foreign)
    # If legacy 3-state: map 1,2 -> 1 (foreign)
    # Determine state (Host/Foreign)
    if "ForeignFlag" in df.columns:
        # Use explicit flag from prediction (respects user threshold)
        df["State"] = df["ForeignFlag"]
    else:
        # Fallback for legacy files: map non-zero states to 1
        df["State"] = df["State"].apply(lambda x: 0 if x == 0 else 1)
    
    return df


def attach_truth(df: pd.DataFrame, truth_path: Optional[str] = None) -> pd.DataFrame:
    """Attach ground truth labels."""
    df = df.copy()
    
    if truth_path is not None:
        truth = pd.read_csv(truth_path, sep="\t")
        if "GeneID" not in truth.columns:
            raise ValueError("Truth file must have GeneID column")
        
        # Find truth column
        candidates = []
        for col in truth.columns:
            name = col.lower()
            if name in ("truestate", "true_state", "label", "state"):
                candidates.append(col)
        
        if not candidates:
            raise ValueError("Truth file must have a label column")
        
        col = candidates[0]
        truth = truth[["GeneID", col]].rename(columns={col: "TrueState"})
        
        # Convert to binary
        truth["TrueState"] = truth["TrueState"].apply(lambda x: 0 if x == 0 else 1)
        
        df = df.merge(truth, on="GeneID", how="left")
        return df
    
    # Check for existing truth column
    for col in df.columns:
        if col.lower() in ("truestate", "true_state"):
            df = df.rename(columns={col: "TrueState"})
            df["TrueState"] = df["TrueState"].apply(lambda x: 0 if x == 0 else 1)
            break
    
    return df


def gene_order_from_fasta(fasta_path: str) -> Sequence[str]:
    """Get gene order from FASTA file."""
    if not BIOPYTHON_AVAILABLE:
        return []
    
    ids = []
    with open(fasta_path) as handle:
        for record in SeqIO.parse(handle, "fasta"):
            ids.append(record.id)
    return ids


def order_dataframe(df: pd.DataFrame, fasta_path: Optional[str]) -> pd.DataFrame:
    """Sort dataframe by FASTA order if provided."""
    df = df.copy()
    
    if fasta_path is None or not os.path.exists(fasta_path):
        return df.reset_index(drop=True)
    
    fasta_ids = gene_order_from_fasta(fasta_path)
    if not fasta_ids:
        return df.reset_index(drop=True)
    
    cat = pd.Categorical(df["GeneID"], categories=fasta_ids, ordered=True)
    df["_order"] = cat
    df = df.sort_values("_order").drop(columns=["_order"])
    return df.reset_index(drop=True)


def plot_confusion(df: pd.DataFrame, out_path: str) -> None:
    """Plot 2x2 confusion matrix."""
    if "TrueState" not in df.columns:
        print("No TrueState column; skipping confusion matrix.")
        return
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not installed; skipping confusion matrix.")
        return
    
    y_true = df["TrueState"].values
    y_pred = df["State"].values
    
    cm = confusion_matrix(y_true, y_pred, labels=STATE_ORDER)
    
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    
    ax.set_xticks(range(len(STATE_ORDER)))
    ax.set_yticks(range(len(STATE_ORDER)))
    ax.set_xticklabels([STATE_LABELS[s] for s in STATE_ORDER])
    ax.set_yticklabels([STATE_LABELS[s] for s in STATE_ORDER])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Host vs Foreign)")
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", 
                    fontsize=12, color="white" if cm[i, j] > cm.max()/2 else "black")
    
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    
    # Save classification report
    report = classification_report(y_true, y_pred, labels=STATE_ORDER,
                                    target_names=[STATE_LABELS[s] for s in STATE_ORDER])
    report_path = os.path.splitext(out_path)[0] + "_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    
    print(f"Saved confusion matrix to {out_path}")
    print(f"Saved classification report to {report_path}")


def plot_roc(df: pd.DataFrame, out_path: str) -> None:
    """Plot ROC curve for foreign detection."""
    if "TrueState" not in df.columns:
        print("No TrueState column; skipping ROC curve.")
        return
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not installed; skipping ROC curve.")
        return
    
    y_true = df["TrueState"].values
    scores = df["Prob_Foreign"].values
    
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Foreign Gene Detection)")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved ROC curve to {out_path}")


def plot_posterior_heatmap(df: pd.DataFrame, out_path: str) -> None:
    """Plot posterior probability along genome."""
    probs = df["Prob_Foreign"].values
    
    fig, ax = plt.subplots(figsize=(10, 3))
    
    # Create heatmap-style plot
    im = ax.imshow(probs.reshape(1, -1), aspect="auto", cmap="RdYlBu_r",
                   vmin=0, vmax=1, interpolation="nearest")
    
    ax.set_yticks([])
    ax.set_xlabel("Gene Index")
    ax.set_title("P(Foreign) Along Genome")
    
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(Foreign)")
    
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved heatmap to {out_path}")


def plot_top_foreign_barplot(df: pd.DataFrame, out_path: str, top_k: int = 20) -> None:
    """Plot top foreign gene candidates."""
    df_sorted = df.sort_values("Prob_Foreign", ascending=False).head(top_k)
    
    if df_sorted.empty:
        print("No data for barplot.")
        return
    
    fig_width = max(8, len(df_sorted) * 0.5)
    fig, ax = plt.subplots(figsize=(fig_width, 4))
    
    x = np.arange(len(df_sorted))
    values = df_sorted["Prob_Foreign"].values
    
    # Color by threshold
    colors = ['#e74c3c' if v >= 0.5 else '#3498db' for v in values]
    ax.bar(x, values, color=colors)
    
    # Format gene IDs
    def shorten_id(gid):
        gid = str(gid)
        if len(gid) > 20:
            return gid[:17] + "..."
        return gid
    
    labels = [shorten_id(g) for g in df_sorted["GeneID"]]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("P(Foreign)")
    ax.set_title(f"Top {len(df_sorted)} Foreign Gene Candidates")
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='Threshold')
    ax.set_ylim([0, 1])
    
    fig.subplots_adjust(bottom=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved barplot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HGT predictions.")
    parser.add_argument("--predictions", "-p", required=True,
                        help="Predictions TSV file")
    parser.add_argument("--output", "-o", required=True,
                        help="Output directory for plots")
    parser.add_argument("--fasta", "-f", default=None,
                        help="FASTA file for gene ordering")
    parser.add_argument("--truth", "-t", default=None,
                        help="Truth labels TSV file")
    parser.add_argument("--top_k", "-k", type=int, default=20,
                        help="Number of top candidates in barplot")
    
    args = parser.parse_args()
    
    ensure_dir(args.output)
    
    # Load predictions
    df = load_predictions(args.predictions)
    
    # Attach truth labels
    df = attach_truth(df, args.truth)
    
    # Sort by genome order
    df = order_dataframe(df, args.fasta)
    
    # Generate plots
    plot_confusion(df, os.path.join(args.output, "confusion_matrix.png"))
    plot_roc(df, os.path.join(args.output, "roc_curve.png"))
    plot_posterior_heatmap(df, os.path.join(args.output, "heatmap.png"))
    plot_top_foreign_barplot(df, os.path.join(args.output, "barplot.png"), top_k=args.top_k)
    
    # Print summary
    if "TrueState" in df.columns:
        n_true_foreign = (df["TrueState"] == 1).sum()
        n_pred_foreign = (df["State"] == 1).sum()
        print(f"\nSummary:")
        print(f"  True foreign: {n_true_foreign}")
        print(f"  Predicted foreign: {n_pred_foreign}")


if __name__ == "__main__":
    main()
