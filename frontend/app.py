"""
Flask web application for HGT-Detector.

Provides a web interface for:
- Uploading FASTA files for analysis
- Running HGT predictions using the trained distance-aware HMM
- Visualizing results with PCA scatter plots, heatmaps, and bar charts
"""

import io
import os
import sys
from pathlib import Path

import numpy as np
from flask import Flask, render_template, jsonify, request
from Bio import SeqIO
import pickle

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from features import FeaturePipeline

app = Flask(__name__)

# Configuration
app.config['ENV'] = 'production'
app.config['DEBUG'] = True
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB max

# Model path
MODEL_PATH = ROOT / "results" / "hmm_model.pkl"

# Cache
_model_cache = None
_pca_cache = {}


def load_model():
    """Load the trained model (cached)."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")
    
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
    
    hmm = saved["model"]
    pipeline = saved["pipeline"]
    genomic_gc = saved.get("genomic_gc", 0.5)
    is_distance_aware = saved.get("distance_aware", False)
    
    _model_cache = (hmm, pipeline, genomic_gc, is_distance_aware)
    return _model_cache


def load_pca_reference(pipeline):
    """Load reference data for PCA visualization."""
    cache_key = "default_pca"
    if cache_key in _pca_cache:
        return _pca_cache[cache_key]
    
    # Use Legionella/moderate as default reference
    host_path = ROOT / "data" / "Legionella" / "processed" / "host" / "host_core_train.fasta"
    donor_path = ROOT / "data" / "Legionella" / "processed" / "moderate" / "donor" / "foreign_train.fasta"
    
    host_points = []
    donor_points = []
    max_points = 200  # Limit for performance
    
    try:
        if host_path.exists():
            host_records = list(SeqIO.parse(str(host_path), "fasta"))[:max_points]
            host_seqs = [str(r.seq) for r in host_records]
            host_headers = [r.description for r in host_records]
            if host_seqs:
                host_pca, _ = pipeline.transform(host_seqs, host_headers)
                host_points = [{"x": float(p[0]), "y": float(p[1])} for p in host_pca]
        
        if donor_path.exists():
            donor_records = list(SeqIO.parse(str(donor_path), "fasta"))[:max_points]
            donor_seqs = [str(r.seq) for r in donor_records]
            donor_headers = [r.description for r in donor_records]
            if donor_seqs:
                donor_pca, _ = pipeline.transform(donor_seqs, donor_headers)
                donor_points = [{"x": float(p[0]), "y": float(p[1])} for p in donor_pca]
        
        _pca_cache[cache_key] = (host_points, donor_points)
        return host_points, donor_points
    
    except Exception as e:
        print(f"Warning: Could not load PCA reference: {e}")
        return [], []


def parse_fasta_text(text: str):
    """Parse FASTA text to records."""
    handle = io.StringIO(text)
    records = list(SeqIO.parse(handle, "fasta"))
    if not records:
        raise ValueError("No valid FASTA records found.")
    return records


def run_prediction(fasta_text: str, foreign_threshold: float = 0.5):
    """
    Run HGT prediction on FASTA sequences.
    
    Args:
        fasta_text: Input FASTA content
        foreign_threshold: Threshold for classifying as foreign
    
    Returns:
        dict: Prediction results with visualizations
    """
    hmm, pipeline, genomic_gc, is_distance_aware = load_model()
    records = parse_fasta_text(fasta_text)
    
    seqs = [str(r.seq) for r in records]
    headers = [r.description for r in records]
    
    # Transform features through PCA pipeline
    pca_feats, ctx_feats = pipeline.transform(seqs, headers)
    
    # Create observations
    observations = [(pca_feats[i], ctx_feats[i]) for i in range(len(pca_feats))]
    
    # Get predictions with auto distance selection
    posteriors, best_distances = hmm.posterior(observations, distance='auto')
    path = hmm.viterbi(observations, distance='moderate')
    
    # Extract probabilities
    prob_host = posteriors[:, 0]
    prob_foreign = posteriors[:, 1]
    foreign_flags = prob_foreign >= foreign_threshold
    
    # Count predictions
    total_genes = len(records)
    foreign_count = int(np.sum(foreign_flags))
    host_count = total_genes - foreign_count
    
    # PCA coordinates for visualization (first 2 components)
    if pca_feats.shape[1] >= 2:
        xys = pca_feats[:, :2]
    else:
        xys = np.hstack([pca_feats, np.zeros((len(pca_feats), 2 - pca_feats.shape[1]))])
    
    # Load reference points
    host_ref, donor_ref = load_pca_reference(pipeline)
    
    # Separate input points by prediction
    input_host_points = [{"x": float(xys[i, 0]), "y": float(xys[i, 1])} 
                         for i in range(len(records)) if not foreign_flags[i]]
    input_foreign_points = [{"x": float(xys[i, 0]), "y": float(xys[i, 1])} 
                            for i in range(len(records)) if foreign_flags[i]]
    
    # Prepare visualization data
    pca_data = {
        "host": host_ref,
        "donor": donor_ref,
        "inputHost": input_host_points,
        "inputForeign": input_foreign_points,
    }
    
    bar_data = [{"gene": records[i].id, "prob": float(prob_foreign[i])} 
                for i in range(len(records))]
    heatmap_data = prob_foreign.tolist()
    
    # Candidate foreign genes list with best distance
    candidates = sorted([
        {
            "GeneID": records[i].id, 
            "Prob_Foreign": float(prob_foreign[i]),
            "BestDistance": best_distances[i] if isinstance(best_distances, list) else best_distances
        }
        for i in range(len(records)) if foreign_flags[i]
    ], key=lambda x: x["Prob_Foreign"], reverse=True)
    
    # Count by distance
    dist_counts = {}
    for c in candidates:
        d = c.get("BestDistance", "unknown")
        dist_counts[d] = dist_counts.get(d, 0) + 1
    
    result = {
        "totalGenes": total_genes,
        "foreignCount": foreign_count,
        "hostCount": host_count,
        "foreignPercent": round(100 * foreign_count / total_genes, 1) if total_genes > 0 else 0,
        "hostPercent": round(100 * host_count / total_genes, 1) if total_genes > 0 else 0,
        "distanceCounts": dist_counts,
        "pcaData": pca_data,
        "heatmapData": heatmap_data,
        "barData": bar_data,
        "candidates": candidates,
        "details": [
            {
                "GeneID": records[i].id,
                "State": int(path[i]),
                "Prob_Host": float(prob_host[i]),
                "Prob_Foreign": float(prob_foreign[i]),
                "ForeignFlag": int(foreign_flags[i]),
                "BestDistance": best_distances[i] if isinstance(best_distances, list) else best_distances,
            }
            for i in range(len(records))
        ],
    }
    
    return result


@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')


@app.route('/api/v1/predict', methods=['POST'])
def predict_api():
    """API endpoint for HGT prediction."""
    try:
        foreign_threshold = float(request.form.get("foreign_threshold", 0.5))
        
        fasta_text = ""
        if "file" in request.files and request.files["file"].filename:
            fasta_text = request.files["file"].read().decode("utf-8", errors="ignore")
        elif request.form.get("fasta"):
            fasta_text = request.form.get("fasta")
        else:
            return jsonify({"error": "No FASTA provided"}), 400
        
        result = run_prediction(fasta_text, foreign_threshold=foreign_threshold)
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == '__main__':
    print("Starting HGT-Detector Server...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(port=5000)
