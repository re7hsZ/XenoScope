"""
Main pipeline for HGT Detection with Distance-Aware HMM.

This module provides:
- train-combined: Train unified distance-aware HMM on all species
- predict: Predict HGT genes with auto distance selection


The unified model uses:
- Shared Host emission parameters across all distances
- Distance-specific Foreign emission parameters (near/moderate/distant)
- Auto-selection of best-matching distance during prediction
"""

import argparse
import os
import numpy as np
import pickle
from Bio import SeqIO

from features import FeaturePipeline, DISTANCE_LABELS, SPECIES_LABELS
from hmm import DistanceAwareHMM


def load_sequences(fasta_file):
    """Load sequences from FASTA file."""
    sequences = []
    for record in SeqIO.parse(fasta_file, "fasta"):
        sequences.append((record.description, str(record.seq)))
    return sequences


def load_mobile_element_ids(mobile_file):
    """Load mobile element gene IDs to filter from host training data."""
    mobile_ids = set()
    if os.path.exists(mobile_file):
        with open(mobile_file, 'r') as f:
            for line in f:
                if line.startswith('CDS_ID'):
                    continue
                parts = line.strip().split('\t')
                if parts:
                    mobile_ids.add(parts[0])
    return mobile_ids


def train_combined_model(output_model, n_pca=10, context_weight=1.0, 
                         foreign_prior_floor=0.3, temperature=1.0, cov_scale=1.0):
    """
    Train a unified distance-aware HMM using data from all species.
    
    The model has:
    - Shared Host emission parameters
    - Distance-specific Foreign emission parameters
    
    Args:
        output_model: Path to save trained model
        n_pca: Number of PCA components (default: 10)
        context_weight: Weight for context features (default: 1.0)
        foreign_prior_floor: Minimum prior for foreign state (default: 0.3)
        temperature: Temperature for posterior calibration (default: 1.0)
        cov_scale: Covariance inflation factor (default: 1.0)
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Species configurations
    SPECIES_CONFIG = {
        "Legionella": {
            "host_file": os.path.join(project_root, "data/Legionella/processed/host/host_core_train.fasta"),
            "mobile_file": os.path.join(project_root, "data/Legionella/processed/host/mobile_element_sites.txt"),
            "foreign_dir": os.path.join(project_root, "data/Legionella/processed"),
        },
        "E.coli": {
            "host_file": os.path.join(project_root, "data/E.coli/processed/host/host_core_train.fasta"),
            "mobile_file": os.path.join(project_root, "data/E.coli/processed/host/mobile_element_sites.txt"),
            "foreign_dir": os.path.join(project_root, "data/E.coli/processed"),
        },
        "Galdieria": {
            "host_file": os.path.join(project_root, "data/Galdieria sulphuraria/processed/host/host_core_train.fasta"),
            "mobile_file": os.path.join(project_root, "data/Galdieria sulphuraria/processed/host/mobile_element_sites.txt"),
            "foreign_dir": os.path.join(project_root, "data/Galdieria sulphuraria/processed"),
        },
    }
    
    print("=" * 60)
    print("Training Distance-Aware HMM")
    print(f"Species: {', '.join(SPECIES_LABELS)}")
    print(f"Distances: {', '.join(DISTANCE_LABELS)}")
    print(f"PCA components: {n_pca}")
    print("=" * 60)
    
    # Collect all sequences for PCA fitting
    all_host_seqs = []
    all_host_headers = []
    # Foreign data organized by distance
    foreign_seqs_by_dist = {d: [] for d in DISTANCE_LABELS}
    foreign_headers_by_dist = {d: [] for d in DISTANCE_LABELS}
    species_genomic_gcs = {}
    
    for species in SPECIES_LABELS:
        config = SPECIES_CONFIG.get(species)
        if not config:
            print(f"\nWarning: No config for species '{species}', skipping")
            continue
        
        host_file = config["host_file"]
        mobile_file = config["mobile_file"]
        
        if not os.path.exists(host_file):
            print(f"\nWarning: Host file not found for {species}: {host_file}")
            continue
        
        print(f"\n{'='*40}")
        print(f"Processing species: {species}")
        print(f"{'='*40}")
        
        # Load mobile element IDs
        mobile_ids = load_mobile_element_ids(mobile_file)
        print(f"  Loaded {len(mobile_ids)} mobile element IDs")
        
        # Load and filter host data
        print(f"  Loading host sequences...")
        host_data_raw = load_sequences(host_file)
        host_data = [(h, s) for h, s in host_data_raw if h.split()[0] not in mobile_ids]
        print(f"  Retained {len(host_data)} pure host sequences")
        
        # Calculate species-specific genomic GC
        host_seqs = [s for _, s in host_data]
        if host_seqs:
            host_gcs = [(s.count('G') + s.count('C'))/len(s) for s in host_seqs]
            genomic_gc = sum(host_gcs) / len(host_gcs)
        else:
            genomic_gc = 0.5
        species_genomic_gcs[species] = genomic_gc
        print(f"  Genomic GC: {genomic_gc:.4f}")
        
        # Add host sequences
        for header, seq in host_data:
            all_host_seqs.append(seq)
            all_host_headers.append(header)
        
        # Load foreign data for each distance
        for distance in DISTANCE_LABELS:
            foreign_file = os.path.join(config["foreign_dir"], distance, "donor", "foreign_train.fasta")
            if not os.path.exists(foreign_file):
                print(f"  Warning: {distance} donor not found")
                continue
            foreign_data = load_sequences(foreign_file)
            for header, seq in foreign_data:
                foreign_seqs_by_dist[distance].append(seq)
                foreign_headers_by_dist[distance].append(header)
            print(f"  Loaded {len(foreign_data)} {distance} foreign sequences")
    
    # Check data
    total_foreign = sum(len(v) for v in foreign_seqs_by_dist.values())
    if not all_host_seqs or total_foreign == 0:
        raise ValueError("No training data found. Run data processing scripts first.")
    
    print(f"\n{'='*60}")
    print(f"Total training data:")
    print(f"  Host samples: {len(all_host_seqs)}")
    for dist in DISTANCE_LABELS:
        print(f"  {dist} foreign: {len(foreign_seqs_by_dist[dist])}")
    print(f"{'='*60}")
    
    # Fit PCA on all sequences
    print("\nFitting PCA on all sequences...")
    all_seqs = all_host_seqs.copy()
    all_headers = all_host_headers.copy()
    for dist in DISTANCE_LABELS:
        all_seqs.extend(foreign_seqs_by_dist[dist])
        all_headers.extend(foreign_headers_by_dist[dist])
    
    pipeline = FeaturePipeline(n_pca_components=n_pca)
    pipeline.fit(all_seqs, all_headers)
    
    # Transform host features
    print("Transforming host features...")
    host_pca, host_ctx = pipeline.transform(all_host_seqs, all_host_headers)
    
    # Transform foreign features by distance
    print("Transforming foreign features by distance...")
    foreign_pca_by_dist = {}
    foreign_ctx_by_dist = {}
    for dist in DISTANCE_LABELS:
        if foreign_seqs_by_dist[dist]:
            pca, ctx = pipeline.transform(
                foreign_seqs_by_dist[dist], 
                foreign_headers_by_dist[dist]
            )
            foreign_pca_by_dist[dist] = pca
            foreign_ctx_by_dist[dist] = ctx
            print(f"  {dist}: {pca.shape[0]} samples")
    
    print(f"\nFeature dimensions:")
    print(f"  Host PCA: {host_pca.shape}")
    
    # Initialize and train distance-aware HMM
    print("\nInitializing Distance-Aware HMM...")
    hmm = DistanceAwareHMM(n_states=2, temperature=temperature, cov_scale=cov_scale)
    hmm.context_weight = context_weight
    hmm.train_supervised(
        host_pca, host_ctx,
        foreign_pca_by_dist, foreign_ctx_by_dist
    )
    hmm.set_priors(len(host_pca), total_foreign, foreign_prior_floor=foreign_prior_floor)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_model), exist_ok=True)
    
    # Save model
    print(f"\nSaving model to {output_model}...")
    avg_genomic_gc = sum(species_genomic_gcs.values()) / len(species_genomic_gcs)
    
    with open(output_model, 'wb') as f:
        pickle.dump({
            'model': hmm,
            'pipeline': pipeline,
            'genomic_gc': avg_genomic_gc,
            'species_genomic_gcs': species_genomic_gcs,
            'n_pca': n_pca,
            'temperature': temperature,
            'cov_scale': cov_scale,
            'n_states': 2,
            'distance_aware': True,
        }, f)
    
    print("Done!")
    print("=" * 60)


def predict(input_file, model_file, output_file, foreign_threshold=0.5):
    """
    Predict HGT genes using trained distance-aware model.
    
    The model automatically selects the best-matching distance for each gene.
    
    Args:
        input_file: Path to input FASTA file
        model_file: Path to trained model
        output_file: Path to save predictions
        foreign_threshold: Threshold for foreign classification (default: 0.5)
    """
    print(f"Loading model from {model_file}...")
    with open(model_file, 'rb') as f:
        saved_data = pickle.load(f)
        hmm = saved_data['model']
        pipeline = saved_data['pipeline']
        genomic_gc = saved_data.get('genomic_gc', 0.5)
        is_distance_aware = saved_data.get('distance_aware', False)
    
    print(f"Loading input sequences from {input_file}...")
    records = list(SeqIO.parse(input_file, "fasta"))
    seqs = [str(r.seq) for r in records]
    headers = [r.description for r in records]
    ids = [r.id for r in records]
    
    print(f"Loaded {len(records)} sequences")
    print(f"Distance-aware model: {is_distance_aware}")
    
    # Transform features
    print("Extracting and transforming features...")
    pca_feats, ctx_feats = pipeline.transform(seqs, headers)
    
    # Create observations
    observations = [(pca_feats[i], ctx_feats[i]) for i in range(len(pca_feats))]
    
    # Get predictions with auto distance selection
    print("Computing posterior probabilities (auto distance selection)...")
    posteriors, best_distances = hmm.posterior(observations, distance='auto')
    
    print("Running Viterbi decoding...")
    path = hmm.viterbi(observations, distance='moderate')
    
    # Save results
    print(f"Saving results to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        f.write("GeneID\tState\tProb_Host\tProb_Foreign\tForeignFlag\tBestDistance\n")
        for i, gene_id in enumerate(ids):
            state = path[i]
            prob_host = posteriors[i, 0]
            prob_foreign = posteriors[i, 1]
            foreign_flag = 1 if prob_foreign >= foreign_threshold else 0
            best_dist = best_distances[i] if isinstance(best_distances, list) else best_distances
            f.write(f"{gene_id}\t{state}\t{prob_host:.6g}\t{prob_foreign:.6g}\t{foreign_flag}\t{best_dist}\n")
    
    # Summary
    n_foreign = sum(1 for p in posteriors[:, 1] if p >= foreign_threshold)
    
    # Count by best distance
    dist_counts = {}
    for i, d in enumerate(best_distances):
        if posteriors[i, 1] >= foreign_threshold:
            dist_counts[d] = dist_counts.get(d, 0) + 1
    
    print(f"\nPrediction summary:")
    print(f"  Total genes: {len(records)}")
    print(f"  Predicted foreign: {n_foreign} ({100*n_foreign/len(records):.1f}%)")
    print(f"  Predicted host: {len(records) - n_foreign} ({100*(len(records)-n_foreign)/len(records):.1f}%)")
    if dist_counts:
        print(f"  Foreign by distance:")
        for d, c in sorted(dist_counts.items()):
            print(f"    {d}: {c}")
    print("Done!")




def main():
    parser = argparse.ArgumentParser(description="HGT Detection with Distance-Aware HMM")
    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Train combined model
    train_parser = subparsers.add_parser('train-combined', 
                                          help='Train unified distance-aware HMM')
    train_parser.add_argument('--output', required=True, help='Output model file (pickle)')
    train_parser.add_argument('--n_pca', type=int, default=10, 
                              help='Number of PCA components (default: 10)')
    train_parser.add_argument('--context_weight', type=float, default=1.0, 
                              help='Weight for context features (default: 1.0)')
    train_parser.add_argument('--foreign_prior_floor', type=float, default=0.3, 
                              help='Minimum prior for foreign state (default: 0.3)')
    train_parser.add_argument('--temperature', type=float, default=1.0, 
                              help='Temperature for calibration (default: 1.0)')
    train_parser.add_argument('--cov_scale', type=float, default=1.0, 
                              help='Covariance scale (default: 1.0)')

    # Predict
    predict_parser = subparsers.add_parser('predict', help='Predict HGT genes')
    predict_parser.add_argument('--input', required=True, help='Input FASTA file')
    predict_parser.add_argument('--model', required=True, help='Trained model file')
    predict_parser.add_argument('--output', required=True, help='Output TSV file')
    predict_parser.add_argument('--foreign_threshold', type=float, default=0.5, 
                                help='Threshold for foreign classification (default: 0.5)')


    args = parser.parse_args()

    if args.command == 'train-combined':
        train_combined_model(args.output, n_pca=args.n_pca, 
                            context_weight=args.context_weight,
                            foreign_prior_floor=args.foreign_prior_floor,
                            temperature=args.temperature, cov_scale=args.cov_scale)
    elif args.command == 'predict':
        predict(args.input, args.model, args.output, 
                foreign_threshold=args.foreign_threshold)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
