"""
Generate proper HGT test set with complete foreign genes.

Creates a mixed test set:
- Host genes from host_core_test_empty.fasta (labeled as TrueState=0)
- Complete foreign genes from donor (labeled as TrueState=1)

Supports all species: Legionella, E.coli, Galdieria
"""

import os
import random
import argparse
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

RANDOM_SEED = 42

# Species configurations
SPECIES_CONFIG = {
    "Legionella": {
        "host_test": "./data/Legionella/processed/host/host_core_test_empty.fasta",
        "output_template": "./data/Legionella/processed/{distance}",
    },
    "E.coli": {
        "host_test": "./data/E.coli/processed/host/host_core_test_empty.fasta",
        "output_template": "./data/E.coli/processed/{distance}",
    },
    "Galdieria": {
        "host_test": "./data/Galdieria sulphuraria/processed/host/host_core_test_empty.fasta",
        "output_template": "./data/Galdieria sulphuraria/processed/{distance}",
    },
}


def create_proper_hgt_test(species="Legionella", distance="distant", foreign_ratio=0.7):
    """
    Create test set by mixing host and foreign genes.
    
    Args:
        species: Species name (Legionella, E.coli, Galdieria)
        distance: Evolutionary distance (near, moderate, distant)
        foreign_ratio: Ratio of foreign genes in test set
    """
    config = SPECIES_CONFIG.get(species)
    if not config:
        raise ValueError(f"Unknown species: {species}")
    
    host_test_file = config["host_test"]
    base_dir = config["output_template"].format(distance=distance)
    
    foreign_test_file = os.path.join(base_dir, "donor", "foreign_test.fasta")
    output_hgt = os.path.join(base_dir, "host_test_with_hgt.fasta")
    output_truth = os.path.join(base_dir, "hgt_truth.tsv")
    
    print(f"{'='*60}")
    print(f"Generating HGT Test Set")
    print(f"Species: {species}")
    print(f"Distance: {distance}")
    print(f"{'='*60}")
    
    random.seed(RANDOM_SEED)
    
    # Check files exist
    if not os.path.exists(host_test_file):
        print(f"Error: Host test file not found: {host_test_file}")
        print(f"Run: python data/scripts/host_cds_filtered.py --species {species}")
        return
    
    if not os.path.exists(foreign_test_file):
        print(f"Error: Foreign test file not found: {foreign_test_file}")
        print(f"Run: python data/scripts/donor_cds_filtered.py --species {species} --distance {distance}")
        return
    
    # Load host test genes
    host_records = list(SeqIO.parse(host_test_file, "fasta"))
    print(f"Loaded {len(host_records)} host test genes")
    
    # Load foreign genes
    foreign_records = list(SeqIO.parse(foreign_test_file, "fasta"))
    print(f"Loaded {len(foreign_records)} foreign test genes")
    
    # Calculate how many foreign genes to include
    n_host = len(host_records)
    n_foreign = int(n_host * foreign_ratio / (1 - foreign_ratio))
    n_foreign = min(n_foreign, len(foreign_records))
    
    # Sample foreign genes
    foreign_sample = random.sample(foreign_records, n_foreign)
    print(f"Selected {n_foreign} foreign genes for test mix")
    
    # Create output records
    output_records = []
    truth_labels = []
    
    # Add host genes (TrueState=0)
    for rec in host_records:
        output_records.append(rec)
        truth_labels.append((rec.id, 0))
    
    # Add complete foreign genes (TrueState=1)
    for rec in foreign_sample:
        new_rec = SeqRecord(
            rec.seq,
            id=f"{rec.id}_hgt_foreign",
            description=f"{rec.description} [hgt=yes] [origin=foreign]"
        )
        output_records.append(new_rec)
        truth_labels.append((new_rec.id, 1))
    
    # Shuffle to mix host and foreign
    combined = list(zip(output_records, truth_labels))
    random.shuffle(combined)
    output_records, truth_labels = zip(*combined)
    
    # Ensure output directory exists
    os.makedirs(base_dir, exist_ok=True)
    
    # Write output FASTA
    SeqIO.write(output_records, output_hgt, "fasta")
    print(f"Wrote {len(output_records)} records to {output_hgt}")
    
    # Write truth labels
    with open(output_truth, "w") as f:
        f.write("GeneID\tTrueState\n")
        for gene_id, state in truth_labels:
            f.write(f"{gene_id}\t{state}\n")
    print(f"Wrote truth labels to {output_truth}")
    
    # Print statistics
    n_host_final = sum(1 for _, s in truth_labels if s == 0)
    n_foreign_final = sum(1 for _, s in truth_labels if s == 1)
    print(f"\nTest set composition:")
    print(f"  Host genes: {n_host_final} ({100*n_host_final/len(truth_labels):.1f}%)")
    print(f"  Foreign genes: {n_foreign_final} ({100*n_foreign_final/len(truth_labels):.1f}%)")


def process_all_distances(species="Legionella", foreign_ratio=0.7):
    """Process all distances for a species."""
    for distance in ["near", "moderate", "distant"]:
        try:
            create_proper_hgt_test(species, distance, foreign_ratio)
        except Exception as e:
            print(f"Error processing {distance}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate HGT test sets")
    parser.add_argument("--species", default="Legionella", 
                        choices=["Legionella", "E.coli", "Galdieria"],
                        help="Species to process")
    parser.add_argument("--distance", default=None, 
                        choices=["near", "moderate", "distant", "all"],
                        help="Distance to process (default: all)")
    parser.add_argument("--foreign_ratio", type=float, default=0.7,
                        help="Ratio of foreign genes in test set")
    
    args = parser.parse_args()
    
    if args.distance is None or args.distance == "all":
        process_all_distances(args.species, args.foreign_ratio)
    else:
        create_proper_hgt_test(args.species, args.distance, args.foreign_ratio)
