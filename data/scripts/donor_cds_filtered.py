import argparse

import os
import random
from Bio import SeqIO

# Species configurations for donor CDS
SPECIES_CONFIG = {
    "Legionella": {
        "raw_dir": "./data/Legionella/raw",
        "processed_dir": "./data/Legionella/processed",
    },
    "E.coli": {
        "raw_dir": "./data/E.coli/raw",
        "processed_dir": "./data/E.coli/processed",
    },
    "Galdieria": {
        "raw_dir": "./data/Galdieria sulphuraria/raw",
        "processed_dir": "./data/Galdieria sulphuraria/processed",
    },
}


def get_donor_paths(species: str, distance: str):
    """Get species and distance-specific paths."""
    config = SPECIES_CONFIG.get(species)
    if not config:
        raise ValueError(f"Unknown species: {species}. Available: {list(SPECIES_CONFIG.keys())}")
    
    raw_file = os.path.join(config["raw_dir"], f"{distance}_cds_from_genomic.fna")
    output_dir = os.path.join(config["processed_dir"], distance)
    
    return {
        "raw_file": raw_file,
        "output_filtered": os.path.join(output_dir, "donor", "foreign_filtered_cds.fasta"),
        "output_train": os.path.join(output_dir, "donor", "foreign_train.fasta"),
        "output_test": os.path.join(output_dir, "donor", "foreign_test.fasta"),
        "output_ids": os.path.join(output_dir, "donor", "foreign_filtered_ids.txt"),
    }

MIN_CDS_LENGTH = 150
N_EVAL_THRESHOLD = 0.05
VALID_NUCLEOTIDES = {"A", "T", "G", "C", "a", "t", "g", "c"}

TRAIN_TEST_RATIO = 3  # 3:1 split
RANDOM_SEED = 42



mobile_keywords = [
    "transposase", "insertion sequence", "IS element", "insertion element",
    "mobile element", "integrase", "recombinase", "resolvase",
    "excisionase", "invertase", "tyrosine recombinase", "serine recombinase",
    "phage", "prophage", "phage integrase", "phage tail", "tail protein",
    "capsid", "portal protein", "terminase", "lysin", "holin", "lysis",
    "head protein", "baseplate",
    "plasmid", "conjugation", "conjugal", "tra gene", "trb gene",
    "mobA", "mobB", "mobC", "relaxase", "type IV secretion", "T4SS", "Pilus",
    "genomic island", "island", "integrative", "ICE", "IME", "cargo gene",
    "att site", "attachment site", "acquired", "horizontal transfer",
    "HGT", "mobile region", "MGI", "CRISPR", "Cas"
]


def ensure_dirs(paths):
    for p in paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)


def split_train_test(filtered_records, output_train, output_test):
    total_count = len(filtered_records)
    print(f"Total number of core CDS: {total_count}")

    random.seed(RANDOM_SEED)
    random.shuffle(filtered_records)

    train_count = int(total_count * TRAIN_TEST_RATIO / (TRAIN_TEST_RATIO + 1))
    test_count = total_count - train_count

    train_records = filtered_records[:train_count]
    test_records = filtered_records[train_count:]

    SeqIO.write(train_records, output_train, "fasta")
    SeqIO.write(test_records, output_test, "fasta")

    print(f"Train(3/4): {len(train_records)} CDS -> {output_train}")
    print(f"Test(1/4): {len(test_records)} CDS -> {output_test}")






def parse_args():
    parser = argparse.ArgumentParser(description="Filter donor CDS and generate HGT-inserted host test set.")
    parser.add_argument("--species", choices=list(SPECIES_CONFIG.keys()), default="Legionella",
                        help="Species to process (default: Legionella)")
    parser.add_argument("--distance", choices=["near", "moderate", "distant"], default="near",
                        help="Donor evolutionary distance (selects raw CDS file and output subfolder).")
    return parser.parse_args()


def main():
    args = parse_args()
    species = args.species
    distance = args.distance
    
    print(f"{'='*60}")
    print(f"Processing Donor CDS for: {species} ({distance} distance)")
    print(f"{'='*60}")
    
    # Get species and distance-specific paths
    paths = get_donor_paths(species, distance)
    
    cds_file = paths["raw_file"]
    if not os.path.exists(cds_file):
        raise FileNotFoundError(f"CDS file for distance '{distance}' not found: {cds_file}")

    # Ensure output directories exist
    ensure_dirs([
        paths["output_filtered"], paths["output_train"], paths["output_test"], 
        paths["output_ids"]
    ])

    try:
        all_records = list(SeqIO.parse(cds_file, "fasta"))
        print(f"{len(all_records)} total CDS loaded from {cds_file}")

        filtered_by_length = [r for r in all_records if len(r.seq) >= MIN_CDS_LENGTH]
        print(f"{len(filtered_by_length)} CDS remain after length filtering (≥{MIN_CDS_LENGTH} bp)")

        filtered_by_seq_validity = []
        for record in filtered_by_length:
            seq = record.seq
            length = len(seq)
            if any(ch not in VALID_NUCLEOTIDES for ch in seq):
                continue
            n_ratio = seq.upper().count("N") / length if length > 0 else 0.0
            if n_ratio > N_EVAL_THRESHOLD:
                continue
            filtered_by_seq_validity.append(record)
        print(f"{len(filtered_by_seq_validity)} CDS remain after sequence validity filtering (N ratio ≤{N_EVAL_THRESHOLD*100}%)")

        filtered_by_mobile = []
        mobile_count = 0
        for record in filtered_by_seq_validity:
            description = record.description.lower()
            if any(keyword.lower() in description for keyword in mobile_keywords):
                mobile_count += 1
            else:
                filtered_by_mobile.append(record)
        print(f"{len(filtered_by_mobile)} CDS remain after removing {mobile_count} mobile element-related CDS")

        final_filtered_records = filtered_by_mobile
        final_filtered_ids = [record.id for record in final_filtered_records]

        SeqIO.write(final_filtered_records, paths["output_filtered"], "fasta")
        with open(paths["output_ids"], "w", encoding="utf-8") as f:
            f.write("\n".join(final_filtered_ids))

        split_train_test(final_filtered_records, paths["output_train"], paths["output_test"])

        print(f"\n{'='*60}")
        print(f"Donor CDS processing complete for {species} ({distance})")
        print(f"{'='*60}")

    except Exception as e:
        print(f"Error: {str(e)}")
        raise


if __name__ == "__main__":
    main()
