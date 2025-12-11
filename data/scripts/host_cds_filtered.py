from Bio import SeqIO
from collections import defaultdict, namedtuple
import re
import random
import os
import argparse

# Supported species configurations
SPECIES_CONFIG = {
    "Legionella": {
        "raw_host": "./data/Legionella/raw/host_cds_from_genomic.fna",
        "output_dir": "./data/Legionella/processed/host",
    },
    "E.coli": {
        "raw_host": "./data/E.coli/raw/host_cds_from_genomic.fna",
        "output_dir": "./data/E.coli/processed/host",
    },
    "Galdieria": {
        "raw_host": "./data/Galdieria sulphuraria/raw/host_cds_from_genomic.fna",
        "output_dir": "./data/Galdieria sulphuraria/processed/host",
    },
}

def get_species_paths(species: str):
    """Get species-specific paths."""
    config = SPECIES_CONFIG.get(species)
    if not config:
        raise ValueError(f"Unknown species: {species}. Available: {list(SPECIES_CONFIG.keys())}")
    
    output_dir = config["output_dir"]
    return {
        "cds_file": config["raw_host"],
        "output_core_cds": os.path.join(output_dir, "host_core_cds_sequences.fasta"),
        "output_core_ids": os.path.join(output_dir, "host_core_ids_clean.txt"),
        "mobile_sites": os.path.join(output_dir, "mobile_element_sites.txt"),
        "output_train": os.path.join(output_dir, "host_core_train.fasta"),
        "output_test": os.path.join(output_dir, "host_core_test_empty.fasta"),
        "output_foreign": os.path.join(output_dir, "host_foreign_genes.fasta"),  # NEW: for validation
    }

# Minimum CDS length (bp)
MIN_CDS_LENGTH = 150
# N base ratio threshold (>5% excluded)
N_EVAL_THRESHOLD = 0.05
# Mobile element neighborhood exclusion range (+/-5000 bp)
NEIGHBORHOOD_RANGE = 5000

# Keywords for mobile element filtering (matched entries excluded)
mobile_keywords = [
    # Transposons/retrotransposon related
    "transposase", "insertion sequence", "IS element", "insertion element",
    "mobile element", "integrase", "recombinase", "resolvase",
    "excisionase", "invertase", "tyrosine recombinase", "serine recombinase",
    # Phage/prophage related
    "phage", "prophage", "phage integrase", "phage tail", "tail protein",
    "capsid", "portal protein", "terminase", "lysin", "holin", "lysis",
    "head protein", "baseplate",
    # Plasmid/conjugation system related
    "plasmid", "conjugation", "conjugal", "tra gene", "trb gene",
    "mobA", "mobB", "mobC", "relaxase", "type IV secretion", "T4SS", "Pilus",
    # Resistance islands/genomic islands/mobile island structures
    "genomic island", "island", "integrative", "ICE", "IME", "cargo gene",
    "att site", "attachment site", "acquired", "horizontal transfer",
    "HGT", "mobile region", "MGI",
    # CRISPR/Cas related
    "CRISPR", "Cas"
]

VALID_NUCLEOTIDES = {"A", "T", "G", "C", "a", "t", "g", "c"}

# Train/test split parameters (3:1 ratio)
TRAIN_TEST_RATIO = 3
# Fixed seed for reproducibility
RANDOM_SEED = 42

# -------------------------------------------------------------------

# Stores CDS location information
CDS_Location = namedtuple("CDS_Location", ["id", "start", "end", "record"])

def extract_location_from_header(header):
    """
    Extract CDS location info from FASTA header ([location=xxx] field).
    Input: header string (e.g. "[location=654..2012]")
    Output: (start, end) integer tuple, returns (None, None) on failure
    """
    location_pattern = r"\[location=([^\]]+)\]"
    match = re.search(location_pattern, header)
    if not match:
        return None, None
    
    location_str = match.group(1).lower()

    if "complement" in location_str or "join" in location_str:
        num_match = re.search(r"(\d+)\.\.(\d+)", location_str)
    else:
        num_match = re.search(r"(\d+)\.\.(\d+)", location_str)
    
    if not num_match:
        return None, None
    
    start = int(num_match.group(1))
    end = int(num_match.group(2))
    return (start, end) if start <= end else (end, start)

def split_train_test(core_records, output_train, output_test):
    """
    Split into train and test sets at 3:1 ratio (no additional operations,
    both sets keep complete CDS).
    core_records: List of filtered core CDS sequences (SeqRecord objects)
    output_train: Path for training set output
    output_test: Path for test set output
    """
    total_count = len(core_records)
    print(f"Total number of core CDS: {total_count}")

    random.seed(RANDOM_SEED)
    random.shuffle(core_records)
    
    train_count = int(total_count * TRAIN_TEST_RATIO / (TRAIN_TEST_RATIO + 1))
    test_count = total_count - train_count
    
    train_records = core_records[:train_count]
    test_records = core_records[train_count:]

    SeqIO.write(train_records, output_train, "fasta")
    SeqIO.write(test_records, output_test, "fasta")

    print(f"Train(3/4): {len(train_records)} CDS -> {output_train}")
    print(f"Test(1/4): {len(test_records)} CDS -> {output_test}")

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Filter host CDS for HGT detection training.")
    parser.add_argument("--species", choices=list(SPECIES_CONFIG.keys()), default="Legionella",
                        help="Species to process (default: Legionella)")
    return parser.parse_args()


def main():
    args = parse_args()
    species = args.species
    
    print(f"{'='*60}")
    print(f"Processing Host CDS for: {species}")
    print(f"{'='*60}")
    
    # Get species-specific paths
    paths = get_species_paths(species)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(paths["output_core_cds"]), exist_ok=True)
    
    try:
        # 1. Read host CDS file and extract location info
        cds_file = paths["cds_file"]
        if not os.path.exists(cds_file):
            raise FileNotFoundError(f"CDS file not found: {cds_file}")
            
        all_cds_locations = []
        for record in SeqIO.parse(cds_file, "fasta"):
            header = record.description
            start, end = extract_location_from_header(header)
            all_cds_locations.append(CDS_Location(
                id=record.id,
                start=start,
                end=end,
                record=record
            ))
        print(f"{len(all_cds_locations)} CDS total read from {cds_file}")

        # 2. Filter out CDS shorter than 150bp
        filtered_by_length = []
        for cds in all_cds_locations:
            length = len(cds.record.seq)
            if length >= MIN_CDS_LENGTH:
                filtered_by_length.append(cds)
        print(f"{len(filtered_by_length)} CDS remain after length filtering (>={MIN_CDS_LENGTH} bp)")

        # 3. Filter out CDS with invalid characters or high N ratio
        filtered_by_seq_validity = []
        for cds in filtered_by_length:
            seq = cds.record.seq
            length = len(seq)
            
            invalid_chars = [char for char in seq if char not in VALID_NUCLEOTIDES]
            if invalid_chars:
                continue
            
            n_count = seq.upper().count("N")
            n_ratio = n_count / length if length > 0 else 0.0
            if n_ratio > N_EVAL_THRESHOLD:
                continue
            
            filtered_by_seq_validity.append(cds)
        print(f"{len(filtered_by_seq_validity)} CDS remain after sequence validity filtering with N ratio <= {N_EVAL_THRESHOLD*100}% ")

        # 4. Identify and separate mobile element related CDS (pre-existing foreign genes)
        filtered_by_mobile = []
        mobile_cds_records = []  # NEW: save these for validation
        mobile_cds_locations = []
        
        for cds in filtered_by_seq_validity:
            description = cds.record.description.lower()

            if any(keyword.lower() in description for keyword in mobile_keywords):
                mobile_cds_records.append(cds.record)  # Save for validation
                if cds.start and cds.end:
                    mobile_cds_locations.append(cds)
            else:
                filtered_by_mobile.append(cds)
        
        print(f"{len(filtered_by_mobile)} CDS remain after mobile element filtering")
        print(f"{len(mobile_cds_records)} mobile-related CDS identified (pre-existing foreign genes)")

        # Save mobile element sites for reference
        with open(paths["mobile_sites"], "w", encoding="utf-8") as f:
            f.write("CDS_ID\tStart\tEnd\n")
            for cds in mobile_cds_locations:
                f.write(f"{cds.id}\t{cds.start}\t{cds.end}\n")
        
        # NEW: Save pre-existing foreign genes for validation
        if mobile_cds_records:
            SeqIO.write(mobile_cds_records, paths["output_foreign"], "fasta")
            print(f"Saved {len(mobile_cds_records)} pre-existing foreign genes to {paths['output_foreign']}")

        # 5. Neighborhood exclusion: filter CDS within +/-5000bp of mobile elements
        if not mobile_cds_locations:
            print("No mobile element CDS found; skipping neighborhood exclusion step.")
            filtered_by_neighborhood = filtered_by_mobile
        else:
            filtered_by_neighborhood = []
            for target_cds in filtered_by_mobile:
                if not target_cds.start or not target_cds.end:
                    filtered_by_neighborhood.append(target_cds)
                    continue

                is_excluded = False
                target_mid = (target_cds.start + target_cds.end) / 2  # location midpoint
                
                for mobile_cds in mobile_cds_locations:
                    mobile_start = mobile_cds.start - NEIGHBORHOOD_RANGE
                    mobile_end = mobile_cds.end + NEIGHBORHOOD_RANGE

                    if mobile_start <= target_mid <= mobile_end:
                        is_excluded = True
                        break
                
                if not is_excluded:
                    filtered_by_neighborhood.append(target_cds)
        
        print(f"{len(filtered_by_neighborhood)} CDS remain after neighborhood exclusion around mobile elements")

        # 6. Single-copy gene filtering: keep only single-copy genes, or longest copy if multiple
        gene_groups = defaultdict(list)
        for cds in filtered_by_neighborhood:
            header = cds.record.description
            gene_pattern = r"\[gene=([^\]]+)\]"
            gene_match = re.search(gene_pattern, header)
            if gene_match:
                gene_name = gene_match.group(1).strip()
            else:
                gene_name = f"NO_GENE_{cds.id}"
            gene_groups[gene_name].append(cds)
        
        single_copy_cds = []
        for gene_name, cds_list in gene_groups.items():
            if len(cds_list) == 1:
                single_copy_cds.append(cds_list[0])
            else:
                longest_cds = max(cds_list, key=lambda x: len(x.record.seq))
                single_copy_cds.append(longest_cds)
        
        final_core_records = [cds.record for cds in single_copy_cds]
        final_core_ids = [cds.id for cds in single_copy_cds]
        print(f"{len(final_core_records)} CDS remain after single-copy gene filtering")

        # 7. Save final filtered results
        SeqIO.write(final_core_records, paths["output_core_cds"], "fasta")
        with open(paths["output_core_ids"], "w", encoding="utf-8") as f:
            f.write("\n".join(final_core_ids))

        # 8. Split into train and test sets
        split_train_test(final_core_records, paths["output_train"], paths["output_test"])
        
        print(f"\n{'='*60}")
        print(f"Host CDS processing complete for {species}")
        print(f"{'='*60}")

    except Exception as e:
        print(f"Error: {str(e)}")
        raise

if __name__ == "__main__":
    main()