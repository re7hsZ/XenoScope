"""
Genome simulation for HGT detection validation.

Generates simulated genomes by:
1. Taking host genes from a reference genome
2. Inserting foreign genes from donor species
3. Optionally mutating sequences to simulate amelioration

Phylogenetic distance scenarios control the GC content difference between
host and foreign genes, which affects detection difficulty.
"""

import random
from collections import Counter
from Bio import SeqIO


# Standard genetic code
GENETIC_CODE = {
    'ATA':'I', 'ATC':'I', 'ATT':'I', 'ATG':'M',
    'ACA':'T', 'ACC':'T', 'ACG':'T', 'ACT':'T',
    'AAC':'N', 'AAT':'N', 'AAA':'K', 'AAG':'K',
    'AGC':'S', 'AGT':'S', 'AGA':'R', 'AGG':'R',
    'CTA':'L', 'CTC':'L', 'CTG':'L', 'CTT':'L',
    'CCA':'P', 'CCC':'P', 'CCG':'P', 'CCT':'P',
    'CAC':'H', 'CAT':'H', 'CAA':'Q', 'CAG':'Q',
    'CGA':'R', 'CGC':'R', 'CGG':'R', 'CGT':'R',
    'GTA':'V', 'GTC':'V', 'GTG':'V', 'GTT':'V',
    'GCA':'A', 'GCC':'A', 'GCG':'A', 'GCT':'A',
    'GAC':'D', 'GAT':'D', 'GAA':'E', 'GAG':'E',
    'GGA':'G', 'GGC':'G', 'GGG':'G', 'GGT':'G',
    'TCA':'S', 'TCC':'S', 'TCG':'S', 'TCT':'S',
    'TTC':'F', 'TTT':'F', 'TTA':'L', 'TTG':'L',
    'TAC':'Y', 'TAT':'Y', 'TAA':'_', 'TAG':'_',
    'TGC':'C', 'TGT':'C', 'TGA':'_', 'TGG':'W',
}

AMINO_ACIDS = sorted(list(set(GENETIC_CODE.values()) - {'_'}))
SYNONYMOUS_CODONS = {}
for codon, aa in GENETIC_CODE.items():
    SYNONYMOUS_CODONS.setdefault(aa, []).append(codon)


# Phylogenetic distance scenarios affecting GC content
# near: similar GC (harder to detect)
# mid: moderate GC difference
# far: large GC difference (easier to detect)
PHYLO_SCENARIOS = {
    "near": {
        "gc_target": 0.42, 
        "description": "Close relative (similar GC content)"
    },
    "mid": {
        "gc_target": 0.55, 
        "description": "Moderate distance (intermediate GC)"
    },
    "far": {
        "gc_target": 0.65, 
        "description": "Distant relative (very different GC)"
    },
}


def generate_random_gene(length_aa, gc_target=0.5):
    """
    Generate random gene with target GC content.
    
    Args:
        length_aa: Length in amino acids
        gc_target: Target GC content (0-1)
    
    Returns:
        str: DNA sequence
    """
    sequence = []
    aa_seq = [random.choice(AMINO_ACIDS) for _ in range(length_aa)]
    
    for aa in aa_seq:
        codons = SYNONYMOUS_CODONS[aa]
        codon_gcs = [(c.count('G') + c.count('C')) / 3.0 for c in codons]
        weights = [1.0 / (abs(c_gc - gc_target) + 0.01) ** 2 for c_gc in codon_gcs]
        selected_codon = random.choices(codons, weights=weights, k=1)[0]
        sequence.append(selected_codon)
    
    # Add stop codon
    stop_codons = ['TAA', 'TAG', 'TGA']
    sequence.append(random.choice(stop_codons))
    
    return "".join(sequence)


def generate_dataset(num_host, num_foreign, host_gc, foreign_gc, min_len=100, max_len=500):
    """
    Generate synthetic dataset for testing.
    
    Args:
        num_host: Number of host genes
        num_foreign: Number of foreign genes
        host_gc: Target GC for host genes
        foreign_gc: Target GC for foreign genes
        min_len: Minimum gene length (aa)
        max_len: Maximum gene length (aa)
    
    Returns:
        list: Tuples of (gene_id, sequence, label)
    """
    data = []
    
    for i in range(num_host):
        length = random.randint(min_len, max_len)
        seq = generate_random_gene(length, host_gc)
        data.append((f"host_{i}", seq, 0))
    
    for i in range(num_foreign):
        length = random.randint(min_len, max_len)
        seq = generate_random_gene(length, foreign_gc)
        data.append((f"foreign_{i}", seq, 1))
    
    return data


# Context feature simulation probabilities
# Higher values for foreign genes indicate association with mobile elements
CONTEXT_PROBS = {
    'HighGCShift': {0: 0.05, 1: 0.70},
    'Mobility':    {0: 0.01, 1: 0.50},
    'Effector':    {0: 0.01, 1: 0.40}
}


def simulate_context_features(label, probs=CONTEXT_PROBS):
    """
    Simulate binary context features based on gene label.
    
    Args:
        label: 0 for host, 1 for foreign
        probs: Dict of feature probabilities by label
    
    Returns:
        list: Binary context features [gc_shift, mobility, effector]
    """
    return [
        1.0 if random.random() < probs['HighGCShift'][label] else 0.0,
        1.0 if random.random() < probs['Mobility'][label] else 0.0,
        1.0 if random.random() < probs['Effector'][label] else 0.0
    ]


def mutate_sequence(sequence, target_gc, mutation_rate=0.05):
    """
    Mutate sequence toward target GC through synonymous codon changes.
    
    This simulates amelioration: foreign genes adapting to host GC content.
    
    Args:
        sequence: Input DNA sequence
        target_gc: Target GC content
        mutation_rate: Probability of mutating each codon
    
    Returns:
        str: Mutated sequence
    """
    codons = [sequence[i:i+3] for i in range(0, len(sequence), 3)]
    new_sequence = []
    current_gc = (sequence.count('G') + sequence.count('C')) / len(sequence)
    need_higher_gc = target_gc > current_gc
    
    for codon in codons:
        if len(codon) < 3 or GENETIC_CODE.get(codon, '_') == '_':
            new_sequence.append(codon)
            continue
        
        if random.random() < mutation_rate:
            aa = GENETIC_CODE[codon]
            candidates = SYNONYMOUS_CODONS[aa]
            current_gc_count = codon.count('G') + codon.count('C')
            
            if need_higher_gc:
                better = [c for c in candidates if c.count('G') + c.count('C') > current_gc_count]
            else:
                better = [c for c in candidates if c.count('G') + c.count('C') < current_gc_count]
            
            if better:
                new_sequence.append(random.choice(better))
            else:
                new_sequence.append(codon)
        else:
            new_sequence.append(codon)
    
    return "".join(new_sequence)


def create_genome_from_fasta(host_fasta, foreign_fasta, num_islands=5, 
                              avg_island_size=5, phylo_scenario="mid"):
    """
    Create simulated genome by inserting foreign genes into host genome.
    
    The simulation inserts foreign "islands" at random positions,
    mimicking HGT events that transfer gene clusters.
    
    Args:
        host_fasta: Path to host genes FASTA
        foreign_fasta: Path to foreign genes FASTA
        num_islands: Number of foreign gene islands
        avg_island_size: Average genes per island
        phylo_scenario: Phylogenetic distance scenario
    
    Returns:
        list: Tuples of (gene_id, sequence, label, context_features)
    """
    if phylo_scenario not in PHYLO_SCENARIOS:
        raise ValueError(f"phylo_scenario must be one of {list(PHYLO_SCENARIOS.keys())}")
    
    foreign_gc_target = PHYLO_SCENARIOS[phylo_scenario]["gc_target"]
    
    # Load host genes
    host_genes = []
    for record in SeqIO.parse(host_fasta, "fasta"):
        seq_str = str(record.seq).upper()
        if set(seq_str) - {'A', 'T', 'G', 'C', 'N'}:
            continue
        host_genes.append((record.id, str(record.seq)))
    
    # Load foreign genes
    foreign_genes = []
    for record in SeqIO.parse(foreign_fasta, "fasta"):
        foreign_genes.append((record.id, str(record.seq)))
    
    if not host_genes or not foreign_genes:
        raise ValueError("Host or foreign FASTA is empty")
    
    # Calculate host mean GC for amelioration
    host_gcs = [(seq.count('G') + seq.count('C'))/len(seq) for _, seq in host_genes]
    host_mean_gc = sum(host_gcs) / len(host_gcs)
    
    # Create initial genome from host genes
    genome = []
    for gid, seq in host_genes:
        context = simulate_context_features(0)
        genome.append((gid, seq, 0, context))
    
    # Prepare foreign genes for insertion
    foreign_pool = foreign_genes[:]
    random.shuffle(foreign_pool)
    
    # Insert foreign islands
    for _ in range(num_islands):
        if not foreign_pool:
            break
        
        size = max(1, int(random.gauss(avg_island_size, 2)))
        island = []
        
        for _ in range(size):
            if foreign_pool:
                gid, seq = foreign_pool.pop()
                # Optionally mutate toward foreign GC target
                seq = mutate_sequence(seq, foreign_gc_target, mutation_rate=0.10)
                context = simulate_context_features(1)
                island.append((gid, seq, 1, context))
        
        # Insert island at random position
        pos = random.randint(0, len(genome))
        genome[pos:pos] = island
    
    return genome


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Generate simulated genome for HGT testing")
    parser.add_argument('--host', required=True, help='Host dictionary FASTA file')
    parser.add_argument('--foreign', required=True, help='Foreign dictionary FASTA file')
    parser.add_argument('--output', required=True, help='Output simulated FASTA file')
    parser.add_argument('--islands', type=int, default=5, help='Number of foreign islands to insert')
    parser.add_argument('--phylo_scenario', choices=['near', 'mid', 'far'], default='mid', 
                        help='Phylogenetic distance scenario')
    
    args = parser.parse_args()

    from Bio.SeqRecord import SeqRecord
    from Bio.Seq import Seq

    try:
        print(f"Generating simulated genome...")
        print(f"  Host source: {args.host}")
        print(f"  Foreign source: {args.foreign}")
        print(f"  Scenario: {args.phylo_scenario}")
        
        genome = create_genome_from_fasta(
            args.host, 
            args.foreign, 
            num_islands=args.islands, 
            phylo_scenario=args.phylo_scenario
        )

        records = []
        for gene_id, seq, label, context in genome:
            prefix = "host" if label == 0 else "foreign"
            new_id = f"{prefix}_{gene_id}"
            records.append(SeqRecord(Seq(seq), id=new_id, description=f"label={label}"))

        print(f"Saving {len(records)} genes to {args.output}...")
        SeqIO.write(records, args.output, "fasta")
        print("Done!")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
