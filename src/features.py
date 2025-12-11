"""
Feature extraction pipeline for HGT detection.

Extracts composition features from DNA sequences:
- GC content: Overall GC ratio (correlates with codon usage bias)
- GC3 content: GC at third codon position (more variable, host-specific)
- RSCU: Relative Synonymous Codon Usage (61 codons, normalized)
- Amino Acid composition: 20 amino acid frequencies
- Dinucleotide frequencies: 16 dinucleotide relative abundances (NEW)

Features are processed through mandatory PCA for dimensionality reduction,
capturing the main variation in codon usage patterns that distinguish
host from foreign genes.

Dinucleotide frequencies capture local sequence context beyond codon usage,
which can help detect foreign genes even when overall GC is similar.
"""

import numpy as np
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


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

SYNONYMOUS_CODONS = {}
for codon, aa in GENETIC_CODE.items():
    SYNONYMOUS_CODONS.setdefault(aa, []).append(codon)

CODON_LIST = sorted([c for c, a in GENETIC_CODE.items() if a != '_'])
AA_LIST = sorted([aa for aa in SYNONYMOUS_CODONS.keys() if aa != '_'])
DISORDER_AA = {'P', 'E', 'S', 'Q', 'K'}

# All 16 dinucleotides
NUCLEOTIDES = ['A', 'T', 'G', 'C']
DINUCLEOTIDE_LIST = [a + b for a in NUCLEOTIDES for b in NUCLEOTIDES]

DISTANCE_LABELS = ["near", "moderate", "distant"]
SPECIES_LABELS = ["Legionella", "E.coli", "Galdieria"]


def _iter_codons(sequence):
    """Iterate over codons in a sequence."""
    seq = sequence.upper()
    for i in range(0, len(seq), 3):
        codon = seq[i:i+3]
        if len(codon) == 3:
            yield codon


def calculate_gc_content(sequence):
    """Calculate overall GC content."""
    if not sequence:
        return 0.0
    seq = sequence.upper()
    g = seq.count('G')
    c = seq.count('C')
    return (g + c) / len(seq)


def calculate_gc3_content(sequence):
    """Calculate GC content at third codon position."""
    if not sequence:
        return 0.0
    seq = sequence.upper()
    third = seq[2::3]
    if not third:
        return 0.0
    g = third.count('G')
    c = third.count('C')
    return (g + c) / len(third)


def calculate_dinucleotide_frequencies(sequence):
    """
    Calculate dinucleotide relative abundances.
    
    Dinucleotide relative abundance (rho_XY) = f_XY / (f_X * f_Y)
    where f_XY is frequency of dinucleotide XY, f_X and f_Y are 
    frequencies of individual nucleotides.
    
    This captures local sequence context beyond simple GC content.
    CpG dinucleotide, for example, is often underrepresented in
    vertebrate genomes due to methylation.
    
    Returns:
        dict: Dinucleotide -> relative abundance
    """
    if not sequence or len(sequence) < 2:
        return {di: 0.0 for di in DINUCLEOTIDE_LIST}
    
    seq = sequence.upper()
    n = len(seq)
    
    # Count mononucleotides
    mono_counts = Counter(seq)
    mono_freq = {nt: mono_counts.get(nt, 0) / n for nt in NUCLEOTIDES}
    
    # Count dinucleotides
    di_counts = Counter()
    for i in range(len(seq) - 1):
        di = seq[i:i+2]
        if set(di) <= {'A', 'T', 'G', 'C'}:
            di_counts[di] += 1
    
    total_di = sum(di_counts.values())
    if total_di == 0:
        return {di: 0.0 for di in DINUCLEOTIDE_LIST}
    
    # Calculate relative abundance (rho)
    rho = {}
    for di in DINUCLEOTIDE_LIST:
        f_xy = di_counts.get(di, 0) / total_di
        f_x = mono_freq.get(di[0], 0.001)
        f_y = mono_freq.get(di[1], 0.001)
        # Relative abundance: observed / expected
        expected = f_x * f_y
        rho[di] = f_xy / expected if expected > 0 else 0.0
    
    return rho


def calculate_rscu_dict(sequence):
    """Calculate Relative Synonymous Codon Usage (RSCU)."""
    seq = sequence.upper()
    codons = [c for c in _iter_codons(seq)]
    counts = Counter(codons)
    rscu = {}
    
    for aa, syn_codons in SYNONYMOUS_CODONS.items():
        if aa == '_':
            for c in syn_codons:
                rscu[c] = 0.0
            continue
        total = sum(counts[c] for c in syn_codons)
        n = len(syn_codons)
        if total == 0:
            for c in syn_codons:
                rscu[c] = 0.0
        else:
            expected = total / n
            for c in syn_codons:
                rscu[c] = (counts[c] / expected) if expected > 0 else 0.0
    
    for c in CODON_LIST:
        rscu.setdefault(c, 0.0)
    
    return rscu


def calculate_aa_composition(sequence):
    """Calculate amino acid composition."""
    seq = sequence.upper()
    codons = [c for c in _iter_codons(seq)]
    aa_counts = Counter()
    total = 0
    
    for codon in codons:
        aa = GENETIC_CODE.get(codon)
        if aa and aa != '_':
            aa_counts[aa] += 1
            total += 1
    
    freq = {}
    for aa in AA_LIST:
        freq[aa] = (aa_counts[aa] / total) if total > 0 else 0.0
    
    return freq


def calculate_disorder_ratio(sequence):
    """Calculate ratio of disorder-promoting amino acids."""
    aa_comp = calculate_aa_composition(sequence)
    disorder_sum = sum(aa_comp.get(aa, 0.0) for aa in DISORDER_AA)
    return disorder_sum


def extract_context_binary(header, sequence, genomic_gc=0.5):
    """Extract binary context features from sequence header."""
    gc = calculate_gc_content(sequence)
    gc_shift = abs(gc - genomic_gc)
    is_high_gc_shift = 1 if gc_shift > 0.08 else 0

    mobility_keywords = ['transposase', 'integrase', 'conjugal', 'plasmid', 'phage', 'mobile']
    effector_keywords = ['ankyrin', 'f-box', 'u-box', 'sel1', 'legionella effector']

    header_lower = (header or "").lower()
    is_mobility = 1 if any(k in header_lower for k in mobility_keywords) else 0
    is_effector = 1 if any(k in header_lower for k in effector_keywords) else 0

    return np.array([is_high_gc_shift, is_mobility, is_effector], dtype=int)


class FeaturePipeline:
    """
    Feature extraction and PCA pipeline for HGT detection.
    
    Features include:
    - GC content (1)
    - GC3 content (1) 
    - RSCU values (61)
    - Amino acid composition (20)
    - Disorder ratio (1)
    - Dinucleotide relative abundances (16) <- NEW
    
    Total raw features: 100
    After PCA: n_pca_components (default: 15)
    """
    
    def __init__(self, n_pca_components=15):
        """
        Initialize the pipeline.
        
        Args:
            n_pca_components: Number of PCA components (default: 15)
        """
        self.n_pca = n_pca_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=self.n_pca)
        self.codon_list = CODON_LIST
        self.aa_list = AA_LIST
        self.dinucleotide_list = DINUCLEOTIDE_LIST
        self.fitted = False
        self.genomic_gc = None
        self.explained_variance_ratio_ = None

    def _compose_raw_vector(self, seq):
        """Compose raw feature vector from sequence."""
        gc = calculate_gc_content(seq)
        gc3 = calculate_gc3_content(seq)
        rscu = calculate_rscu_dict(seq)
        aa = calculate_aa_composition(seq)
        disorder = calculate_disorder_ratio(seq)
        dinuc = calculate_dinucleotide_frequencies(seq)
        
        rscu_vals = [rscu[c] for c in self.codon_list]
        aa_vals = [aa[a] for a in self.aa_list]
        dinuc_vals = [dinuc[d] for d in self.dinucleotide_list]
        
        # Total: 1 + 1 + 61 + 20 + 1 + 16 = 100 features
        return np.array([gc, gc3] + rscu_vals + aa_vals + [disorder] + dinuc_vals, dtype=float)

    def fit(self, sequences, headers=None):
        """Fit the pipeline on training sequences."""
        if sequences is None or len(sequences) == 0:
            raise ValueError("FeaturePipeline.fit: empty sequences list")
        
        if headers is None:
            headers = [None] * len(sequences)
        
        gcs = [calculate_gc_content(s) for s in sequences if s]
        self.genomic_gc = np.mean(gcs) if gcs else 0.5

        raw_feats = np.vstack([self._compose_raw_vector(s) for s in sequences])
        n_samples, n_features = raw_feats.shape
        
        max_allowed = min(n_samples, n_features)
        if self.n_pca > max_allowed:
            new_n = max_allowed
            print(f"[FeaturePipeline] Reducing n_pca from {self.n_pca} to {new_n}")
            self.n_pca = new_n
            self.pca = PCA(n_components=self.n_pca)

        scaled_feats = self.scaler.fit_transform(raw_feats)
        self.pca.fit(scaled_feats)
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        
        print(f"[FeaturePipeline] Raw features: {n_features}")
        print(f"[FeaturePipeline] PCA components: {self.n_pca}")
        print(f"[FeaturePipeline] PCA explained variance: {self.explained_variance_ratio_.sum():.2%}")
        
        self.fitted = True
        return self

    def transform(self, sequences, headers=None):
        """Transform sequences to PCA features."""
        if not self.fitted:
            raise RuntimeError("FeaturePipeline not fitted. Call fit() first.")
        
        if sequences is None or len(sequences) == 0:
            empty_pca = np.empty((0, self.n_pca))
            empty_ctx = np.empty((0, 3), dtype=int)
            return empty_pca, empty_ctx
        
        if headers is None:
            headers = [None] * len(sequences)
        
        raw_feats = np.vstack([self._compose_raw_vector(s) for s in sequences])
        scaled_feats = self.scaler.transform(raw_feats)
        pca_feats = self.pca.transform(scaled_feats)
        
        ctx = np.vstack([
            extract_context_binary(h, s, genomic_gc=self.genomic_gc) 
            for s, h in zip(sequences, headers)
        ])
        
        return pca_feats, ctx

    def fit_transform(self, sequences, headers=None):
        """Fit and transform in one step."""
        self.fit(sequences, headers=headers)
        return self.transform(sequences, headers=headers)
    
    def get_explained_variance(self):
        """Get explained variance ratio for each component."""
        if not self.fitted:
            raise RuntimeError("FeaturePipeline not fitted.")
        return self.explained_variance_ratio_


if __name__ == "__main__":
    # Quick self-test
    seqs = [
        "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG",
        "ATGAAATTTGGGCCCAAATGCTAG"
    ]
    headers = [">gene1", ">gene2"]
    
    # Test dinucleotide calculation
    dinuc = calculate_dinucleotide_frequencies(seqs[0])
    print(f"Dinucleotide CG: {dinuc.get('CG', 0):.4f}")
    print(f"Dinucleotide AT: {dinuc.get('AT', 0):.4f}")
    
    # Test pipeline
    fp = FeaturePipeline(n_pca_components=2)
    pca_feats, ctx = fp.fit_transform(seqs, headers)
    print(f"PCA features shape: {pca_feats.shape}")
    print(f"Context shape: {ctx.shape}")
