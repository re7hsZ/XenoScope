# XenoScope

**XenoScope** (Greek for "observing the foreign") is a precision Distance-Aware Hidden Markov Model (HMM) pipeline designed to "scan" genomes and detect horizontally transferred (foreign) genes. 

It leverages **codon usage bias**, **GC content**, and **amino acid composition** to identify genomic islands that deviate from the host's signature, even when the donor species is evolutionarily distant.

## Project Overview

**Horizontal Gene Transfer (HGT)** is a major evolutionary force in microbial and algal genomes. Foreign genes often have different codon usage patterns compared to native host genes due to differences in the donor organism's genetic composition.

This project implements a **Unified, Distance-Aware HMM** to identify potential foreign genes across diverse species and evolutionary distances without manual model selection.


1. **Feature Extraction**: GC content, GC3, RSCU (Relative Synonymous Codon Usage), amino acid composition, disorder ratio
2. **Dimensionality Reduction**: Mandatory PCA to capture main variation in codon usage
3. **HMM Classification**: 2-state model (Host vs Foreign) with Gaussian emissions
4. **Validation**: Sensitivity benchmarking on simulated genomes with foreign inserts

## Model Architecture

- **States**: Host (0), Foreign (1)
- **Emissions**: Gaussian (PCA-transformed features) + Bernoulli (GC-shift, mobility keywords)
- **Training**: Unified model trained on 3 species groups (Legionella, E.coli, Galdieria) with 3 evolutionary distances each
- **PCA Components**: 10 (default, configurable)

## Performance

The model is trained on a diverse dataset comprising three distinct species (Legionella, E.coli, Galdieria sulphuraria), each paired with donor organisms from three evolutionary distances (Near, Moderate, Distant). This comprehensive training ensures the model learns robust features applicable across various biological contexts.

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
XenoScope/
├── src/                         # Core algorithms
│   ├── features.py              # Feature extraction + PCA pipeline
│   ├── hmm.py                   # 2-state HMM implementation
│   ├── main.py                  # CLI: train-combined, predict
│   ├── simulator.py             # Synthetic genome simulation
│   └── benchmark.py             # Evaluation metrics and plots
├── data/
│   ├── Legionella/              # Legionella data
│   │   ├── raw/                 # Original CDS files
│   │   └── processed/           # Filtered data by distance
│   ├── E.coli/                  # E.coli data
│   ├── Galdieria sulphuraria/   # Galdieria data
│   └── scripts/                 # Data preprocessing scripts
│       ├── host_cds_filtered.py     # Filter host CDS
│       ├── donor_cds_filtered.py    # Filter donor CDS & train/test split
│       └── generate_hgt_test.py     # Generate final HGT test sets
├── results/                     # Model and predictions
│   └── hmm_model.pkl            # Trained unified model
├── frontend/                    # Flask web interface
├── tests/                       # Unit tests
└── docs/                        # Documentation
```

## Usage

### Step 1: Data Preparation

```bash
# Filter host CDS for each species
python data/scripts/host_cds_filtered.py --species Legionella
python data/scripts/host_cds_filtered.py --species E.coli
python data/scripts/host_cds_filtered.py --species Galdieria

# Filter donor CDS for each species and distance
python data/scripts/donor_cds_filtered.py --species Legionella --distance near
python data/scripts/donor_cds_filtered.py --species Legionella --distance moderate
python data/scripts/donor_cds_filtered.py --species Legionella --distance distant
python data/scripts/donor_cds_filtered.py --species Legionella --distance distant

python data/scripts/donor_cds_filtered.py --species E.coli --distance near
python data/scripts/donor_cds_filtered.py --species E.coli --distance moderate
python data/scripts/donor_cds_filtered.py --species E.coli --distance distant

python data/scripts/donor_cds_filtered.py --species Galdieria --distance near
python data/scripts/donor_cds_filtered.py --species Galdieria --distance moderate
python data/scripts/donor_cds_filtered.py --species Galdieria --distance distant

# Generate final test sets (Host + Whole Foreign Genes)
python data/scripts/generate_hgt_test.py --species Legionella --distance all
python data/scripts/generate_hgt_test.py --species E.coli --distance all
python data/scripts/generate_hgt_test.py --species Galdieria --distance all
```

### Step 2: Train Model

```bash
python src/main.py train-combined --output results/hmm_model.pkl --n_pca 10
```

**Training options:**
- `--n_pca N` - Number of PCA components (default: 10)
- `--context_weight W` - Weight for context features (default: 1.0)
- `--foreign_prior_floor F` - Minimum prior for foreign state (default: 0.3)
- `--temperature T` - Temperature for calibration (default: 1.0)
- `--cov_scale S` - Covariance inflation (default: 1.0)

### Step 3: Predict 

**Options:**
- `--input` - Input FASTA file (host genes to predict)
- `--model` - Path to trained model specific pickle file
- `--output` - Output TSV file for predictions
- `--foreign_threshold` - Probability threshold (0-1) for classifying as Foreign (default: 0.5) 

#### Legionella
```bash
python src/main.py predict --input "data/Legionella/processed/near/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/near/Legionella/predictions.tsv" --foreign_threshold 0.2
python src/main.py predict --input "data/Legionella/processed/moderate/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/moderate/Legionella/predictions.tsv" --foreign_threshold 0.2
python src/main.py predict --input "data/Legionella/processed/distant/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/distant/Legionella/predictions.tsv"
```

#### E.coli
```bash
python src/main.py predict --input "data/E.coli/processed/near/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/near/E.coli/predictions.tsv" --foreign_threshold 0.2
python src/main.py predict --input "data/E.coli/processed/moderate/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/moderate/E.coli/predictions.tsv" --foreign_threshold 0.2
python src/main.py predict --input "data/E.coli/processed/distant/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/distant/E.coli/predictions.tsv"
```

#### Galdieria
```bash
python src/main.py predict --input "data/Galdieria sulphuraria/processed/near/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/near/Galdieria/predictions.tsv" --foreign_threshold 0.2
python src/main.py predict --input "data/Galdieria sulphuraria/processed/moderate/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/moderate/Galdieria/predictions.tsv" --foreign_threshold 0.2
python src/main.py predict --input "data/Galdieria sulphuraria/processed/distant/host_test_with_hgt.fasta" --model results/hmm_model.pkl --output "results/distant/Galdieria/predictions.tsv"
```

### Step 4: Benchmark 

**Options:**
- `--predictions` - Predictions TSV file from Step 3
- `--truth` - Ground truth labels TSV file
- `--output` - Output directory for plots and reports
- `--fasta` - (Optional) FASTA file for gene ordering
- `--top_k` - (Optional) Number of top candidates to plot (default: 20) 

#### Legionella
```bash
python src/benchmark.py --predictions "results/near/Legionella/predictions.tsv" --truth "data/Legionella/processed/near/hgt_truth.tsv" --output "results/near/Legionella"
python src/benchmark.py --predictions "results/moderate/Legionella/predictions.tsv" --truth "data/Legionella/processed/moderate/hgt_truth.tsv" --output "results/moderate/Legionella"
python src/benchmark.py --predictions "results/distant/Legionella/predictions.tsv" --truth "data/Legionella/processed/distant/hgt_truth.tsv" --output "results/distant/Legionella"
```

#### E.coli
```bash
python src/benchmark.py --predictions "results/near/E.coli/predictions.tsv" --truth "data/E.coli/processed/near/hgt_truth.tsv" --output "results/near/E.coli"
python src/benchmark.py --predictions "results/moderate/E.coli/predictions.tsv" --truth "data/E.coli/processed/moderate/hgt_truth.tsv" --output "results/moderate/E.coli"
python src/benchmark.py --predictions "results/distant/E.coli/predictions.tsv" --truth "data/E.coli/processed/distant/hgt_truth.tsv" --output "results/distant/E.coli"
```

#### Galdieria
```bash
python src/benchmark.py --predictions "results/near/Galdieria/predictions.tsv" --truth "data/Galdieria sulphuraria/processed/near/hgt_truth.tsv" --output "results/near/Galdieria"
python src/benchmark.py --predictions "results/moderate/Galdieria/predictions.tsv" --truth "data/Galdieria sulphuraria/processed/moderate/hgt_truth.tsv" --output "results/moderate/Galdieria"
python src/benchmark.py --predictions "results/distant/Galdieria/predictions.tsv" --truth "data/Galdieria sulphuraria/processed/distant/hgt_truth.tsv" --output "results/distant/Galdieria"
```

**Outputs:**
- `confusion_matrix.png` - 2x2 Host vs Foreign matrix
- `roc_curve.png` - ROC curve with AUC
- `heatmap.png` - P(Foreign) along genome
- `barplot.png` - Top foreign candidates

## Web Interface

```bash
cd frontend && python app.py
```

Open http://127.0.0.1:5000 → Upload FASTA → Run Analysis

## Output Format

`predictions.tsv`:
| Column | Description |
|--------|-------------|
| GeneID | Gene identifier |
| State | Predicted state (0=Host, 1=Foreign) |
| Prob_Host | Posterior probability of Host |
| Prob_Foreign | Posterior probability of Foreign |
| ForeignFlag | 1 if Prob_Foreign >= threshold |

## Method

### Feature Extraction

1. **GC Content**: Overall G+C ratio, reflects genomic signature
2. **GC3 Content**: G+C at third codon position, more variable
3. **RSCU**: Relative Synonymous Codon Usage for 61 codons
4. **Amino Acid Composition**: Frequency of 20 amino acids
5. **Disorder Ratio**: Proportion of disorder-promoting AAs (P,E,S,Q,K)
6. **Dinucleotide Frequencies**: Relative abundance of 16 dinucleotides (e.g., CpG bias)

### PCA Reduction

Features are standardized and projected onto 10 principal components that capture the main axes of codon usage variation.

### HMM Model

- **2 Hidden States**: Host (native genes) and Foreign (HGT genes)
- **Gaussian Emissions**: Model continuous PCA features
- **Bernoulli Emissions**: Model binary context features (GC shift, mobility keywords)
- **Transition Matrix**: Favors staying in same state (genes cluster in islands)

## Limitations

- Requires labeled training data for supervised initialization
- Detection difficulty varies with evolutionary distance
- Near-distance HGT (similar GC) is harder to detect
- Context features depend on informative FASTA headers

## Tests

```bash
python -m pytest tests/test_core.py -v
```
