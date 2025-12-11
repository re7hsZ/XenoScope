"""
Core unit tests for HGT detection pipeline.
Tests feature extraction and 2-state HMM functionality.
"""

import os
import sys
import unittest
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from features import (
    calculate_gc_content, 
    calculate_gc3_content,
    calculate_rscu_dict, 
    calculate_aa_composition,
    calculate_disorder_ratio,
    FeaturePipeline
)
from hmm import DistanceAwareHMM


class TestGCContent(unittest.TestCase):
    """Test GC content calculation."""
    
    def test_gc_all_gc(self):
        self.assertEqual(calculate_gc_content("GCGC"), 1.0)
    
    def test_gc_all_at(self):
        self.assertEqual(calculate_gc_content("ATAT"), 0.0)
    
    def test_gc_mixed(self):
        self.assertEqual(calculate_gc_content("ATGC"), 0.5)
    
    def test_gc_empty(self):
        self.assertEqual(calculate_gc_content(""), 0.0)


class TestGC3Content(unittest.TestCase):
    """Test GC at third codon position."""
    
    def test_gc3_basic(self):
        # ATG GCC -> third positions: G, C -> 100% GC
        gc3 = calculate_gc3_content("ATGGCC")
        self.assertEqual(gc3, 1.0)
    
    def test_gc3_no_gc(self):
        # AAA TTT -> third positions: A, T -> 0% GC
        gc3 = calculate_gc3_content("AAATTT")
        self.assertEqual(gc3, 0.0)


class TestRSCU(unittest.TestCase):
    """Test RSCU calculation."""
    
    def test_rscu_single_codon(self):
        rscu = calculate_rscu_dict("ATG")  # only Met
        self.assertAlmostEqual(rscu["ATG"], 1.0)
    
    def test_rscu_repeated(self):
        rscu = calculate_rscu_dict("TTTTTT")  # two Phe (TTT)
        self.assertAlmostEqual(rscu["TTT"], 2.0)
        self.assertAlmostEqual(rscu["TTC"], 0.0)


class TestAAComposition(unittest.TestCase):
    """Test amino acid composition."""
    
    def test_aa_single(self):
        aa = calculate_aa_composition("ATG")  # Met
        self.assertEqual(aa["M"], 1.0)
    
    def test_aa_mixed(self):
        aa = calculate_aa_composition("ATGTTT")  # Met, Phe
        self.assertEqual(aa["M"], 0.5)
        self.assertEqual(aa["F"], 0.5)


class TestDisorderRatio(unittest.TestCase):
    """Test disorder-promoting amino acid ratio."""
    
    def test_disorder_zero(self):
        # ATG = Met (not disorder-promoting)
        ratio = calculate_disorder_ratio("ATG")
        self.assertEqual(ratio, 0.0)


class TestFeaturePipeline(unittest.TestCase):
    """Test PCA feature pipeline."""
    
    def test_pipeline_fit_transform(self):
        seqs = [
            "ATGGCCATTGTAATGGGCCGCTGA",
            "ATGAAATTTGGGCCCAAATGCTAG",
            "ATGCGTCGTCGTCGTCGTCGTTAG",
        ]
        headers = [">gene1", ">gene2", ">gene3"]
        
        pipeline = FeaturePipeline(n_pca_components=2)
        pca_feats, ctx_feats = pipeline.fit_transform(seqs, headers)
        
        self.assertEqual(pca_feats.shape[0], 3)
        self.assertEqual(pca_feats.shape[1], 2)
        self.assertEqual(ctx_feats.shape[0], 3)
        self.assertEqual(ctx_feats.shape[1], 3)
    
    def test_pipeline_explained_variance(self):
        # Create diverse sequences to ensure PCA has variance
        seqs = ["ATGGCCATTGTAATG" + "GCC" * i for i in range(10)]
        pipeline = FeaturePipeline(n_pca_components=3)
        pipeline.fit(seqs)
        
        var = pipeline.get_explained_variance()
        self.assertEqual(len(var), 3)
        self.assertTrue(all(v >= 0 for v in var))


class TestHMM(unittest.TestCase):
    """Test DistanceAwareHMM."""
    
    def test_initialization(self):
        hmm = DistanceAwareHMM(n_states=2)
        self.assertEqual(hmm.n_states, 2)
        self.assertTrue(np.allclose(np.sum(hmm.A, axis=1), 1.0))
        self.assertTrue(np.allclose(np.sum(hmm.pi), 1.0))
    
    def test_viterbi_shape(self):
        hmm = DistanceAwareHMM(n_states=2)
        hmm.n_features = 3
        hmm.host_mean = np.array([0, 0, 0], dtype=float)
        hmm.host_covar = np.eye(3) * 0.1
        hmm.host_bernoulli = np.array([0.1, 0.1, 0.1])
        
        hmm.foreign_means = {"moderate": np.array([1, 1, 1], dtype=float)}
        hmm.foreign_covars = {"moderate": np.eye(3) * 0.1}
        hmm.foreign_bernoulli = {"moderate": np.array([0.9, 0.9, 0.9])}
        
        observations = [(np.zeros(3), np.zeros(3)) for _ in range(5)]
        path = hmm.viterbi(observations, distance='moderate')
        
        self.assertEqual(len(path), 5)
        self.assertTrue(np.all(path >= 0))
        self.assertTrue(np.all(path < 2))
    
    def test_posterior_shape(self):
        hmm = DistanceAwareHMM(n_states=2)
        hmm.n_features = 3
        hmm.host_mean = np.array([0, 0, 0], dtype=float)
        hmm.host_covar = np.eye(3) * 0.1
        hmm.host_bernoulli = np.array([0.1, 0.1, 0.1])
        
        hmm.foreign_means = {"moderate": np.array([1, 1, 1], dtype=float)}
        hmm.foreign_covars = {"moderate": np.eye(3) * 0.1}
        hmm.foreign_bernoulli = {"moderate": np.array([0.9, 0.9, 0.9])}
        
        observations = [(np.zeros(3), np.zeros(3)) for _ in range(5)]
        posteriors, dist = hmm.posterior(observations, distance='moderate')
        
        self.assertEqual(posteriors.shape, (5, 2))
        self.assertEqual(dist, 'moderate')
        # Check probabilities sum to 1
        self.assertTrue(np.allclose(posteriors.sum(axis=1), 1.0))
    
    def test_supervised_training(self):
        hmm = DistanceAwareHMM(n_states=2)
        
        # Create simple host data
        host_comp = np.random.randn(20, 5)
        host_ctx = np.zeros((20, 3))
        
        # Create foreign data by distance
        foreign_comp_by_dist = {
            "near": np.random.randn(20, 5) + 1,
            "moderate": np.random.randn(20, 5) + 2,
            "distant": np.random.randn(20, 5) + 3
        }
        foreign_ctx_by_dist = {
            "near": np.ones((20, 3)),
            "moderate": np.ones((20, 3)),
            "distant": np.ones((20, 3))
        }
        
        hmm.train_supervised(host_comp, host_ctx, foreign_comp_by_dist, foreign_ctx_by_dist)
        
        self.assertIsNotNone(hmm.host_mean)
        self.assertIsNotNone(hmm.host_covar)
        self.assertEqual(hmm.host_mean.shape, (5,))
        self.assertEqual(len(hmm.foreign_means), 3)
        self.assertTrue("moderate" in hmm.foreign_means)


if __name__ == "__main__":
    unittest.main()
