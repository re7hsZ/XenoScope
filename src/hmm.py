"""
Distance-Aware Hidden Markov Model for HGT Detection.

Implements a 2-state HMM with distance-specific foreign emission parameters:
- State 0: Host (native genes) - shared emission across all distances
- State 1: Foreign (HGT genes) - distance-specific emissions (near/moderate/distant)

During prediction, the model automatically selects the best-matching distance
for each gene based on which foreign distribution gives highest probability.

Emission probabilities:
- Gaussian: For continuous PCA-transformed composition features
- Bernoulli: For binary context features (GC shift, mobility keywords)
"""

import numpy as np

# Distance labels
DISTANCE_LABELS = ["near", "moderate", "distant"]


class DistanceAwareHMM:
    """
    2-state HMM with distance-specific foreign emission parameters.
    
    States:
        0 = Host (native genes) - shared parameters
        1 = Foreign (HGT genes) - per-distance parameters
    """
    
    def __init__(self, n_states=2, n_features=None, n_context_features=None, 
                 temperature=1.0, cov_scale=1.0):
        """
        Initialize the HMM.
        
        Args:
            n_states: Number of hidden states (default: 2)
            n_features: Number of continuous features
            n_context_features: Number of binary context features
            temperature: Softmax temperature for calibration
            cov_scale: Covariance inflation factor
        """
        self.n_states = n_states
        self.n_features = n_features
        self.n_context_features = n_context_features
        self.temperature = temperature
        self.cov_scale = cov_scale
        
        # Transition matrix - favors staying in same state
        self.A = np.array([
            [0.95, 0.05],  # Host -> Host/Foreign
            [0.05, 0.95],  # Foreign -> Host/Foreign
        ])
        
        # Initial state probabilities
        self.pi = np.array([0.90, 0.10])
        
        # Host emission parameters (shared)
        self.host_mean = None
        self.host_covar = None
        self.host_bernoulli = None
        
        # Foreign emission parameters (per-distance)
        self.foreign_means = {}    # distance -> mean vector
        self.foreign_covars = {}   # distance -> covariance matrix
        self.foreign_bernoulli = {}  # distance -> bernoulli params
        
        self.context_weight = 1.0
        self.distances = DISTANCE_LABELS

    def _log_gaussian_pdf(self, x, mean, cov):
        """Compute log probability under multivariate Gaussian."""
        k = len(x)
        cov_reg = cov + np.eye(k) * 1e-6
        sign, logdet = np.linalg.slogdet(cov_reg)
        if sign <= 0:
            return -np.inf
        inv = np.linalg.inv(cov_reg)
        x_mu = x - mean
        exponent = -0.5 * (x_mu.T @ inv @ x_mu)
        log_norm = -0.5 * (k * np.log(2*np.pi) + logdet)
        return log_norm + exponent

    def _log_bernoulli_pmf(self, x, p):
        """Compute log probability under Bernoulli distribution."""
        if p is None or x is None:
            return 0.0
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.sum(x * np.log(p) + (1 - x) * np.log(1 - p))

    def _log_emission_prob_for_distance(self, observation, distance):
        """
        Compute log emission probability for both states given a specific distance.
        
        Args:
            observation: tuple of (continuous_features, context_features)
            distance: one of 'near', 'moderate', 'distant'
        
        Returns:
            np.array: Log probabilities [P(obs|Host), P(obs|Foreign_distance)]
        """
        comp_vec, context_vec = observation
        log_probs = np.zeros(self.n_states)
        
        # State 0: Host (shared parameters)
        log_gauss_host = self._log_gaussian_pdf(comp_vec, self.host_mean, self.host_covar)
        log_bern_host = self._log_bernoulli_pmf(context_vec, self.host_bernoulli)
        log_probs[0] = log_gauss_host + self.context_weight * log_bern_host
        
        # State 1: Foreign (distance-specific parameters)
        if distance in self.foreign_means:
            log_gauss_foreign = self._log_gaussian_pdf(
                comp_vec, 
                self.foreign_means[distance], 
                self.foreign_covars[distance]
            )
            log_bern_foreign = self._log_bernoulli_pmf(
                context_vec, 
                self.foreign_bernoulli.get(distance)
            )
            log_probs[1] = log_gauss_foreign + self.context_weight * log_bern_foreign
        else:
            log_probs[1] = -np.inf
        
        return log_probs

    def train_supervised(self, host_comp, host_context, 
                         foreign_comp_by_dist, foreign_context_by_dist):
        """
        Train HMM with distance-specific foreign parameters.
        
        Args:
            host_comp: PCA features for host genes (N x n_features)
            host_context: Context features for host genes (N x n_context)
            foreign_comp_by_dist: dict of {distance: PCA features array}
            foreign_context_by_dist: dict of {distance: context features array}
        """
        self.n_features = host_comp.shape[1]
        if host_context is not None:
            self.n_context_features = host_context.shape[1]
        
        cov_scale = self.cov_scale
        
        # Train Host state (shared across all distances)
        self.host_mean = np.mean(host_comp, axis=0)
        self.host_covar = np.cov(host_comp, rowvar=False) * cov_scale
        self.host_covar += np.eye(self.n_features) * 1e-4  # Regularization
        if self.n_context_features and host_context is not None:
            self.host_bernoulli = np.mean(host_context, axis=0)
        
        print(f"[HMM] Host mean (first 3): {self.host_mean[:3]}")
        
        # Train Foreign state for each distance
        for dist in self.distances:
            if dist not in foreign_comp_by_dist:
                print(f"[HMM] Warning: No foreign data for distance '{dist}'")
                continue
            
            foreign_comp = foreign_comp_by_dist[dist]
            foreign_context = foreign_context_by_dist.get(dist)
            
            self.foreign_means[dist] = np.mean(foreign_comp, axis=0)
            self.foreign_covars[dist] = np.cov(foreign_comp, rowvar=False) * cov_scale
            self.foreign_covars[dist] += np.eye(self.n_features) * 1e-4
            
            if self.n_context_features and foreign_context is not None:
                self.foreign_bernoulli[dist] = np.mean(foreign_context, axis=0)
            
            # Diagnostic: distance from host mean
            dist_from_host = np.linalg.norm(self.host_mean - self.foreign_means[dist])
            print(f"[HMM] {dist} foreign: L2 distance from host = {dist_from_host:.4f}")

    def set_priors(self, host_count, total_foreign_count, foreign_prior_floor=0.3):
        """Set initial state probabilities."""
        total = max(1, host_count + total_foreign_count)
        host_ratio = host_count / total
        foreign_ratio = total_foreign_count / total
        
        priors = np.array([
            max(0.5, host_ratio),
            max(foreign_prior_floor, foreign_ratio)
        ])
        priors = priors / priors.sum()
        self.pi = priors
        
        print(f"[HMM] Priors: Host={self.pi[0]:.3f}, Foreign={self.pi[1]:.3f}")

    def _logsumexp(self, a):
        """Numerically stable log-sum-exp."""
        max_a = np.max(a)
        if np.isinf(max_a):
            return max_a
        return max_a + np.log(np.sum(np.exp(a - max_a)))

    def forward_log(self, observations, distance):
        """Forward algorithm for specific distance."""
        T = len(observations)
        log_alpha = np.zeros((T, self.n_states))
        
        log_emission_0 = self._log_emission_prob_for_distance(observations[0], distance)
        log_alpha[0] = np.log(self.pi + 1e-10) + log_emission_0
        
        log_A = np.log(self.A + 1e-10)
        for t in range(1, T):
            log_emission_t = self._log_emission_prob_for_distance(observations[t], distance)
            for j in range(self.n_states):
                log_alpha[t, j] = self._logsumexp(log_alpha[t-1] + log_A[:, j]) + log_emission_t[j]
        
        return log_alpha

    def backward_log(self, observations, distance):
        """Backward algorithm for specific distance."""
        T = len(observations)
        log_beta = np.zeros((T, self.n_states))
        
        log_A = np.log(self.A + 1e-10)
        for t in range(T-2, -1, -1):
            log_emission_next = self._log_emission_prob_for_distance(observations[t+1], distance)
            for i in range(self.n_states):
                term = log_A[i, :] + log_emission_next + log_beta[t+1]
                log_beta[t, i] = self._logsumexp(term)
        
        return log_beta

    def posterior_for_distance(self, observations, distance):
        """Compute posterior probabilities for a specific distance."""
        log_alpha = self.forward_log(observations, distance)
        log_beta = self.backward_log(observations, distance)
        log_gamma = log_alpha + log_beta
        
        if self.temperature != 1.0:
            log_gamma = log_gamma / self.temperature
        
        gamma = np.zeros_like(log_gamma)
        for t in range(len(observations)):
            log_norm = self._logsumexp(log_gamma[t])
            gamma[t] = np.exp(log_gamma[t] - log_norm)
        
        return gamma

    def posterior(self, observations, distance='auto'):
        """
        Compute posterior probabilities.
        
        Args:
            observations: List of (comp, context) tuples
            distance: 'auto' to select best distance per gene, or specific distance
        
        Returns:
            np.array: Posterior probabilities (T x n_states)
            str or list: Best distance(s) selected (if auto)
        """
        if distance != 'auto':
            return self.posterior_for_distance(observations, distance), distance
        
        # Auto mode: compute posteriors for all distances, select best
        all_posteriors = {}
        for dist in self.distances:
            if dist in self.foreign_means:
                all_posteriors[dist] = self.posterior_for_distance(observations, dist)
        
        if not all_posteriors:
            raise ValueError("No foreign parameters trained")
        
        # For each gene, select the distance with highest P(Foreign)
        T = len(observations)
        best_posteriors = np.zeros((T, self.n_states))
        best_distances = []
        
        for t in range(T):
            best_foreign_prob = -1
            best_dist = None
            best_post = None
            
            for dist, post in all_posteriors.items():
                if post[t, 1] > best_foreign_prob:
                    best_foreign_prob = post[t, 1]
                    best_dist = dist
                    best_post = post[t]
            
            best_posteriors[t] = best_post
            best_distances.append(best_dist)
        
        return best_posteriors, best_distances

    def viterbi(self, observations, distance='moderate'):
        """
        Viterbi algorithm for most likely state sequence.
        Uses specified distance for foreign emissions.
        """
        T = len(observations)
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)
        
        log_emission_0 = self._log_emission_prob_for_distance(observations[0], distance)
        delta[0] = np.log(self.pi + 1e-10) + log_emission_0
        
        log_A = np.log(self.A + 1e-10)
        for t in range(1, T):
            log_emission_t = self._log_emission_prob_for_distance(observations[t], distance)
            for j in range(self.n_states):
                prev_scores = delta[t-1] + log_A[:, j]
                best_prev = np.argmax(prev_scores)
                psi[t, j] = best_prev
                delta[t, j] = prev_scores[best_prev] + log_emission_t[j]
        
        path = np.zeros(T, dtype=int)
        path[T-1] = np.argmax(delta[T-1])
        for t in range(T-2, -1, -1):
            path[t] = psi[t+1, path[t+1]]
        
        return path

    def predict(self, observations, threshold=0.5, distance='auto'):
        """
        Predict states using posterior probability threshold.
        
        Returns:
            predictions: Array of predicted states
            best_distances: List of best-matching distances per gene
        """
        posteriors, best_distances = self.posterior(observations, distance=distance)
        predictions = (posteriors[:, 1] >= threshold).astype(int)
        return predictions, posteriors, best_distances


# Backward compatibility alias
HMM = DistanceAwareHMM

# State labels
STATE_LABELS = {0: "Host", 1: "Foreign"}

def get_state_name(state_id):
    """Get human-readable state name."""
    return STATE_LABELS.get(state_id, f"Unknown({state_id})")
