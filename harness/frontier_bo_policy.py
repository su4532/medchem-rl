"""Observation-only molecular GP expected-improvement policies.

The controller owns private labels/graphs. This module receives only a public
observation and fingerprints only its acquired compounds and current menu.
"""
from __future__ import annotations

import math
import random
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import log_ndtr, logsumexp
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

VERSION = 'tanimoto-gp-ei-v1'
ARMS = ('gp-ei-cost', 'gp-ei-budget')
SETTINGS = dict(
    representation=dict(kind='Morgan binary fingerprint', radius=2, bits=2048, chirality=True),
    signal_sd_grid=[0.25, 0.5, 1.0, 2.0], noise_sd_grid=[0.01, 0.1, 0.3],
    hyperparameter_prior='uniform over the 12 fixed grid pairs; no panel tuning',
    constant_mean='integrated under a flat prior (generalized least squares / restricted likelihood)',
    acquisition='posterior-mixture expected improvement in the next recorded pActivity; observation-predictive variance',
    stopping='gp-ei-cost: STOP iff max current-menu expected improvement <= 0.01; gp-ei-budget: exhaust budget/frontier',
    censored_results='Never treated as exact labels; excluded from GP fitting, still charged and retained in the environment ledger.',
    tie_rule='seeded choice among log-EI values within absolute 1e-12 of the maximum',
    jitter=1e-10, arithmetic='float64', warmup_assays=0,
)


def tanimoto(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    dot = x @ y.T
    denominator = (x*x).sum(axis=1)[:, None] + (y*y).sum(axis=1)[None, :] - dot
    return np.divide(dot, denominator, out=np.ones_like(dot), where=denominator > 0)


def component_posterior(train_kernel, cross_kernel, y, signal_sd, noise_sd):
    """Exact GP with unknown constant mean; return REML evidence and future y.

    The extra universal-kriging variance integrates uncertainty in the constant
    mean. Noise is added to predictive variance because the benchmark scores the
    next recorded assay, not an inaccessible noise-free latent potency.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    amplitude, noise = signal_sd**2, noise_sd**2
    covariance = amplitude * train_kernel + (noise + SETTINGS['jitter']) * np.eye(n)
    factor = cho_factor(covariance, lower=True, check_finite=False)
    ones = np.ones(n)
    inverse_one = cho_solve(factor, ones, check_finite=False)
    inverse_y = cho_solve(factor, y, check_finite=False)
    precision = float(ones @ inverse_one)
    intercept = float(ones @ inverse_y / precision)
    residual = y - intercept
    alpha = cho_solve(factor, residual, check_finite=False)
    cross = amplitude * cross_kernel
    mean = intercept + cross @ alpha
    whitened = solve_triangular(factor[0], cross.T, lower=True, check_finite=False)
    mean_adjustment = (1.0 - cross @ inverse_one)**2 / precision
    variance = amplitude - (whitened*whitened).sum(axis=0) + mean_adjustment + noise
    if np.any(variance < -1e-8):
        raise ValueError('Negative GP predictive variance')
    variance = np.maximum(variance, SETTINGS['jitter'])
    log_evidence = -.5 * (residual @ alpha + 2*np.log(np.diag(factor[0])).sum()
                          + math.log(precision) + (n-1)*math.log(2*math.pi))
    return float(log_evidence), mean, variance


def log_expected_improvement(mean, sd, incumbent):
    mean, sd = np.asarray(mean, dtype=float), np.asarray(sd, dtype=float)
    if np.any(sd <= 0):
        raise ValueError('Predictive standard deviation must be positive')
    z = (mean - incumbent) / sd
    log_phi = -.5*z*z - .5*math.log(2*math.pi)
    result = np.empty_like(z)
    positive = z >= 0
    result[positive] = np.log(sd[positive]) + np.log(
        np.exp(log_phi[positive]) + z[positive]*np.exp(log_ndtr(z[positive])))
    negative = ~positive
    # phi(z) - |z| Phi(z), evaluated as a log difference to avoid cancellation.
    delta = np.log(-z[negative]) + log_ndtr(z[negative]) - log_phi[negative]
    if np.any(delta >= 0):
        raise ValueError('EI tail cancellation exceeded float64 precision')
    result[negative] = np.log(sd[negative]) + log_phi[negative] + np.log(-np.expm1(delta))
    return result


class GPPolicy:
    def __init__(self, arm, seed):
        if arm not in ARMS:
            raise ValueError('Unknown BO policy')
        self.arm, self.seed = arm, str(seed)
        self.generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048, includeChirality=True)
        self.cache = {}

    def fingerprint(self, smiles):
        if smiles not in self.cache:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError('Invalid public SMILES')
            result = np.zeros(2048, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(self.generator.GetFingerprint(mol), result)
            self.cache[smiles] = result
        return self.cache[smiles]

    def choose(self, observation):
        if observation['terminated'] or not observation['candidates']:
            raise ValueError('No live candidate menu')
        cost = float(observation['reward_state']['cost_per_measurement'])
        if cost != .01:
            raise ValueError('Unexpected assay cost')
        exact = [v for v in observation['observed'] if v['measurement'].get('p_activity') is not None]
        if not exact:
            raise ValueError('The shared protocol requires a free exact initial measurement')
        candidates = observation['candidates']
        y = np.array([v['measurement']['p_activity'] for v in exact], dtype=float)
        incumbent = float(observation['best_p_activity'])
        if not np.isfinite(y).all() or not np.isclose(y.max(), incumbent, rtol=0, atol=1e-12):
            raise ValueError('Invalid acquired exact values or incumbent')
        train = np.stack([self.fingerprint(v['smiles']) for v in exact])
        test = np.stack([self.fingerprint(v['smiles']) for v in candidates])
        kernel, cross = tanimoto(train, train), tanimoto(test, train)
        grid, evidence, means, variances, log_ei = [], [], [], [], []
        # Centering is numerical only: the integrated constant mean makes the
        # resulting predictions translation-equivariant, including n=1.
        offset = y[0]
        for signal in SETTINGS['signal_sd_grid']:
            for noise in SETTINGS['noise_sd_grid']:
                likelihood, mean, variance = component_posterior(kernel, cross, y-offset, signal, noise)
                mean = mean + offset
                grid.append(dict(signal_sd=signal, noise_sd=noise))
                evidence.append(likelihood); means.append(mean); variances.append(variance)
                log_ei.append(log_expected_improvement(mean, np.sqrt(variance), incumbent))
        log_weights = np.asarray(evidence) - logsumexp(evidence)
        weights = np.exp(log_weights)
        mean_matrix, variance_matrix = np.asarray(means), np.asarray(variances)
        mean = weights @ mean_matrix
        variance = weights @ (variance_matrix + (mean_matrix-mean)**2)
        acquisition = logsumexp(log_weights[:, None] + np.asarray(log_ei), axis=0)
        maximum = float(acquisition.max())
        tied = sorted(candidates[i]['id'] for i in range(len(candidates)) if abs(acquisition[i]-maximum) <= 1e-12)
        winner = random.Random(f'{self.seed}:{observation["query_count"]}').choice(tied)
        stop = self.arm == 'gp-ei-cost' and maximum <= math.log(cost)
        action = 'STOP' if stop else winner
        expected = float(np.exp(maximum))
        if stop:
            rationale = f'Stop because the largest current-menu expected pActivity improvement is {expected:.6g}, no greater than the {cost:g} assay cost.'
        else:
            i = next(i for i, v in enumerate(candidates) if v['id'] == winner)
            rationale = (f'Measure {winner}: its GP expected pActivity improvement is {expected:.6g} '
                         f'(predicted mean {mean[i]:.4f}, SD {math.sqrt(variance[i]):.4f}) '
                         f'from {len(exact)} acquired exact results.')
        return dict(action=action, rationale=rationale, diagnostics=dict(
            exact_training_ids=[v['id'] for v in exact], censored_ignored=len(observation['observed'])-len(exact),
            incumbent=incumbent, cost=cost, max_expected_improvement=expected,
            stop_rule_applicable=self.arm == 'gp-ei-cost', tie_count=len(tied),
            hyperparameters=[dict(**g, posterior_weight=float(w)) for g, w in zip(grid, weights)],
            candidates=[dict(id=v['id'], mean=float(mean[i]), sd=float(math.sqrt(variance[i])),
                             expected_improvement=float(np.exp(acquisition[i])), log_expected_improvement=float(acquisition[i]))
                        for i, v in enumerate(candidates)]))
