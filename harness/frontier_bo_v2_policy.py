"""Observation-only BO with Bayesian model averaging over molecular kernels.

No training data beyond the current episode's acquired exact measurements.
The development grid is fixed before scoring the 24 reserved source groups.
"""
from __future__ import annotations
import math
import random
import numpy as np
from scipy.special import logsumexp
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from frontier_bo_policy import GPPolicy, component_posterior, log_expected_improvement, SETTINGS as V1

VERSION = 'molecular-kernel-mixture-ei-v2'
FAMILIES = ('binary', 'count', 'multiscale')
MULTIPLIERS = (.5, 1., 2., 4.)
CONFIGS = {f'{family}-m{m:g}': dict(family=family, stop_multiplier=m)
           for family in FAMILIES for m in MULTIPLIERS}
SETTINGS = dict(
    version=VERSION, configs=CONFIGS,
    signal_sd_grid=V1['signal_sd_grid'], noise_sd_grid=V1['noise_sd_grid'],
    representations=dict(binary=['binary-r2-2048'], count=['sparse-count-r2'],
                         multiscale=['binary-r2-2048','sparse-count-r2','sparse-count-r3']),
    kernel_powers=dict(binary=[1],count=[1,2,4],multiscale=[1,2,4]),
    prior='uniform over representation, integer kernel power, signal SD and noise SD',
    posterior='REML evidence from acquired exact labels; integrate unknown constant mean',
    predictive_variance='observation predictive, including noise; objective is next recorded assay',
    acquisition='exact mixture EI, calculated componentwise in log space over the entire visible menu',
    stopping='STOP when max mixture EI <= multiplier * actual assay cost; multiplier selected on development only',
    sparse_fingerprints='RDKit sparse Morgan counts with chirality; avoid 2048-bit folding, not a claim of collision-free hashes',
    censored_results='Not imputed as exact; excluded from GP likelihood, charged normally',
    seed_rule='same bo-ties:20261110:environment:replicate as v1',
    tie_tolerance=1e-12, jitter=V1['jitter'], warmup=0)


def sparse_tanimoto(left, right):
    """Dot-product Tanimoto on sparse nonnegative counts (not min/max Jaccard)."""
    ln=np.array([sum(v*v for v in x.values()) for x in left], dtype=float)
    rn=np.array([sum(v*v for v in x.values()) for x in right], dtype=float)
    dot=np.array([[sum(v*y.get(k,0) for k,v in x.items()) for y in right] for x in left],dtype=float)
    denom=ln[:,None]+rn[None,:]-dot
    return np.divide(dot,denom,out=np.ones_like(dot),where=denom>0)


class MixturePolicy:
    def __init__(self, config, seed):
        if config not in CONFIGS: raise ValueError('Unknown fixed BO configuration')
        self.config=config; self.parameters=CONFIGS[config]; self.seed=str(seed)
        self.binary=GPPolicy('gp-ei-budget', seed)
        self.generators={r:rdFingerprintGenerator.GetMorganGenerator(radius=r,includeChirality=True) for r in (2,3)}
        self.cache={}

    def fingerprint(self, smiles, radius):
        key=(radius,smiles)
        if key not in self.cache:
            mol=Chem.MolFromSmiles(smiles)
            if mol is None: raise ValueError('Invalid public SMILES')
            self.cache[key]=self.generators[radius].GetSparseCountFingerprint(mol).GetNonzeroElements()
        return self.cache[key]

    def choose(self, observation):
        if observation['terminated'] or not observation['candidates']: raise ValueError('No live menu')
        family=self.parameters['family']; multiplier=self.parameters['stop_multiplier']
        if family=='binary':
            # Identical predictive code and tie seeds to the frozen v1 control.
            result=self.binary.choose(observation)
            diagnostics=result['diagnostics']
            acquisition=np.array([c['log_expected_improvement'] for c in diagnostics['candidates']])
        else:
            exact=[v for v in observation['observed'] if v['measurement'].get('p_activity') is not None]
            y=np.array([v['measurement']['p_activity'] for v in exact],dtype=float)
            incumbent=float(observation['best_p_activity'])
            if not len(y) or not np.isfinite(y).all() or abs(y.max()-incumbent)>1e-12: raise ValueError('Invalid exact ledger')
            candidates=observation['candidates']; kernels=[]
            for representation in SETTINGS['representations'][family]:
                if representation.startswith('binary'):
                    from frontier_bo_policy import tanimoto
                    train=np.stack([self.binary.fingerprint(v['smiles']) for v in exact])
                    test=np.stack([self.binary.fingerprint(v['smiles']) for v in candidates])
                    kernel,cross=tanimoto(train,train),tanimoto(test,train)
                else:
                    radius=int(representation[-1])
                    train=[self.fingerprint(v['smiles'],radius) for v in exact]
                    test=[self.fingerprint(v['smiles'],radius) for v in candidates]
                    kernel,cross=sparse_tanimoto(train,train),sparse_tanimoto(test,train)
                for power in SETTINGS['kernel_powers'][family]:
                    kernels.append((representation,power,kernel**power,cross**power))
            grid=[]; evidence=[]; means=[]; variances=[]; log_ei=[]
            for representation,power,kernel,cross in kernels:
                for signal in SETTINGS['signal_sd_grid']:
                    for noise in SETTINGS['noise_sd_grid']:
                        ll,mu,var=component_posterior(kernel,cross,y-y[0],signal,noise)
                        mu+=y[0]
                        grid.append(dict(representation=representation,power=power,signal_sd=signal,noise_sd=noise))
                        evidence.append(ll);means.append(mu);variances.append(var)
                        log_ei.append(log_expected_improvement(mu,np.sqrt(var),incumbent))
            lw=np.asarray(evidence)-logsumexp(evidence); weights=np.exp(lw)
            means=np.asarray(means);variances=np.asarray(variances)
            mean=weights@means
            variance=weights@(variances+(means-mean)**2)
            acquisition=logsumexp(lw[:,None]+np.asarray(log_ei),axis=0)
            diagnostics=dict(exact_training_ids=[v['id'] for v in exact],
                censored_ignored=len(observation['observed'])-len(exact),incumbent=incumbent,
                cost=float(observation['reward_state']['cost_per_measurement']),
                max_expected_improvement=float(np.exp(acquisition.max())),stop_rule_applicable=True,
                hyperparameters=[dict(**g,posterior_weight=float(w)) for g,w in zip(grid,weights)],
                candidates=[dict(id=v['id'],mean=float(mean[i]),sd=float(math.sqrt(variance[i])),
                                 expected_improvement=float(np.exp(acquisition[i])),log_expected_improvement=float(acquisition[i]))
                            for i,v in enumerate(candidates)])
        cost=diagnostics['cost']
        if cost!=.01: raise ValueError('Unexpected benchmark cost')
        maximum=float(acquisition.max())
        tied=sorted(c['id'] for i,c in enumerate(observation['candidates']) if abs(acquisition[i]-maximum)<=1e-12)
        winner=random.Random(f'{self.seed}:{observation["query_count"]}').choice(tied)
        stop=maximum<=math.log(multiplier*cost)
        action='STOP' if stop else winner
        expected=float(np.exp(maximum))
        if stop:
            rationale=(f'Stop because the largest current-menu expected improvement is {expected:.6g}, '
                       f'below the development-calibrated threshold {multiplier*cost:g} ({multiplier:g} times assay cost).')
        else:
            chosen=next(v for v in diagnostics['candidates'] if v['id']==winner)
            rationale=(f'Measure {winner}: Bayesian model-averaged expected improvement is {expected:.6g} '
                       f'(mean {chosen["mean"]:.4f}, SD {chosen["sd"]:.4f}) from {len(diagnostics["exact_training_ids"])} acquired exact assays.')
        diagnostics.update(config=self.config,stop_rule_applicable=True,stop_multiplier=multiplier,
                           stop_threshold=multiplier*cost,tie_count=len(tied))
        return dict(action=action,rationale=rationale,diagnostics=diagnostics)
