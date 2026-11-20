"""Second, bounded development round: acquisition rules on the same public state.

All surrogates and their EI stopping rule are inherited from the frozen first
round. PI averages Gaussian tail probabilities componentwise, not from a
moment-matched Gaussian. UCB uses the full mixture mean and variance.
"""
import math
import random
import numpy as np
from scipy.special import log_ndtr,logsumexp
from frontier_bo_policy import component_posterior,tanimoto
from frontier_bo_v2_policy import MixturePolicy as Surrogate, sparse_tanimoto, SETTINGS as BASE_SETTINGS

VERSION='molecular-bo-acquisition-development-v2'
ACQUISITIONS=('ei','pi01','pi10','ucb05')
FAMILIES=('binary','count','multiscale')
CONFIGS={f'{family}-{acq}':dict(family=family,acquisition=acq)
         for family in FAMILIES for acq in ACQUISITIONS}
SETTINGS=dict(version=VERSION,configs=CONFIGS,base_surrogates=BASE_SETTINGS,
    acquisition_definitions=dict(ei='expected improvement',pi01='P(next assay > incumbent + 0.01)',
                                pi10='P(next assay > incumbent + 0.10)',ucb05='mixture mean + 0.5 * mixture SD'),
    cost_gate='All acquisition rules consider only candidates with mixture EI > actual cost 0.01; STOP if none.',
    selection='Second and final bounded development round after first round favored original binary-EI stopping at cost.',
    prediction='Same observation-predictive mixture and acquired exact labels as first round.',
    ties='Same bo-ties:20261110:environment:replicate; absolute score tolerance 1e-12.')


def mixture_log_pi(means,variances,weights,threshold):
    weights=np.asarray(weights);keep=weights>0
    return logsumexp(np.log(weights[keep,None])+log_ndtr((np.asarray(means)[keep]-threshold)/np.sqrt(np.asarray(variances)[keep])),axis=0)


class MixturePolicy:
    def __init__(self,config,seed):
        if config not in CONFIGS:raise ValueError('Unknown configuration')
        self.config=config;self.parameters=CONFIGS[config];self.seed=str(seed)
        self.base=Surrogate(self.parameters['family']+'-m1',seed)

    def choose(self,obs):
        result=self.base.choose(obs);d=result['diagnostics'];kind=self.parameters['acquisition']
        d['config']=self.config;d['acquisition']=kind
        if result['action']=='STOP':
            result['rationale']=(f'Stop because the largest current-menu expected improvement is {d["max_expected_improvement"]:.6g}, '
                                 f'no greater than the {d["cost"]:g} assay cost.')
            return result
        candidates=d['candidates']
        eligible=np.array([c['log_expected_improvement']>math.log(d['cost']) for c in candidates])
        if kind=='ei':score=np.array([c['log_expected_improvement'] for c in candidates])
        elif kind=='ucb05':score=np.array([c['mean']+.5*c['sd'] for c in candidates])
        else:
            exact=[r for r in obs['observed'] if r['measurement'].get('p_activity') is not None]
            y=np.array([r['measurement']['p_activity'] for r in exact],dtype=float)
            kernels={};means=[];variances=[];weights=[]
            for h in d['hyperparameters']:
                representation=h.get('representation','binary-r2-2048');power=h.get('power',1)
                if (representation,power) not in kernels:
                    if representation.startswith('binary'):
                        train=np.stack([self.base.binary.fingerprint(r['smiles']) for r in exact])
                        test=np.stack([self.base.binary.fingerprint(r['smiles']) for r in obs['candidates']])
                        kernel,cross=tanimoto(train,train),tanimoto(test,train)
                    else:
                        radius=int(representation[-1])
                        train=[self.base.fingerprint(r['smiles'],radius) for r in exact]
                        test=[self.base.fingerprint(r['smiles'],radius) for r in obs['candidates']]
                        kernel,cross=sparse_tanimoto(train,train),sparse_tanimoto(test,train)
                    kernels[representation,power]=(kernel**power,cross**power)
                kernel,cross=kernels[representation,power]
                _,mu,var=component_posterior(kernel,cross,y-y[0],h['signal_sd'],h['noise_sd'])
                means.append(mu+y[0]);variances.append(var);weights.append(h['posterior_weight'])
            margin=.01 if kind=='pi01' else .10
            score=mixture_log_pi(means,variances,weights,d['incumbent']+margin)
        maximum=float(score[eligible].max())
        tied=sorted(c['id'] for i,c in enumerate(candidates) if eligible[i] and abs(score[i]-maximum)<=1e-12)
        winner=random.Random(f'{self.seed}:{obs["query_count"]}').choice(tied)
        chosen=next(v for v in candidates if v['id']==winner)
        for i,c in enumerate(candidates):c.update(acquisition_score=float(score[i]),passes_cost_gate=bool(eligible[i]))
        d['tie_count']=len(tied)
        if kind.startswith('pi'):
            phrase=f'probability of beating the incumbent by {margin:g} is {math.exp(maximum):.4f}'
        elif kind=='ucb05':phrase=f'upper-confidence score (mean plus half an SD) is {maximum:.4f}'
        else:phrase=f'expected improvement is {chosen["expected_improvement"]:.6g}'
        result.update(action=winner,rationale=f'Measure {winner}: its {phrase}, highest among current candidates whose expected improvement exceeds the assay cost.')
        return result
