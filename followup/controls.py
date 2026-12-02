"""Relation-free and residual-assignment controls with no gold/prototype inputs."""
import hashlib
import numpy as np

from pilot.scoring import rank


FAMILIES = ('no_graph', 'real', 'unrelated', 'shrinkage', 'shuffled_residuals')
COMPARATORS = ('unrelated', 'shrinkage', 'shuffled_residuals')


def shrinkage(text, nonempty, weight=.25):
    out = np.array(text, copy=True)
    out[nonempty] = (1 - weight) * text[nonempty] + weight * np.mean(text)
    return out


def residual_permutation(text, residual, frequencies, in_cohort, nonempty, document_id, seed):
    order = rank(text)
    positions = np.empty(len(text), dtype=int)
    positions[order] = np.arange(1, len(text) + 1)
    bands = np.where(positions <= 200, 0, np.where(positions <= 500, 1, 2))
    frequency_band = np.where(frequencies == 0, 0, np.where(frequencies <= 50, 1, 2))
    keys = bands * 6 + frequency_band * 2 + np.asarray(in_cohort, dtype=int)
    out = np.array(residual, copy=True)
    eligible = np.flatnonzero(nonempty)
    unshuffled = singleton_cells = cells = 0
    for key in sorted(set(keys[eligible])):
        members = eligible[keys[eligible] == key]
        cells += 1
        state = int(hashlib.sha256(f'{seed}:{document_id}:{int(key)}'.encode()).hexdigest()[:16], 16)
        permuted = np.random.default_rng(state).permutation(members)
        out[members] = residual[permuted]
        unshuffled += int(np.sum(members == permuted))
        singleton_cells += int(len(members) == 1)
    out[~nonempty] = residual[~nonempty]
    return out, {'cells': cells, 'singleton_cells': singleton_cells,
                 'eligible_concepts': len(eligible), 'unchanged_assignments': unshuffled,
                 'empty_neighbour_concepts': int(np.sum(~nonempty))}
