# Neural Networks (2-AIN-132/15), FMFI UK BA
# (c) Tomas Kuzma, Juraj Holas, Peter Gergel, Endre Hamerlik, Štefan Pócoš, Iveta Bečková 2017-2023

import itertools
import numpy as np
import random
from util import *

eps_hard_limit = 100



class Hopfield():

    def __init__(self, dim):
        self.dim = dim
        self.beta = None  # if beta is None: deterministic run, else stochastic run

        # counting
        self.reset_counters()
    def reset_counters(self):
        self.true_attractors = 0
        self.false_attractors = 0
        self.limit_cycles = 0
        self.final_states_or_cycles = dict()
        self.cycles = dict()

    def train(self, patterns):
        '''
        Compute weight matrix analytically
        '''
        self.patterns = patterns
        self.W = np.zeros((self.dim, self.dim))

        for pattern in self.patterns:
            pattern = np.array(pattern)
            self.W += np.outer(pattern, pattern)

        self.W /= len(patterns)
        np.fill_diagonal(self.W, 0)

    def energy(self, s):
        '''
        Compute energy for given state
        '''
        return -0.5 * ((self.W @ s) @ s)

    # synchronous dynamics (not implemented, not part of the exercise)
    def forward_all_neurons(self, s):
        '''
        Perform forward pass in synchronous dynamics - compute output of all neurons
        '''
        net = self.W @ s
        if self.beta is None:
            # Deterministic transition
            return np.where(net >= 0, 1, -1)
        else:
            # Stochastic transition (Output for each neuron is either -1 or 1!)
            prob = 1/(1 + np.exp(-self.beta * net))
            return np.where(net >= prob, 1, -1)
    def is_duplicate(self, s1, s2):
        if np.array_equal(s1, s2) or np.array_equal(s1, -s2):
            return True
        return False
    def is_true_attractor(self, s):
        for pattern in self.patterns:
            if np.array_equal(pattern, s):
                return True
            elif np.array_equal(pattern, -s):
                return True
        return False

    def is_even_cycle(self, S):
        current = S[-1]
        for i in range(len(S) - 1):
            previous = S[i]
            if np.array_equal(current, previous):
                return True

        return False
    def update_attractors(self, s):
        if self.is_true_attractor(s):
            self.true_attractors += 1
        else:
            self.false_attractors += 1
        self.update_final_states_attractors(s)


    def update_final_states_attractors(self, s):
        merged = False
        for state, counter in self.final_states_or_cycles.items():
            state = np.array(state)
            if self.is_duplicate(state, s):
                self.final_states_or_cycles[tuple(state)] += 1
                merged = True
        if not merged:
            self.final_states_or_cycles[tuple(s)] = 1

    def update_final_states_cycles(self, S):
        merged = False
        s_a = S[-1]
        # for state, counter in self.final_states_or_cycles.items():
        for other_cycle, counter in self.cycles.items():
            # state = np.array(state)
            s_other_cycle = other_cycle[-1]
            for cycle_idx in range(0, len(S) - 1):
                s = S[cycle_idx]
                if np.array_equal(s_other_cycle, s):
                    self.cycles[other_cycle] += 1
                    merged = True
                    break
        if not merged:
            self.cycles[tuple([tuple(S[index]) for index in range(len(S))])] = 1


    # not implemented properly, modify for correct functioning (not part of the exercise)
    def run_sync(self, x, beta_s=None, beta_f=None, row=1, rows=1, trace=False, console_print=False):
        '''
        Run model in synchronous dynamics. One input vector x will produce
        series of outputs (states) s_t.
        '''
        s = x.copy()
        e = self.energy(s)
        S = np.array([s])
        E = np.array([e])
        title = 'Running: synchronous {}'.format('stochastic' if beta_s is not None else 'deterministic')

        for ep in range(eps_hard_limit): # "enless" loop
            ## Compute new state for all neurons

            if beta_s is None:
                # Deterministic -> no beta
                self.beta = None
                if console_print:
                    print('Ep {:2d}/{:2d}:  deterministic'.
                          format(ep + 1, eps_hard_limit))
            else:
                # Stochastic -> schedule for beta (or temperature)
                self.beta = beta_s * ( (beta_f/beta_s) ** (ep/(eps_hard_limit-1)))
                if console_print:
                    print('Ep {:2d}/{:2d}:  stochastic, beta = 1/T = {:7.4f}'.
                          format(ep + 1, eps_hard_limit, self.beta))

            s = self.forward_all_neurons(s)
            e = self.energy(s)
            S = np.append(S, np.array([s]), axis=0)
            E = np.append(E, np.array([e]), axis=0)
            # Terminate deterministically when stuck in a local/global minimum (loops generally don't occur)
            if self.beta is None:
                is_fixed_point_reached = np.array_equal(self.forward_all_neurons(s), s)
                if is_fixed_point_reached:
                    self.update_attractors(s)
                    if console_print:
                        print('Found fixed point. '
                              'Reached local/global minimum after {} episode{}, terminating.'.
                              format(ep + 1, 's' if ep > 0 else ''))
                    break
                is_even_cycle_reached  = self.is_even_cycle(S)
                if is_even_cycle_reached:
                    self.update_final_states_cycles(S)
                    if console_print:
                        print('Found even cycle. Reached local/global'
                              ' minimum after {} episode{}, terminating.'.
                              format( ep + 1,'s' if ep > 0 else ''))
                    self.limit_cycles += 1
                    break

            if trace:
                plot_state(s, energys=E, index=None, max_eps=4, row=row, rows=rows, title=title, block=False)
                redraw()

            ## Detect termination criterion
            # if [fixed point is reached] or [cycle is reached]:
            #     return S, E

        return S, E # if eps run out


