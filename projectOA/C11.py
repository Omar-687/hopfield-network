#!/usr/bin/python3

# Neural Networks (2-AIN-132/15), FMFI UK BA
# (c) Tomas Kuzma, Juraj Holas, Peter Gergel, Endre Hamerlik, Štefan Pócoš, Iveta Bečková 2017-2023

import numpy as np
import random
from hopfield import Hopfield
from util import *
import matplotlib.pyplot as plt
from collections import Counter
from tqdm import trange
def merge_dictionaries(dict1, dict2):
    merged_dictionary = {**dict1, **dict2}
    return merged_dictionary
def initialization(dataset, n=-1):
    # 1. Load data
    patterns, dim = prepare_data(dataset)
    patterns = np.array(patterns)
    # 2. Select a subset of patterns (optional)
    if n > 0:
        patterns = patterns[:n]
    # count = len(patterns)

    ## 3. Train the model
    model = Hopfield(dim)
    model.train(patterns)
    return patterns, dim, model
def noise_correcting_recall_test(dataset, letters):
    patterns, dim, model = initialization(dataset)
    k = [0, 7, 14, 21]
    plot_states(patterns, 'Training patterns of {} dataset.'.format(dataset))

    for letter_index, letter in enumerate(letters):
        print('Corrupting letter {}.'.format(letter))
        S_dict, E_dict = dict(), dict()
        corrupted_inputs = []
        for noise in k:
            ## 4. Generate an input
            # corrupted input
            input = patterns[letter_index].copy()
            flip_indices = np.random.choice(dim, noise, replace=False)
            input[flip_indices] *= -1
            corrupted_inputs.append(input.copy())
            ## 5. Run the model
            S_dict[noise], E_dict[noise] = model.run_sync(input, rows=2, row=2)
        plot_states(corrupted_inputs, 'Corrupted input pattern (noises: {}).'.format(k), block=True)

        my_plot(energys_per_noise=E_dict, states_per_noise=S_dict,
                letters=letters, noises=k, patterns=patterns,
                chosen_letter_pattern=list(letter))




def network_dynamics_test(model,
                          num_of_input_patterns=10000,
                          final_num=10,
                          plot=True,
                          console_print=False,
                          are_binary_random_input_patterns=True,
                          noise=0):
    model.reset_counters()

    ## 4. Generate an input
    # a) random binary pattern
    inputs = 2 * (np.random.rand(num_of_input_patterns, model.dim) > 0.5) - 1
    for input_pattern_index in range(num_of_input_patterns):
        if are_binary_random_input_patterns:
            input = inputs[input_pattern_index, :]
            model.run_sync(input, rows=2, row=2, trace=False, console_print=console_print)
        else:
            ## 4. Generate an input
            # b) corrupted pattern
            input = random.choice(model.patterns.copy())
            flip_indices = np.random.choice(model.dim, noise, replace=False)
            if len(flip_indices) > 0:
                input[flip_indices] *= -1
            ## 5. Run the model
            model.run_sync(input, rows=2, row=2, trace=False, console_print=console_print)



    print('True Attractors = {}, '
          'False Attractors = {}, '
          'Limit Cycles = {}'.
          format(model.true_attractors,
                 model.false_attractors,
                 model.limit_cycles))
    if plot:

        counter = Counter(merge_dictionaries(model.final_states_or_cycles,model.cycles))
        # Get the final_num most common states with their frequencies
        most_common_states = counter.most_common(final_num)
        states_or_cycles_list = []
        frequencies = []
        for state_or_cycle, frequency in most_common_states:
            states_or_cycles_list.append(state_or_cycle)
            frequencies.append(frequency)
        my_plot_states(S=states_or_cycles_list, F=frequencies, image_rows=4, image_columns=6,title= f'{final_num} Most Frequent Final States or Cycles.')
        # plot_states(np.array(states_list), f'{final_num} Most Frequent Final States or Cycles.')
def more_patterns_network_test(dataset, n_random_input_patterns=10000, plot=False, noises=[0, 7, 14, 21]):
    patterns, dim, model = initialization(dataset)
    plot_states(patterns, 'Training patterns of {} dataset.'.format(dataset))
    n_patterns = np.arange(1, len(patterns) + 1, 1)
    recall_success_rates = dict()
    for noise in noises:
        arr = np.array([])
        print()
        print('Noise = ', noise)
        for pattern_num in n_patterns:
            print('Training on {} pattern{}.'.format(pattern_num,'s' if pattern_num > 1 else ''))
            patterns, dim, model = initialization(dataset, pattern_num)
            network_dynamics_test(model=model, num_of_input_patterns=n_random_input_patterns,plot=plot, are_binary_random_input_patterns=False, noise=noise)
            print('----------------')

            success_rate = (model.true_attractors / n_random_input_patterns) * 100
            arr = np.append(arr, success_rate)
        recall_success_rates[noise] = arr.copy()
    plot_success_rate_of_recall(n_patterns, recall_success_rates, noises=noises)




# plot_states([input], 'Random/corrupted input', block=False)


# dataset, letters  = 'letters2.txt',['A', 'B', 'X', 'O']
dataset, letters = 'letters.txt', ['X', 'H', 'O', 'Z']
dataset_large = 'large_letters.txt'

patterns, dim, model = initialization(dataset)
print('Noise correcting recall test')
print()
noise_correcting_recall_test(dataset, letters)
print('-----------------')
print('Network dynamics')
print()
network_dynamics_test(model)
print('-----------------')
print('More patterns network test')
print()
# more_patterns_network_test takes circa 1 minute to finish
more_patterns_network_test(dataset_large)


