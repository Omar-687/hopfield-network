# Neural Networks (2-AIN-132/15), FMFI UK BA
# (c) Tomas Kuzma, Juraj Holas, Peter Gergel, Endre Hamerlik, Štefan Pócoš, Iveta Bečková 2017-2023
import math

import matplotlib
matplotlib.use('TkAgg') # fixme if plotting doesn`t work (try 'Qt5Agg' or 'Qt4Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import numpy as np
import atexit
import os
import time
import functools



## Utilities

def from_chars_input_prepare_data(filename):
    patterns = []
    with open(filename) as f:
        count, width, height = [int(x) for x in f.readline().split()] # header
        dim = width*height

        for _ in range(count):
            f.readline() # skip empty line
            x = np.empty((height, width))
            for row in range(height):
                x[row,:] = np.array(list(f.readline().strip())) == '#'
            patterns.append(2*x.flatten()-1) # flatten to 1D vector, rescale {0,1} -> {-1,+1}

    util_setup(width, height)
    return patterns, dim
def from_integers_input_prepare_data(filename):
    patterns = []
    dim = 0
    with open(filename) as f:
        count = int(f.readline().split()[0])
        height, width = [int(x) for x in f.readline().split()]
        dim += height * width
        for pattern in range(count):
            x = np.empty((height, width))
            for row in range(height):
                x[row,:] = np.array(f.readline().split()).astype(int)
            patterns.append(x.flatten())
            f.readline()
    util_setup(width, height)
    return patterns, dim



def vector(array, row_vector=False):
    '''
    Construts a column vector (i.e. matrix of shape (n,1)) from given array/numpy.ndarray, or row
    vector (shape (1,n)) if row_vector = True.
    '''
    v = np.array(array)
    if np.squeeze(v).ndim > 1:
        raise ValueError('Cannot construct vector from array of shape {}!'.format(v.shape))
    return v.reshape((1, -1) if row_vector else (-1, 1))


def add_bias(X):
    '''
    Add bias term to vector, or to every (column) vector in a matrix.
    '''
    if X.ndim == 1:
        return np.concatenate((X, [1]))
    else:
        pad = np.ones((1, X.shape[1]))
        return np.concatenate((X, pad), axis=0)


def timeit(func):
    '''
    Profiling function to measure time it takes to finish function.
    Args:
        func(*function): Function to meassure
    Returns:
        (*function) New wrapped function with meassurment
    '''
    @functools.wraps(func)
    def newfunc(*args, **kwargs):
        start_time = time.time()
        out = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        print('Function [{}] finished in {:.3f} s'.format(func.__name__, elapsed_time))
        return out
    return newfunc



## Interactive drawing

def clear():
    plt.clf()


def interactive_on():
    plt.ion()
    plt.show(block=False)
    time.sleep(0.1)


def interactive_off():
    plt.ioff()
    plt.close()


def redraw():
    # plt.gcf().canvas.draw()   # fixme: uncomment if interactive drawing does not work
    plt.waitforbuttonpress(timeout=0.001)
    time.sleep(0.001)


def keypress(e):
    if e.key in {'q', 'escape'}:
        os._exit(0) # unclean exit, but exit() or sys.exit() won't work
    if e.key in {' ', 'enter'}:
        plt.close() # skip blocking figures


def use_keypress(fig=None):
    if fig is None:
        fig = plt.gcf()
    fig.canvas.mpl_connect('key_press_event', keypress)


## Non-blocking figures still block at end
def finish():
    plt.show(block=True) # block until all figures are closed


atexit.register(finish)



## Plotting
palette = ['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00','#ffff33','#a65628','#f781bf','#999999']

width  = None
height = None

def util_setup(w, h):
    global width, height
    width  = w
    height = h

def plot_state(s, energys=None, index=None,
               max_eps=None, rows=1, row=1, size=2, aspect=2, title=None, block=True):
    if plot_state.fig is None:
        plot_state.fig = plt.figure(figsize=(size,size*rows) if energys is None else ((1+aspect)*size,size*rows))
        use_keypress(plot_state.fig)

        gs = gridspec.GridSpec(rows, 2, width_ratios=[1, aspect])
        plot_state.grid = {(r,c): plt.subplot(gs[r,c]) for r in range(rows) for c in range(2 if energys else 1)}

        plt.subplots_adjust()
        plt.tight_layout()

    plot_state.fig.show() # foreground, swith plt.(g)cf

    ax = plot_state.grid[row-1,0]
    ax.clear()
    ax.set_title('State')
    ax.imshow(s.reshape((height, width)), cmap='gray', interpolation='nearest', vmin=-1, vmax=+1)
    ax.set_xticks([])
    ax.set_yticks([])

    if index:
        ax.scatter(index%width, index//width, s=150)

    if energys is not None:
        ax = plot_state.grid[row-1,1]
        ax.clear()
        ax.set_title('Energy = {:.2f}'.format(energys[-1] if len(energys) > 0 else 0))
        ax.plot(energys)

        if max_eps:
            ax.set_xlim(0, np.maximum(max_eps-1, len(energys)))

        ylim = ax.get_ylim()
        ax.vlines(np.arange(0, len(energys), width*height)[1:], ymin=ylim[0], ymax=ylim[1], color=[0.8]*3, lw=1)
        ax.set_ylim(ylim)

    # plt.gcf().canvas.set_window_title(title or 'State')
    plt.show(block=block)

plot_state.fig = None


def plot_states(S, title=None, block=True):
    plt.figure(2, figsize=(9,3))
    use_keypress()
    plt.clf()

    for i, s in enumerate(S):
        plt.subplot(1, len(S), i+1)
        plt.imshow(s.reshape((height, width)), cmap='gray', interpolation='nearest', vmin=-1, vmax=+1)
        plt.xticks([])
        plt.yticks([])
    plt.suptitle(title or 'States')
    plt.tight_layout()
    plt.show(block=block)
def plot_states_in_row(S, title=None,block = True):

    plt.suptitle(title or 'States')
    plt.tight_layout()
    plt.show(block=block)

def similarity_percentages(states, pattern, eps):
    percentages_per_epoch = np.array([])
    epochs_iterated = 0
    for state in states:
        epochs_iterated += 1
        if epochs_iterated > (eps + 1):
            break
        percentages_per_epoch = np.append(percentages_per_epoch, np.mean(state == pattern) * 100)
    while (eps + 1) - epochs_iterated > 0:
        percentages_per_epoch = np.append(percentages_per_epoch,
                                          percentages_per_epoch[-1])
        epochs_iterated += 1
    return percentages_per_epoch
def label_for_noise(noise):
    if noise < 0:
        return ValueError('Noise cannot be smaller than 0.')
    if noise == 0:
        return f'without noise'
    return f'noise {noise}'

def prepare_data(filename):
    char_files = ['letters2.txt', 'small', 'medium.txt', 'large_letters.txt']
    if filename in char_files:
        return from_chars_input_prepare_data(filename)
    return from_integers_input_prepare_data(filename)

def plot_success_rate_of_recall(x_axis, success_rate_of_recall, noises):
    plt.figure()
    for noise in noises:
        plt.plot(x_axis, success_rate_of_recall[noise], label=label_for_noise(noise))
    plt.xlabel('Number of patterns')
    plt.ylabel('Success rate of recall')
    plt.suptitle('Effect of storing more 5x7 patterns')
    plt.legend()
    plt.show()



def my_plot_states(S, F, image_rows, image_columns,  title=None):
    if len(S) > image_columns * image_columns:
        return ValueError('Number of rows and columns needs to be rescaled.')
    # plot with various axes scales
    fig = plt.figure(figsize=(12, 8))
    # Create the GridSpec layout
    gs = gridspec.GridSpec(image_rows, image_columns, figure=fig)
    arr = []
    for i in range(image_rows):
        for j in range(image_columns):
            arr.append([i, j])
    i = 0
    j = 0
    final_states_num = 0
    cycles_num = 0
    cycle = []
    while i < len(S):
        is_cycle = False
        s = S[i]
        for element in s:
            if isinstance(element,tuple):
                is_cycle = True
                cycle.append(np.array(element))
            else:
                s = np.array(s)
                break
        if not is_cycle:
            ax_smaller = fig.add_subplot(gs[arr[j][0], arr[j][1]])
            ax_smaller.imshow(s.reshape((height, width)), cmap='gray', interpolation='nearest', vmin=-1, vmax=+1)
            ax_smaller.set_xticks([])
            ax_smaller.set_yticks([])
            final_states_num += 1
            ax_smaller.set_title(label='{} Final State. \n Count: {}.'.format(f'{final_states_num}.',F[i]))
            j += 1
        if is_cycle:
            cycles_num += 1
        while len(cycle) > 0:
            s = cycle.pop(0)
            ax_smaller = fig.add_subplot(gs[arr[j][0], arr[j][1]])
            ax_smaller.imshow(s.reshape((height, width)), cmap='gray', interpolation='nearest', vmin=-1, vmax=+1)
            ax_smaller.set_xticks([])
            ax_smaller.set_yticks([])
            ax_smaller.set_title(label='{} Cycle. \n Count: {}.'.format(f'{cycles_num}.',F[i]))
            j += 1
        i += 1

    plt.subplots_adjust(top=0.85, bottom=0.13, left=0.10, right=0.95, hspace=0.6,
                        wspace=0.3)

    plt.suptitle(title or 'States')
    plt.show()


def my_plot(energys_per_noise, states_per_noise, noises,
            letters, patterns,chosen_letter_pattern=[]):
    image_rows = 2
    image_columns = math.ceil(len(letters) / image_rows)
    max_eps = 4
    step_x_ticks = 1
    start_y_ticks, end_y_ticks, step_y_ticks = 0, 100, 10

    # plot with various axes scales
    fig = plt.figure(figsize=(12, 8))

    # Create the GridSpec layout
    gs = gridspec.GridSpec(image_rows, image_columns + 2, figure=fig)
    max_energy,min_energy = 0, 0
    ax_bigger = fig.add_subplot(gs[:, 0:2])
    for noise in noises:
        arr_x = np.arange(0, max_eps + 1, 1)
        en = energys_per_noise[noise][:len(arr_x)]
        max_energy = np.max(en) if np.max(en) > max_energy else max_energy
        min_energy = np.min(en) if min_energy > np.min(en) else min_energy

        while len(en) < len(arr_x):
            en = np.append(en, en[-1])
        ax_bigger.plot(arr_x, en, label=label_for_noise(noise))
    # Set xticks and yticks for ax_bigger
    ax_bigger_step_x = step_x_ticks / 2
    max_energy = math.floor(max_energy / 25) * 25
    ax_bigger.set_xticks(np.arange(0, max_eps + ax_bigger_step_x, ax_bigger_step_x))
    ax_bigger.set_yticks(np.arange(max_energy + 25, min_energy - 25, -25))
    ax_bigger.set_xlabel('Number of steps')
    ax_bigger.set_ylabel('Energy')
    ax_bigger.set_title('Energy development')
    ax_bigger.legend()
    arr = [[0, 2], [0, 3], [1, 2], [1, 3], [2, 2], [2, 3]]
    for letters_idx in range(len(letters)):
        ax_smaller = fig.add_subplot(gs[arr[letters_idx][0], arr[letters_idx][1]])
        for noise in noises:
            percentages = similarity_percentages(states_per_noise[noise], patterns[letters_idx], max_eps)
            x_s = np.arange(0, max_eps + 1, 1)
            ax_smaller.plot(x_s, percentages)

        ax_smaller.set_xticks(np.arange(0, max_eps + 1, step_x_ticks))
        ax_smaller.set_yticks(np.arange(start_y_ticks, end_y_ticks + step_y_ticks, step_y_ticks))
        ax_smaller.set_xlabel('Number of steps')
        ax_smaller.set_ylabel('Overlap %')
        ax_smaller.set_title(f'Overlap with letter {letters[letters_idx]}')

    plt.subplots_adjust(top=0.90, bottom=0.13, left=0.10, right=0.95, hspace=0.4,
                        wspace=0.35)
    if len(chosen_letter_pattern) > 0:
        fig.suptitle(f'Letter {chosen_letter_pattern[0]}',fontweight="bold",fontsize=16)

    # Adjust the layout and display the figure
    plt.show()








