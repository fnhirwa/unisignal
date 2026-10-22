# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: initializedcheck=False, nonecheck=False
"""MiniRocket transform kernel (Dempster, Schmidt & Webb, KDD 2021).

Computes PPV (proportion of positive values) features for the 84 fixed
MiniRocket kernels over all dilations, in parallel over examples with OpenMP.

For each example and dilation we precompute, per channel,
    alpha[c, t]    = -sum_j x[c, t + (j - 4) d]           (all 9 taps at weight -1)
    gamma[c, j, t] =  3 * x[c, t + (j - 4) d]             (tap j at +3)
with zero padding. A kernel with "+2" taps at (i0, i1, i2) is then
    C[t] = sum_{c in subset} alpha[c, t] + gamma[c, i0, t] + gamma[c, i1, t] + gamma[c, i2, t]
so the 9-tap convolution is shared by all 84 kernels (4 adds per output).
"""

import numpy as np

cimport numpy as cnp
from cython.parallel cimport parallel, prange
from libc.stdlib cimport free, malloc
from libc.string cimport memset

cnp.import_array()

cdef enum:
    NUM_KERNELS = 84
    KERNEL_LENGTH = 9


cdef void _shared_terms(
    const float[:, ::1] x,      # (C, L) one example
    int dilation,
    float* alpha,               # (C, L)
    float* gamma,               # (C, 9, L)
) noexcept nogil:
    cdef Py_ssize_t num_channels = x.shape[0]
    cdef Py_ssize_t length = x.shape[1]
    cdef Py_ssize_t c, j, t, src
    cdef Py_ssize_t offset
    cdef float v
    memset(alpha, 0, num_channels * length * sizeof(float))
    memset(gamma, 0, num_channels * KERNEL_LENGTH * length * sizeof(float))
    for c in range(num_channels):
        for j in range(KERNEL_LENGTH):
            offset = (j - KERNEL_LENGTH // 2) * dilation
            for t in range(length):
                src = t + offset
                if src >= 0 and src < length:
                    v = x[c, src]
                    alpha[c * length + t] -= v
                    gamma[(c * KERNEL_LENGTH + j) * length + t] = 3.0 * v


def transform(
    const float[:, :, ::1] X,                 # (N, C, L)
    const int[::1] dilations,                 # (D,)
    const int[::1] num_features_per_dilation, # (D,)
    const int[::1] num_channels_per_combination,  # (D * 84,)
    const int[::1] channel_indices,           # concatenated channel subsets
    const float[::1] biases,                  # (F,)
    const int[:, ::1] kernel_indices,         # (84, 3)
    int num_threads = 0,
):
    """Return PPV features of shape (N, F) as float32."""
    cdef Py_ssize_t n_examples = X.shape[0]
    cdef Py_ssize_t num_channels = X.shape[1]
    cdef Py_ssize_t length = X.shape[2]
    cdef Py_ssize_t num_dilations = dilations.shape[0]
    cdef Py_ssize_t num_features = biases.shape[0]

    out_np = np.zeros((n_examples, num_features), dtype=np.float32)
    cdef float[:, ::1] out = out_np

    cdef Py_ssize_t n, di, k, f, t, ci, c
    cdef Py_ssize_t feature_start, combo, ch_start, ch_count
    cdef int dilation, padding, nfd, i0, i1, i2
    cdef Py_ssize_t lo, hi, count
    cdef float bias, total
    cdef float* alpha
    cdef float* gamma
    cdef float* conv
    cdef Py_ssize_t* combo_channel_start

    if num_threads <= 0:
        import os
        num_threads = os.cpu_count() or 1

    # Prefix sums of channel-subset offsets (shared, read-only).
    combo_channel_start = <Py_ssize_t*> malloc(num_dilations * NUM_KERNELS * sizeof(Py_ssize_t))
    if combo_channel_start == NULL:
        raise MemoryError()
    ch_start = 0
    for combo in range(num_dilations * NUM_KERNELS):
        combo_channel_start[combo] = ch_start
        ch_start = ch_start + num_channels_per_combination[combo]

    with nogil, parallel(num_threads=num_threads):
        alpha = <float*> malloc(num_channels * length * sizeof(float))
        gamma = <float*> malloc(num_channels * KERNEL_LENGTH * length * sizeof(float))
        conv = <float*> malloc(length * sizeof(float))
        if alpha != NULL and gamma != NULL and conv != NULL:
            for n in prange(n_examples, schedule="dynamic"):
                feature_start = 0
                for di in range(num_dilations):
                    dilation = dilations[di]
                    padding = ((KERNEL_LENGTH - 1) * dilation) // 2
                    nfd = num_features_per_dilation[di]
                    _shared_terms(X[n], dilation, alpha, gamma)
                    for k in range(NUM_KERNELS):
                        i0 = kernel_indices[k, 0]
                        i1 = kernel_indices[k, 1]
                        i2 = kernel_indices[k, 2]
                        combo = di * NUM_KERNELS + k
                        ch_start = combo_channel_start[combo]
                        ch_count = num_channels_per_combination[combo]
                        memset(conv, 0, length * sizeof(float))
                        for ci in range(ch_count):
                            c = channel_indices[ch_start + ci]
                            for t in range(length):
                                conv[t] += (
                                    alpha[c * length + t]
                                    + gamma[(c * KERNEL_LENGTH + i0) * length + t]
                                    + gamma[(c * KERNEL_LENGTH + i1) * length + t]
                                    + gamma[(c * KERNEL_LENGTH + i2) * length + t]
                                )
                        # Alternate full ("padded") and valid-region PPV.
                        if (di + k) % 2 == 0:
                            lo = 0
                            hi = length
                        else:
                            lo = padding
                            hi = length - padding
                            if hi <= lo:
                                lo = 0
                                hi = length
                        for f in range(nfd):
                            bias = biases[feature_start + f]
                            count = 0
                            for t in range(lo, hi):
                                if conv[t] > bias:
                                    count = count + 1
                            out[n, feature_start + f] = <float> count / <float> (hi - lo)
                        feature_start = feature_start + nfd
        free(alpha)
        free(gamma)
        free(conv)

    free(combo_channel_start)
    return out_np
