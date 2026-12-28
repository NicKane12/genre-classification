"""Validated Python port of the supplied MATLAB epsilon-complexity routines."""

import numpy as np
import ctypes

from math import gcd
from scipy.signal import resample_poly
from pathlib import Path

def precover0a(x, r):
    x = np.asarray(x, dtype=float).ravel()

    left_error = np.abs(x[0] - x[1:r + 1])
    right_error = np.abs(x[-1] - x[1:r + 1])

    return left_error, right_error

def precover1a(x, r):
    x = np.asarray(x, dtype=float).ravel()

    missing_positions = np.arange(1, r + 1)

    predicted = (
        ((r + 1 - missing_positions) * x[0])
        + (missing_positions * x[-1])
    ) / (r + 1)

    return np.abs(predicted - x[1:r + 1])

def polynomial_recovery_error(x, r, degree):
    x = np.asarray(x, dtype=float).ravel()

    step = r + 1
    anchor_positions = np.arange(
        0,
        (degree + 1) * step,
        step
    )

    anchor_values = x[anchor_positions]

    matrix = np.vander(
        anchor_positions,
        degree + 1,
        increasing=False
    )

    coefficients = np.linalg.solve(
        matrix,
        anchor_values
    )

    errors = []

    for start in range(0, degree * step, step):
        missing_positions = np.arange(
            start + 1,
            start + step
        )

        predicted = np.polyval(
            coefficients,
            missing_positions
        )

        errors.extend(
            np.abs(
                predicted - x[missing_positions]
            )
        )

    return np.asarray(errors)

def premove1s1(x):
    x = np.asarray(x, dtype=float).ravel()
    phase_results = []

    for phase in [0, 1]:
        scale_results = []

        for degree in range(1, 5):
            step = 2 * degree
            n_windows = len(x) // step
            errors = []

            for window_number in range(n_windows - 1):
                start = phase + window_number * step
                window = x[start:start + step + 1]

                if degree == 1:
                    left, right = precover0a(window, r=1)
                    linear = precover1a(window, r=1)

                    errors.extend(left)
                    errors.extend(right)
                    errors.extend(linear)

                else:
                    errors.extend(
                        polynomial_recovery_error(
                            window,
                            r=1,
                            degree=degree
                        )
                    )

            if errors:
                scale_results.append(
                    np.sum(errors) / ((n_windows - 1) * step)
                )

        phase_results.append(np.min(scale_results))

    return np.mean(phase_results)

def premove_basic(x, r):
    x = np.asarray(x, dtype=float).ravel()
    phase_results = []

    for phase in range(r + 1):
        scale_results = []

        for degree in range(1, 5):
            step = degree * (r + 1)
            n_windows = len(x) // step

            if degree == 1:
                left_errors = []
                right_errors = []
                linear_errors = []

                for window_number in range(n_windows - 1):
                    start = phase + window_number * step
                    window = x[start:start + step + 1]

                    if len(window) != step + 1:
                        continue

                    left, right = precover0a(window, r)
                    linear = precover1a(window, r)

                    left_errors.extend(left)
                    right_errors.extend(right)
                    linear_errors.extend(linear)

                if r == 2 and phase == 2 and degree == 1:
                    denominator = (n_windows - 1) * 2
                else:
                    denominator = (n_windows - 1) * step

                left_mean = np.sum(left_errors) / denominator
                right_mean = np.sum(right_errors) / denominator
                linear_mean = np.sum(linear_errors) / denominator

                level_error = min(
                    left_mean,
                    right_mean,
                    linear_mean
                )

            else:
                errors = []

                for window_number in range(n_windows - 1):
                    start = phase + window_number * step
                    window = x[start:start + step + 1]

                    if len(window) != step + 1:
                        continue

                    errors.extend(
                        polynomial_recovery_error(
                            window,
                            r=r,
                            degree=degree
                        )
                    )

                denominator = (n_windows - 1) * step
                level_error = np.sum(errors) / denominator

            scale_results.append(level_error)

        phase_results.append(min(scale_results))

    return float(np.mean(phase_results))

def premove1s1_python(x):
    return premove_basic(x, r=1)

def premove2s1_python(x):
    return premove_basic(x, r=2)

def premove3s1_python(x):
    return premove_basic(x, r=3)

def premove4s1_python(x):
    return premove_basic(x, r=4)

def precover_pattern(x, degree, gap_pattern):
    """
    Polynomial recovery for irregular anchor spacing.

    gap_pattern describes the distance between known anchor points.
    """
    x = np.asarray(x, dtype=float).ravel()

    anchors = [0]
    pattern_index = 0

    while anchors[-1] < len(x) - 1:
        next_anchor = anchors[-1] + gap_pattern[pattern_index]
        anchors.append(next_anchor)
        pattern_index = (pattern_index + 1) % len(gap_pattern)

    if anchors[-1] != len(x) - 1:
        raise ValueError("Input length does not match the expected pattern")

    anchors = np.asarray(anchors, dtype=int)
    anchor_values = x[anchors]

    matrix = np.vander(
        anchors,
        degree + 1,
        increasing=False
    )

    coefficients = np.linalg.solve(
        matrix,
        anchor_values
    )

    errors = []

    for start, end in zip(anchors[:-1], anchors[1:]):
        missing = np.arange(start + 1, end)

        if len(missing) == 0:
            continue

        predicted = np.polyval(
            coefficients,
            missing
        )

        errors.extend(
            np.abs(predicted - x[missing])
        )

    return np.asarray(errors)

def precover23a_python(x, degree):
    return precover_pattern(
        x,
        degree=degree,
        gap_pattern=[3, 4]
    )

def precover32a_python(x, degree):
    return precover_pattern(
        x,
        degree=degree,
        gap_pattern=[4, 3]
    )

def precover34a_python(x, degree):
    return precover_pattern(
        x,
        degree=degree,
        gap_pattern=[4, 5]
    )

def precover43a_python(x, degree):
    return precover_pattern(
        x,
        degree=degree,
        gap_pattern=[5, 4]
    )

def mean_window_errors(
    x,
    starts,
    width,
    error_function,
    degree,
    denominator
):
    values = []

    for start in starts:
        window = x[start:start + width]

        if len(window) != width:
            continue

        errors = error_function(window, degree)
        values.extend(np.asarray(errors).ravel())

    return np.sum(values) / denominator

def premove23_first_component(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    starts = np.arange(r1 - 1) * 7

    left_errors = []
    right_errors = []
    linear_errors = []

    for start in starts:
        window = x[start:start + 8]

        # MATLAB X1(1:4), translated to Python X1[0:4]
        first_part = window[0:4]

        # MATLAB X1(4:8), translated to Python X1[3:8]
        second_part = window[3:8]

        left1, right1 = precover0a(first_part, r=2)
        left2, right2 = precover0a(second_part, r=3)

        linear1 = precover1a(first_part, r=2)
        linear2 = precover1a(second_part, r=3)

        left_errors.extend(left1)
        left_errors.extend(left2)

        right_errors.extend(right1)
        right_errors.extend(right2)

        linear_errors.extend(linear1)
        linear_errors.extend(linear2)

    denominator = (r1 - 1) * 7

    left_mean = np.sum(left_errors) / denominator
    right_mean = np.sum(right_errors) / denominator
    linear_mean = np.sum(linear_errors) / denominator

    return min(
        left_mean,
        right_mean,
        linear_mean
    )

def premove23_eps121(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 7
        window = x[start:start + 8]

        errors.extend(
            precover23a_python(
                window,
                degree=2
            )
        )

    denominator = (r1 - 1) * 7

    return np.sum(errors) / denominator

def premove23_eps131(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 7
        window = x[start:start + 11]

        errors.extend(
            precover23a_python(
                window,
                degree=3
            )
        )

    # MATLAB uses 10 here, even though the window length is 11.
    denominator = (r1 - 1) * 10

    return np.sum(errors) / denominator

def premove23_eps141(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 14
    errors = []

    for window_number in range(r2 - 1):
        start = window_number * 14
        window = x[start:start + 15]

        errors.extend(
            precover23a_python(
                window,
                degree=4
            )
        )

    denominator = (r2 - 1) * 14

    return np.sum(errors) / denominator

def premove23_Eps1(x):
    return min(
        premove23_first_component(x),
        premove23_eps121(x),
        premove23_eps131(x),
        premove23_eps141(x)
    )

def premove23_eps112(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7

    left_errors = []
    right_errors = []
    linear_errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 7
        window = x[start:start + 8]

        first_part = window[0:4]
        second_part = window[3:8]

        left1, right1 = precover0a(first_part, r=2)
        left2, right2 = precover0a(second_part, r=3)

        linear1 = precover1a(first_part, r=2)
        linear2 = precover1a(second_part, r=3)

        left_errors.extend(left1)
        left_errors.extend(left2)

        right_errors.extend(right1)
        right_errors.extend(right2)

        linear_errors.extend(linear1)
        linear_errors.extend(linear2)

    denominator = (r1 - 1) * 7

    left_mean = np.sum(left_errors) / denominator
    right_mean = np.sum(right_errors) / denominator
    linear_mean = np.sum(linear_errors) / denominator

    return min(
        left_mean,
        right_mean,
        linear_mean
    )

def premove23_eps122(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 7
        window = x[start:start + 8]

        errors.extend(
            precover23a_python(
                window,
                degree=2
            )
        )

    denominator = (r1 - 1) * 7

    return np.sum(errors) / denominator

def premove23_eps132(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 7
        window = x[start:start + 11]

        errors.extend(
            precover23a_python(
                window,
                degree=3
            )
        )

    # MATLAB uses 10 here.
    denominator = (r1 - 1) * 10

    return np.sum(errors) / denominator

def premove23_eps142(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 14
    errors = []

    for window_number in range(r2 - 1):
        start = 1 + window_number * 14
        window = x[start:start + 15]

        errors.extend(
            precover23a_python(
                window,
                degree=4
            )
        )

    denominator = (r2 - 1) * 14

    return np.sum(errors) / denominator

def premove23_Eps2(x):
    return min(
        premove23_eps112(x),
        premove23_eps122(x),
        premove23_eps132(x),
        premove23_eps142(x)
    )

def premove23_eps113(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7

    left_errors = []
    right_errors = []
    linear_errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 7
        window = x[start:start + 8]

        first_part = window[0:4]
        second_part = window[3:8]

        left1, right1 = precover0a(first_part, r=2)
        left2, right2 = precover0a(second_part, r=3)

        linear1 = precover1a(first_part, r=2)
        linear2 = precover1a(second_part, r=3)

        left_errors.extend(left1)
        left_errors.extend(left2)

        right_errors.extend(right1)
        right_errors.extend(right2)

        linear_errors.extend(linear1)
        linear_errors.extend(linear2)

    denominator = (r1 - 1) * 7

    return min(
        np.sum(left_errors) / denominator,
        np.sum(right_errors) / denominator,
        np.sum(linear_errors) / denominator
    )

def premove23_eps123(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 7
        window = x[start:start + 8]

        errors.extend(
            precover23a_python(
                window,
                degree=2
            )
        )

    denominator = (r1 - 1) * 7

    return np.sum(errors) / denominator

def premove23_eps133(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 7
        window = x[start:start + 11]

        errors.extend(
            precover23a_python(
                window,
                degree=3
            )
        )

    denominator = (r1 - 1) * 10

    return np.sum(errors) / denominator

def premove23_eps143(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 14
    errors = []

    for window_number in range(r2 - 1):
        start = 2 + window_number * 14
        window = x[start:start + 15]

        errors.extend(
            precover23a_python(
                window,
                degree=4
            )
        )

    denominator = (r2 - 1) * 14

    return np.sum(errors) / denominator

def premove23_Eps3(x):
    return min(
        premove23_eps113(x),
        premove23_eps123(x),
        premove23_eps133(x),
        premove23_eps143(x)
    )

def premove23_eps114(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7

    left_errors = []
    right_errors = []
    linear_errors = []

    for window_number in range(r1 - 1):
        start = 3 + window_number * 7
        window = x[start:start + 8]

        first_part = window[0:4]
        second_part = window[3:8]

        left1, right1 = precover0a(first_part, r=2)
        left2, right2 = precover0a(second_part, r=3)

        linear1 = precover1a(first_part, r=2)
        linear2 = precover1a(second_part, r=3)

        left_errors.extend(left1)
        left_errors.extend(left2)
        right_errors.extend(right1)
        right_errors.extend(right2)
        linear_errors.extend(linear1)
        linear_errors.extend(linear2)

    denominator = (r1 - 1) * 7

    return min(
        np.sum(left_errors) / denominator,
        np.sum(right_errors) / denominator,
        np.sum(linear_errors) / denominator
    )

def premove23_eps124(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 7
        window = x[start:start + 8]

        errors.extend(
            precover23a_python(
                window,
                degree=2
            )
        )

    denominator = (r1 - 1) * 7

    return np.sum(errors) / denominator

def premove23_eps134(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = 3 + window_number * 7
        window = x[start:start + 11]

        errors.extend(
            precover23a_python(
                window,
                degree=3
            )
        )

    denominator = (r1 - 1) * 10

    return np.sum(errors) / denominator

def premove23_eps144(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 14
    errors = []

    for window_number in range(r2 - 1):
        start = 3 + window_number * 14
        window = x[start:start + 15]

        errors.extend(
            precover23a_python(
                window,
                degree=4
            )
        )

    denominator = (r2 - 1) * 14

    return np.sum(errors) / denominator

def premove23_Eps4(x):
    return min(
        premove23_eps114(x),
        premove23_eps124(x),
        premove23_eps134(x),
        premove23_eps144(x)
    )

def premove23_eps115(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7

    left_errors = []
    right_errors = []
    linear_errors = []

    for window_number in range(r1 - 1):
        start = window_number * 7
        window = x[start:start + 8]

        first_part = window[0:5]
        second_part = window[4:8]

        left1, right1 = precover0a(first_part, r=3)
        left2, right2 = precover0a(second_part, r=2)

        linear1 = precover1a(first_part, r=3)
        linear2 = precover1a(second_part, r=2)

        left_errors.extend(left1)
        left_errors.extend(left2)
        right_errors.extend(right1)
        right_errors.extend(right2)
        linear_errors.extend(linear1)
        linear_errors.extend(linear2)

    denominator = (r1 - 1) * 7

    return min(
        np.sum(left_errors) / denominator,
        np.sum(right_errors) / denominator,
        np.sum(linear_errors) / denominator
    )

def premove23_eps125(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 7
        window = x[start:start + 8]

        errors.extend(
            precover32a_python(
                window,
                degree=2
            )
        )

    denominator = (r1 - 1) * 7

    return np.sum(errors) / denominator

def premove23_eps135(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 7
        window = x[start:start + 12]

        errors.extend(
            precover32a_python(
                window,
                degree=3
            )
        )

    # MATLAB uses 11 here.
    denominator = (r1 - 1) * 11

    return np.sum(errors) / denominator

def premove23_eps145(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 14
    errors = []

    for window_number in range(r2 - 1):
        start = window_number * 14
        window = x[start:start + 15]

        errors.extend(
            precover32a_python(
                window,
                degree=4
            )
        )

    denominator = (r2 - 1) * 14

    return np.sum(errors) / denominator

def premove23_Eps5(x):
    return min(
        premove23_eps115(x),
        premove23_eps125(x),
        premove23_eps135(x),
        premove23_eps145(x)
    )

def premove23_mixed_32(x, offset):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 7
    left_errors = []
    right_errors = []
    linear_errors = []

    for window_number in range(r1 - 1):
        start = offset + window_number * 7
        window = x[start:start + 8]

        first_part = window[0:5]
        second_part = window[4:8]

        left1, right1 = precover0a(first_part, r=3)
        left2, right2 = precover0a(second_part, r=2)

        linear1 = precover1a(first_part, r=3)
        linear2 = precover1a(second_part, r=2)

        left_errors.extend(left1)
        left_errors.extend(left2)
        right_errors.extend(right1)
        right_errors.extend(right2)
        linear_errors.extend(linear1)
        linear_errors.extend(linear2)

    denominator = (r1 - 1) * 7

    return min(
        np.sum(left_errors) / denominator,
        np.sum(right_errors) / denominator,
        np.sum(linear_errors) / denominator
    )

def premove23_32_component(x, offset, degree):
    x = np.asarray(x, dtype=float).ravel()

    if degree == 2:
        block = 7
        width = 8
        denominator_factor = 7
    elif degree == 3:
        block = 7
        width = 12
        denominator_factor = 11
    elif degree == 4:
        block = 14
        width = 15
        denominator_factor = 14
    else:
        raise ValueError("degree must be 2, 3, or 4")

    n_blocks = len(x) // block
    errors = []

    for block_number in range(n_blocks - 1):
        start = offset + block_number * block
        window = x[start:start + width]

        errors.extend(
            precover32a_python(
                window,
                degree=degree
            )
        )

    return np.sum(errors) / ((n_blocks - 1) * denominator_factor)

def premove23_eps116(x):
    return premove23_mixed_32(x, offset=1)

def premove23_eps126(x):
    return premove23_32_component(x, offset=1, degree=2)

def premove23_eps136(x):
    return premove23_32_component(x, offset=1, degree=3)

def premove23_eps146(x):
    return premove23_32_component(x, offset=1, degree=4)

def premove23_eps117(x):
    return premove23_mixed_32(x, offset=2)

def premove23_eps127(x):
    return premove23_32_component(x, offset=2, degree=2)

def premove23_eps137(x):
    # Premove23s1.m contains a source-level variable reuse here.
    # This mirrors the source's eps137 calculation.
    return premove23_eps133(x) * (10/11)

def premove23_eps147(x):
    return premove23_32_component(x, offset=2, degree=4)

def premove23_Eps6(x):
    return min(
        premove23_eps116(x),
        premove23_eps126(x),
        premove23_eps136(x),
        premove23_eps146(x)
    )

def premove23_Eps7(x):
    return min(
        premove23_eps117(x),
        premove23_eps127(x),
        premove23_eps137(x),
        premove23_eps147(x)
    )

def premove23s1_python(x):
    phase_values = [
        premove23_Eps1(x),
        premove23_Eps2(x),
        premove23_Eps3(x),
        premove23_Eps4(x),
        premove23_Eps5(x),
        premove23_Eps6(x),
        premove23_Eps7(x)
    ]

    return float(np.mean(phase_values))

def premove34_eps111(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9

    left_errors = []
    right_errors = []
    recovery_errors = []

    for window_number in range(r1 - 1):
        start = window_number * 9
        window = x[start:start + 10]

        left1, right1 = precover0a(
            window[:5],
            3
        )

        left2, right2 = precover0a(
            window[4:10],
            4
        )

        recovery1 = precover1a(
            window[:5],
            3
        )

        recovery2 = precover1a(
            window[4:10],
            4
        )

        left_errors.extend(np.asarray(left1).ravel())
        left_errors.extend(np.asarray(left2).ravel())

        right_errors.extend(np.asarray(right1).ravel())
        right_errors.extend(np.asarray(right2).ravel())

        recovery_errors.extend(np.asarray(recovery1).ravel())
        recovery_errors.extend(np.asarray(recovery2).ravel())

    denominator = (r1 - 1) * 9

    eps0l1 = np.sum(left_errors) / denominator
    eps0r1 = np.sum(right_errors) / denominator
    eps011 = np.sum(recovery_errors) / denominator

    return min(eps0l1, eps0r1, eps011)

def premove34_eps116(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9

    left_errors = []
    right_errors = []
    recovery_errors = []

    for window_number in range(r1 - 1):
        start = window_number * 9
        window = x[start:start + 10]

        left1, right1 = precover0a(window[:6], 4)
        left2, right2 = precover0a(window[5:10], 3)

        recovery1 = precover1a(window[:6], 4)
        recovery2 = precover1a(window[5:10], 3)

        left_errors.extend(np.asarray(left1).ravel())
        left_errors.extend(np.asarray(left2).ravel())

        right_errors.extend(np.asarray(right1).ravel())
        right_errors.extend(np.asarray(right2).ravel())

        recovery_errors.extend(np.asarray(recovery1).ravel())
        recovery_errors.extend(np.asarray(recovery2).ravel())

    denominator = (r1 - 1) * 9

    eps0l6 = np.sum(left_errors) / denominator
    eps0r6 = np.sum(right_errors) / denominator
    eps016 = np.sum(recovery_errors) / denominator

    return min(eps0l6, eps0r6, eps016)

def premove34_eps112(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9

    left_errors = []
    right_errors = []
    recovery_errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 9
        window = x[start:start + 10]

        left1, right1 = precover0a(window[:5], 3)
        left2, right2 = precover0a(window[4:10], 4)

        recovery1 = precover1a(window[:5], 3)
        recovery2 = precover1a(window[4:10], 4)

        left_errors.extend(np.asarray(left1).ravel())
        left_errors.extend(np.asarray(left2).ravel())

        right_errors.extend(np.asarray(right1).ravel())
        right_errors.extend(np.asarray(right2).ravel())

        recovery_errors.extend(np.asarray(recovery1).ravel())
        recovery_errors.extend(np.asarray(recovery2).ravel())

    denominator = (r1 - 1) * 9

    eps0l2 = np.sum(left_errors) / denominator
    eps0r2 = np.sum(right_errors) / denominator
    eps012 = np.sum(recovery_errors) / denominator

    return min(eps0l2, eps0r2, eps012)

def premove34_eps117(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9

    left_errors = []
    right_errors = []
    recovery_errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 9
        window = x[start:start + 10]

        left1, right1 = precover0a(window[:6], 4)
        left2, right2 = precover0a(window[5:10], 3)

        recovery1 = precover1a(window[:6], 4)
        recovery2 = precover1a(window[5:10], 3)

        left_errors.extend(np.asarray(left1).ravel())
        left_errors.extend(np.asarray(left2).ravel())

        right_errors.extend(np.asarray(right1).ravel())
        right_errors.extend(np.asarray(right2).ravel())

        recovery_errors.extend(np.asarray(recovery1).ravel())
        recovery_errors.extend(np.asarray(recovery2).ravel())

    denominator = (r1 - 1) * 9

    eps0l7 = np.sum(left_errors) / denominator
    eps0r7 = np.sum(right_errors) / denominator
    eps017 = np.sum(recovery_errors) / denominator

    return min(eps0l7, eps0r7, eps017)

def premove34_eps113(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9

    left_errors = []
    right_errors = []
    recovery_errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 9
        window = x[start:start + 10]

        left1, right1 = precover0a(window[:5], 3)
        left2, right2 = precover0a(window[4:10], 4)

        recovery1 = precover1a(window[:5], 3)
        recovery2 = precover1a(window[4:10], 4)

        left_errors.extend(np.asarray(left1).ravel())
        left_errors.extend(np.asarray(left2).ravel())

        right_errors.extend(np.asarray(right1).ravel())
        right_errors.extend(np.asarray(right2).ravel())

        recovery_errors.extend(np.asarray(recovery1).ravel())
        recovery_errors.extend(np.asarray(recovery2).ravel())

    denominator = (r1 - 1) * 9

    eps0l3 = np.sum(left_errors) / denominator
    eps0r3 = np.sum(right_errors) / denominator
    eps013 = np.sum(recovery_errors) / denominator

    return min(eps0l3, eps0r3, eps013)

def premove34_eps118(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9

    left_errors = []
    right_errors = []
    recovery_errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 9
        window = x[start:start + 10]

        left1, right1 = precover0a(window[:6], 4)
        left2, right2 = precover0a(window[5:10], 3)

        recovery1 = precover1a(window[:6], 4)
        recovery2 = precover1a(window[5:10], 3)

        left_errors.extend(np.asarray(left1).ravel())
        left_errors.extend(np.asarray(left2).ravel())

        right_errors.extend(np.asarray(right1).ravel())
        right_errors.extend(np.asarray(right2).ravel())

        recovery_errors.extend(np.asarray(recovery1).ravel())
        recovery_errors.extend(np.asarray(recovery2).ravel())

    denominator = (r1 - 1) * 9

    eps0l8 = np.sum(left_errors) / denominator
    eps0r8 = np.sum(right_errors) / denominator
    eps018 = np.sum(recovery_errors) / denominator

    return min(eps0l8, eps0r8, eps018)

def premove34_eps114(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9

    left_errors = []
    right_errors = []
    recovery_errors = []

    for window_number in range(r1 - 1):
        start = 4 + window_number * 9
        window = x[start:start + 10]

        left1, right1 = precover0a(window[:5], 3)
        left2, right2 = precover0a(window[4:10], 4)

        recovery1 = precover1a(window[:5], 3)
        recovery2 = precover1a(window[4:10], 4)

        left_errors.extend(np.asarray(left1).ravel())
        left_errors.extend(np.asarray(left2).ravel())

        right_errors.extend(np.asarray(right1).ravel())
        right_errors.extend(np.asarray(right2).ravel())

        recovery_errors.extend(np.asarray(recovery1).ravel())
        recovery_errors.extend(np.asarray(recovery2).ravel())

    denominator = (r1 - 1) * 9

    eps0l14 = np.sum(left_errors) / denominator
    eps0r14 = np.sum(right_errors) / denominator
    eps014 = np.sum(recovery_errors) / denominator

    return min(eps0l14, eps0r14, eps014)

def premove34_eps119(x):
    x = np.asarray(x, dtype=float).ravel()
    r1 = len(x) // 9
    left_errors, right_errors, recovery_errors = [], [], []
    for window_number in range(r1 - 1):
        start = 3 + window_number * 9
        window = x[start:start + 10]
        left1, right1 = precover0a(window[:6], 4)
        left2, right2 = precover0a(window[5:10], 3)
        recovery1 = precover1a(window[:6], 4)
        recovery2 = precover1a(window[5:10], 3)
        left_errors.extend(np.asarray(left1).ravel()); left_errors.extend(np.asarray(left2).ravel())
        right_errors.extend(np.asarray(right1).ravel()); right_errors.extend(np.asarray(right2).ravel())
        recovery_errors.extend(np.asarray(recovery1).ravel()); recovery_errors.extend(np.asarray(recovery2).ravel())
    denominator = (r1 - 1) * 9
    return min(np.sum(left_errors)/denominator, np.sum(right_errors)/denominator, np.sum(recovery_errors)/denominator)


def premove34_eps121(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover34a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps126(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover43a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps122(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover34a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps127(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover43a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps123(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover34a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps128(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover43a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps124(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 3 + window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover34a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps129(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 3 + window_number * 9
        window = x[start:start + 10]

        errors.extend(
            np.asarray(
                precover43a_python(window, 2)
            ).ravel()
        )

    denominator = (r1 - 1) * 9

    return np.sum(errors) / denominator

def premove34_eps131(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 9
        window = x[start:start + 14]

        errors.extend(
            np.asarray(
                precover34a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 13

    return np.sum(errors) / denominator

def premove34_eps136(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = window_number * 9
        window = x[start:start + 15]

        errors.extend(
            np.asarray(
                precover43a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 14

    return np.sum(errors) / denominator

def premove34_eps132(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 9
        window = x[start:start + 14]

        errors.extend(
            np.asarray(
                precover34a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 13

    return np.sum(errors) / denominator

def premove34_eps137(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 1 + window_number * 9
        window = x[start:start + 15]

        errors.extend(
            np.asarray(
                precover43a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 14

    return np.sum(errors) / denominator

def premove34_eps133(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 2 + window_number * 9
        window = x[start:start + 14]

        errors.extend(
            np.asarray(
                precover34a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 13

    return np.sum(errors) / denominator

def premove34_eps138(x):
    # MATLAB reuses eps13 here rather than eps14.
    eps133_value = premove34_eps133(x)

    return eps133_value * (13 / 14)

def premove34_eps134(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 3 + window_number * 9
        window = x[start:start + 14]

        errors.extend(
            np.asarray(
                precover34a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 13

    return np.sum(errors) / denominator

def premove34_eps139(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 3 + window_number * 9
        window = x[start:start + 15]

        errors.extend(
            np.asarray(
                precover43a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 14

    return np.sum(errors) / denominator

def premove34_eps135(x):
    x = np.asarray(x, dtype=float).ravel()

    r1 = len(x) // 9
    errors = []

    for window_number in range(r1 - 1):
        start = 4 + window_number * 9
        window = x[start:start + 14]

        errors.extend(
            np.asarray(
                precover34a_python(window, 3)
            ).ravel()
        )

    denominator = (r1 - 1) * 13

    return np.sum(errors) / denominator

def premove34_eps141(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover34a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps146(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover43a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps142(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = 1 + window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover34a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps147(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = 1 + window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover43a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps143(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = 2 + window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover34a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps148(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = 2 + window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover43a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps144(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = 3 + window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover34a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps149(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = 3 + window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover43a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34_eps145(x):
    x = np.asarray(x, dtype=float).ravel()

    r2 = len(x) // 18
    errors = []

    for window_number in range(r2 - 1):
        start = 4 + window_number * 18
        window = x[start:start + 19]

        errors.extend(
            np.asarray(
                precover34a_python(window, 4)
            ).ravel()
        )

    denominator = (r2 - 1) * 18

    return np.sum(errors) / denominator

def premove34s1_python(x, verbose=False):
    eps1 = min(
        premove34_eps111(x),
        premove34_eps121(x),
        premove34_eps131(x),
        premove34_eps141(x),
    )

    eps2 = min(
        premove34_eps112(x),
        premove34_eps122(x),
        premove34_eps132(x),
        premove34_eps142(x),
    )

    eps3 = min(
        premove34_eps113(x),
        premove34_eps123(x),
        premove34_eps133(x),
        premove34_eps143(x),
    )

    eps4 = min(
        premove34_eps114(x),
        premove34_eps124(x),
        premove34_eps134(x),
        premove34_eps144(x),
    )

    eps6 = min(
        premove34_eps116(x),
        premove34_eps126(x),
        premove34_eps136(x),
        premove34_eps146(x),
    )

    eps7 = min(
        premove34_eps117(x),
        premove34_eps127(x),
        premove34_eps137(x),
        premove34_eps147(x),
    )

    eps8 = min(
        premove34_eps118(x),
        premove34_eps128(x),
        premove34_eps138(x),
        premove34_eps148(x),
    )

    eps9 = min(
        premove34_eps119(x),
        premove34_eps129(x),
        premove34_eps139(x),
        premove34_eps149(x),
    )

    phase_values = [eps1, eps2, eps3, eps4, eps6, eps7, eps8, eps9]

    if verbose:
        print("Python Premove34 phases:")
        for name, value in zip(
            ["Eps1", "Eps2", "Eps3", "Eps4", "Eps6", "Eps7", "Eps8", "Eps9"],
            phase_values
        ):
            print(f"{name}: {value:.15f}")

    return float(np.mean(phase_values))

def extract_epsilon_features(y, sr=44100, complexity_sr=2000):
    y = np.asarray(y, dtype=float).ravel()

    if sr != complexity_sr:
        divisor = gcd(sr, complexity_sr)
        y = resample_poly(
            y,
            complexity_sr // divisor,
            sr // divisor
        )

    return {
        "epsilon_premove1": premove1s1_python(y),
        "epsilon_premove2": premove2s1_python(y),
        "epsilon_premove3": premove3s1_python(y),
        "epsilon_premove4": premove4s1_python(y),
        "epsilon_premove23": premove23s1_python(y),
        "epsilon_premove34": premove34s1_python(y),
    }

def epsilon_premove_vector(x):
    """
    Return the six Premove values in the MATLAB complexML order:
    1s1, 2s1, 23s1, 3s1, 34s1, 4s1.
    """
    return np.array([
        premove1s1_python(x),
        premove2s1_python(x),
        premove23s1_python(x),
        premove3s1_python(x),
        premove34s1_python(x),
        premove4s1_python(x),
    ], dtype=float)

def _complexity_coefficients(XX, precompute_fn, normalized=False):
    XX = np.asarray(XX, dtype=float)

    if XX.ndim == 1:
        XX = XX[np.newaxis, :]

    if XX.ndim != 2:
        raise ValueError("XX must be a vector or a 2-D array")

    sums = np.zeros(6, dtype=float)

    for row in XX:
        eps = np.asarray(
            precompute_fn(row),
            dtype=float
        ).ravel()

        if eps.size != 6:
            raise ValueError(
                "The Premove function must return six values"
            )

        terms = np.log(np.abs(eps))

        if normalized:
            denominator = np.sum(np.abs(row))
            terms += np.log(
                np.abs(eps) / denominator
            )

        sums += terms

    scales = np.array([
        1 / 2,
        1 / 3,
        2 / 7,
        1 / 4,
        2 / 9,
        1 / 5
    ])

    coefficients = np.polyfit(
        np.log(scales),
        sums,
        1
    )

    slope = coefficients[0]
    intercept = coefficients[1]

    # MATLAB returns [a, b] = [intercept, slope]
    return np.array([intercept, slope])

def complexML20_python(x):
    x = np.asarray(x, dtype=float).ravel()

    return _complexity_coefficients(
        x[np.newaxis, :],
        epsilon_premove_vector,
        normalized=False
    )


def complexML21_python(x):
    x = np.asarray(x, dtype=float).ravel()

    return _complexity_coefficients(
        x[np.newaxis, :],
        epsilon_premove_vector,
        normalized=True
    )

def extract_complexML20_features(
    y,
    sr=44100,
    complexity_sr=500,
    segment_length=200
):
    y = np.asarray(y, dtype=float).ravel()

    # Resample the waveform
    if sr != complexity_sr:
        divisor = gcd(sr, complexity_sr)
        y = resample_poly(
            y,
            complexity_sr // divisor,
            sr // divisor
        )

    coefficients = []

    n_segments = len(y) // segment_length

    for i in range(n_segments):
        segment = y[
            i * segment_length:
            (i + 1) * segment_length
        ]

        scale = np.max(np.abs(segment))

        if scale == 0:
            normalized_segment = np.zeros_like(segment)
        else:
            normalized_segment = segment / scale

        coefficients.append(
            complexML20_python(normalized_segment)
        )

    coefficients = np.asarray(coefficients)

    return {
        "complexML20_a_mean": float(np.mean(coefficients[:, 0])),
        "complexML20_b_mean": float(np.mean(coefficients[:, 1])),
    }

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_COMPLEXML20_DIR = (
    _PROJECT_ROOT
    / "ComplexityE"
    / "codegen"
    / "dll"
    / "complexML20"
)

_complexML20_lib = None


def _load_complexML20_library():
    global _complexML20_lib

    if _complexML20_lib is None:
        _complexML20_lib = ctypes.CDLL(
            str(_COMPLEXML20_DIR / "complexML20.dylib")
        )

        _complexML20_lib.complexML20_initialize.argtypes = []
        _complexML20_lib.complexML20_initialize.restype = None

        _complexML20_lib.complexML20_terminate.argtypes = []
        _complexML20_lib.complexML20_terminate.restype = None

        _complexML20_lib.complexML20.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        _complexML20_lib.complexML20.restype = None

    return _complexML20_lib


def initialize_complexML20_c():
    lib = _load_complexML20_library()
    lib.complexML20_initialize()


def terminate_complexML20_c():
    lib = _load_complexML20_library()
    lib.complexML20_terminate()


def complexML20_c(x):
    lib = _load_complexML20_library()

    x = np.asarray(x, dtype=np.float64).reshape(1, -1)
    rows, cols = x.shape

    x_data = np.asfortranarray(x).ravel(order="F")
    x_size = np.array([rows, cols], dtype=np.int32)
    coeff = np.zeros(2, dtype=np.float64)

    lib.complexML20(
        x_data.ctypes.data_as(
            ctypes.POINTER(ctypes.c_double)
        ),
        x_size.ctypes.data_as(
            ctypes.POINTER(ctypes.c_int)
        ),
        coeff.ctypes.data_as(
            ctypes.POINTER(ctypes.c_double)
        ),
    )

    return coeff

def extract_complexML20_c_features(
    y,
    sr=44100,
    complexity_sr=500,
    segment_length=200
):
    y = np.asarray(y, dtype=float)

    if y.ndim == 2:
        # librosa format: (channels, samples)
        if y.shape[0] <= 8:
            y = np.mean(y, axis=0)
        else:
            # sample-first format: (samples, channels)
            y = np.mean(y, axis=1)

    y = y.ravel()

    if y.size == 0:
        raise ValueError("Audio waveform is empty")

    if sr != complexity_sr:
        divisor = gcd(sr, complexity_sr)

        y = resample_poly(
            y,
            complexity_sr // divisor,
            sr // divisor
        )

    coefficients = []

    n_segments = len(y) // segment_length

    for i in range(n_segments):
        segment = y[
            i * segment_length:
            (i + 1) * segment_length
        ]

        scale = np.max(np.abs(segment))

        if scale == 0:
            continue

        segment = segment / scale
        coefficients.append(
            complexML20_c(segment)
        )

    coefficients = np.asarray(coefficients)

    if coefficients.size == 0:
        raise ValueError(
            "No valid 200-sample segments were available"
        )

    return {
        "complexML20_a_mean": float(
            np.mean(coefficients[:, 0])
        ),
        "complexML20_b_mean": float(
            np.mean(coefficients[:, 1])
        ),
    }
