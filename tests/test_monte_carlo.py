"""Matrix 2 against thousands of simulated surveys: the errors it claims are the errors that really occur."""

import numpy as np
import pytest
from simulated_surveys import SURVEYS, N, matrix_2, measured_covariance, mismatch, pulls, true_supernovae


@pytest.fixture(scope="module")
def table():
    return true_supernovae()[0]


@pytest.fixture(scope="module")
def measured():
    return measured_covariance(*true_supernovae())


def test_measured_covariance_is_matrix_2(table, measured):
    C = matrix_2(table)
    ratio = np.diag(measured) / np.diag(C)
    assert ratio.mean() == pytest.approx(1.0, abs=0.003) and np.abs(ratio - 1).max() < 5 * np.sqrt(2 / SURVEYS)
    p = pulls(measured, C)
    assert abs(p.mean()) < 0.15 and p.std() == pytest.approx(1.0, abs=0.08) and np.abs(p).max() < 5.5
    for a, b in ((5, N - 2), (40, N - 1)):  # the supernovae seen twice
        assert C[a, b] > 0.01 and measured[a, b] == pytest.approx(C[a, b], rel=0.03)


@pytest.mark.parametrize(
    "wrong",
    [
        dict(leave_out=["calibration"]),
        dict(leave_out=["dust"]),
        dict(leave_out=["redshift"]),
        dict(standardization__sigma_int=0.09),
        dict(uncertainties__lensing_coeff=0.04),
        dict(uncertainties__sigma_vpec_kms=225.0),
        dict(standardization__beta=2.9),
    ],
    ids=lambda d: str(next(iter(d.values()))) + " " + next(iter(d)),
)
def test_the_comparison_notices_every_wrong_term(table, measured, wrong):
    """The test above is only worth something if it fails for a wrong matrix, even a slightly wrong one."""
    assert mismatch(measured, matrix_2(table)) < 1.5
    assert mismatch(measured, matrix_2(table, **wrong)) > 2


def test_the_comparison_notices_missing_duplicates(table, measured):
    C = matrix_2(table, leave_out=["duplicates"])
    assert measured[5, N - 2] - C[5, N - 2] > 0.01 and measured[40, N - 1] - C[40, N - 1] > 0.01
