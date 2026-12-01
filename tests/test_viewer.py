"""Matrix value window (web app + `sncov view`)."""
import numpy as np
import pytest

from sncov.cli import main as cli_main
from sncov.export import write_cov
from sncov.viewer import MAX_WINDOW, format_window, matrix_window, order_index


@pytest.fixture
def C():
    A = np.random.default_rng(4).normal(size=(25, 25))
    return A @ A.T + 25 * np.eye(25)


def test_window_values_and_labels(C):
    names = [f"SN{i}" for i in range(25)]
    W = matrix_window(C, names, 3, None, 5)
    assert W.shape == (5, 5) and list(W.index) == names[3:8] and list(W.columns) == names[3:8]
    np.testing.assert_array_equal(W.to_numpy(), C[3:8, 3:8])


def test_off_diagonal_block_and_clamping(C):
    names = list(map(str, range(25)))
    W = matrix_window(C, names, 0, 20, 10)          # column start clamped to 15
    np.testing.assert_array_equal(W.to_numpy(), C[0:10, 15:25])
    assert W.attrs["col_range"] == (15, 24)
    assert matrix_window(C, names, 0, 0, 50).shape == (MAX_WINDOW, MAX_WINDOW)


def test_correlation_window(C):
    W = matrix_window(C, list(map(str, range(25))), 0, 0, 4, "correlation")
    d = np.sqrt(np.diag(C))
    np.testing.assert_allclose(W.to_numpy(), C[:4, :4] / np.outer(d[:4], d[:4]))
    np.testing.assert_allclose(np.diag(W.to_numpy()), 1.0)


def test_window_follows_redshift_order(C):
    z = np.linspace(1, 0, 25)                       # reverse order
    o = order_index(z, 25, "z")
    W = matrix_window(C, list(map(str, range(25))), 0, 0, 3, order=o)
    np.testing.assert_array_equal(W.to_numpy(), C[np.ix_([24, 23, 22], [24, 23, 22])])
    assert "covariance window" in format_window(W)


def test_cli_view(tmp_path, C, capsys):
    p = write_cov(tmp_path / "c.cov", C)
    assert cli_main(["view", str(p), "--row", "2", "--size", "3", "--csv", str(tmp_path / "w.csv")]) == 0
    out = capsys.readouterr().out
    assert "rows 2-4" in out and (tmp_path / "w.csv").exists()
