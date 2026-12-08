"""Offline tests on synthetic EEG - no downloads needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eegmi.alignment import align, align_online, align_per_subject, reference_matrix  # noqa: E402
from eegmi.data import make_synthetic, parse_subjects  # noqa: E402
from eegmi.evaluate import evaluate, loso_splits, summarise  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return make_synthetic(n_subjects=4, n_trials=40)


def test_parse_subjects():
    assert parse_subjects("1-3,7, 2") == [1, 2, 3, 7]


def test_alignment_whitens_each_subject(data):
    X, _, groups = data
    Xa = align_per_subject(X, groups)
    for g in np.unique(groups):
        ref = reference_matrix(Xa[groups == g])
        assert np.allclose(ref, np.eye(X.shape[1]), atol=1e-6)


def test_alignment_uses_only_that_subjects_data(data):
    X, _, groups = data
    one = X[groups == 1]
    assert np.allclose(align_per_subject(X, groups)[groups == 1], align(one))


def test_loso_never_leaks(data):
    _, _, groups = data
    seen = []
    for s, train, test in loso_splits(groups):
        assert set(groups[test]) == {s} and s not in set(groups[train])
        seen.append(s)
    assert seen == sorted(set(groups))


def test_evaluate_beats_chance_and_alignment_helps(data):
    X, y, groups = data
    summary = summarise(evaluate(X, y, groups, pipelines=["TS+LR"], verbose=False)).set_index("aligned")
    assert summary.loc[True, "mean_accuracy"] > 0.7
    assert summary.loc[True, "mean_accuracy"] >= summary.loc[False, "mean_accuracy"]


def test_unknown_pipeline_is_rejected(data):
    X, y, groups = data
    with pytest.raises(ValueError, match="Unknown pipeline"):
        evaluate(X, y, groups, pipelines=["nope"])


def test_eegnet_learns_synthetic(data):
    pytest.importorskip("torch")
    from eegmi.eegnet import EEGNetClassifier
    X, y, groups = data
    one = groups == 1
    clf = EEGNetClassifier(epochs=15).fit(X[one][:30], y[one][:30])
    assert (clf.predict(X[one][30:]) == y[one][30:]).mean() > 0.6
    assert 1000 < clf.n_params_ < 5000


def test_mirror_index_swaps_hemispheres():
    from eegmi.mirror import mirror_index
    names = ["Fz", "C3", "Cz", "C4", "FC1", "FC2", "CP5"]
    perm = mirror_index(names)
    assert [names[i] for i in perm] == ["Fz", "C4", "Cz", "C3", "FC2", "FC1", "CP5"]


def test_mirror_commutes_with_alignment(data):
    from eegmi.mirror import mirror
    X, y, groups = data
    perm = np.array([1, 0, 3, 2, 5, 4, 7, 6])
    one = X[groups == 1]
    a = mirror(align(one), y[groups == 1], perm)[0]
    b = align(mirror(one, y[groups == 1], perm)[0])
    assert np.allclose(a, b, atol=1e-8)


def test_mirror_augmented_pipeline_runs(data):
    X, y, groups = data
    names = ["C3", "C4", "FC1", "FC2", "CP1", "CP2", "C5", "C6"]
    res = evaluate(X, y, groups, pipelines=["CSP+LDA+mirror"], alignment=(True,), ch_names=names, verbose=False)
    assert len(res) == 4 and res["accuracy"].between(0, 1).all()


def test_checkpoint_resumes(data, tmp_path):
    X, y, groups = data
    ck = tmp_path / "r.csv"
    first = evaluate(X, y, groups, pipelines=["CSP+LDA"], alignment=(False,), test_subjects={1, 2},
                     checkpoint=ck, verbose=False)
    again = evaluate(X, y, groups, pipelines=["CSP+LDA"], alignment=(False,), checkpoint=ck, verbose=False)
    assert len(first) == 2 and sorted(again["subject"]) == [3, 4]


def test_shrunk_alignment_is_between_raw_and_full(data):
    X, _, groups = data
    one = X[groups == 1]
    assert np.allclose(align(one, shrink=0.0), align(one))
    full = reference_matrix(align(one))
    half = reference_matrix(align(one, shrink=0.5))
    assert np.allclose(full, np.eye(X.shape[1]), atol=1e-6) and not np.allclose(half, np.eye(X.shape[1]), atol=1e-3)


def test_pick_motor_channels():
    from eegmi.data import MOTOR_CHANNELS, pick_channels
    X = np.zeros((2, 4, 10))
    Xp, names = pick_channels(X, ["Fp1", "C3..", "Cz", "O1"], MOTOR_CHANNELS)
    assert Xp.shape == (2, 2, 10) and names == ["C3..", "Cz"]


def test_alignment_works_at_eeg_scale(data):
    """Real EEG is in volts (~1e-5): alignment must still whiten, not be clipped away."""
    X, _, groups = data
    one = X[groups == 1] * 1e-5
    assert np.allclose(reference_matrix(align(one)), np.eye(X.shape[1]), atol=1e-6)


def test_online_alignment_is_causal_and_ends_at_offline(data):
    X, _, groups = data
    Xs = X[groups == groups[0]]
    online = align_online(Xs)
    # the last trial sees every trial, so it is aligned exactly like offline alignment
    np.testing.assert_allclose(online[-1], align(Xs)[-1], rtol=1e-6, atol=1e-9)
    # changing later trials never changes earlier aligned trials (no look-ahead)
    changed = Xs.copy()
    changed[10:] *= 3.0
    np.testing.assert_allclose(align_online(changed)[:10], online[:10])


def test_online_alignment_works_at_eeg_scale(data):
    X, _, groups = data
    Xs = X[groups == groups[0]] * 1e-6                      # volts
    online = align_online(Xs)
    np.testing.assert_allclose(online[-1], align(Xs)[-1], rtol=1e-6, atol=1e-9)
    assert np.isfinite(online).all() and np.abs(online).max() > 1e-3   # whitened, not clipped to ~0
