import numpy as np

from probebench.report import interp_pr


def test_tied_scores_share_one_threshold():
    scores = np.array([0.8, 0.8, 0.2])
    for labels in ([1, 0, 0], [0, 1, 0]):
        precision, ap = interp_pr(np.array(labels), scores)
        assert ap == 0.5
        np.testing.assert_allclose(precision, 0.5)
