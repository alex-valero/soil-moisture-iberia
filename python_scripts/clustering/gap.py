"""
Gap statistic (Tibshirani, Walther and Hastie 2001, J. R. Statist. Soc. B 63(2), 411-423) to choose the
number of groups k of the Ward clustering, with k = 1 ("no groups") as a possible answer.

  W_k      within-cluster dispersion of the data cut into k groups: sum over the pixels of the squared
           Euclidean distance to the mean curve of their group (eqs. 1-2 of the paper with the squared
           Euclidean distance). It always decreases with k, with or without groups.
  W*_kb    the same for reference data set b (b = 1 .. B) with NO groups, clustered with the same method.
  Gap(k)   = mean over b of log(W*_kb) - log(W_k)   (eq. 3 and step 2 of section 4)
  s_k      = sqrt(1 + 1/B) * sd_k, sd_k = standard deviation of the B values log(W*_kb)   (section 4)
  k_hat    = smallest k with Gap(k) >= Gap(k+1) - s_(k+1)   (section 4)

Reference data, method (b) of section 4: uniform over a box aligned with the principal components of
the data. The columns of the data are centred (mean 0), X = U D V^T (SVD), X' = X V, uniform values Z'
are drawn over the range of each column of X', and Z = Z' V^T (plus the column means taken off before).
The data are computed ONCE; only the reference is random, so only the reference is repeated B times.
"""
import numpy as np

from clustering.hierarchical import cut_tree, ward_linkage


def within_cluster_dispersion(curves, labels):
    """W: sum over all rows of the squared Euclidean distance to the mean row of their group."""
    dispersion = 0.0
    for group in np.unique(labels):
        members = curves[labels == group]
        dispersion = dispersion + np.sum((members - members.mean(axis=0)) ** 2)
    return dispersion


def ward_dispersions(curves, max_k):
    """W_k of the Ward tree of `curves` cut into k = 1 .. max_k groups (one tree, cut max_k times)."""
    tree = ward_linkage(curves)
    dispersions = np.zeros(max_k)
    for k in range(1, max_k + 1):
        labels = cut_tree(tree, k)
        if len(np.unique(labels)) != k:
            raise ValueError(f"the Ward tree could not be cut into exactly {k} groups")
        dispersions[k - 1] = within_cluster_dispersion(curves, labels)
    return dispersions


def pca_box_reference(curves, random_generator):
    """One reference data set with no groups, same size as `curves` (method (b) of the paper)."""
    column_means = curves.mean(axis=0)
    centred = curves - column_means
    _, _, v_transposed = np.linalg.svd(centred, full_matrices=False)
    v = v_transposed.T
    rotated = centred @ v                                   # X' = X V
    low = rotated.min(axis=0)
    high = rotated.max(axis=0)
    uniform = random_generator.uniform(low, high, size=rotated.shape)   # Z', column by column
    return uniform @ v_transposed + column_means            # Z = Z' V^T, back to the original space


def gap_statistic(curves, max_k, n_references, seed):
    """
    Gap statistic of the Ward clustering of `curves` for k = 1 .. max_k, with n_references (B)
    reference data sets drawn with a random generator started from `seed` (same seed, same result).
    Returns a dict of arrays indexed by k - 1 (k, log_w, log_w_reference, gap, sd, s) and best_k.
    best_k is None if no k < max_k satisfies the rule.
    """
    log_w = np.log(ward_dispersions(curves, max_k))

    random_generator = np.random.default_rng(seed)
    log_w_references = np.zeros((n_references, max_k))
    for b in range(n_references):
        reference = pca_box_reference(curves, random_generator)
        log_w_references[b] = np.log(ward_dispersions(reference, max_k))

    log_w_reference = log_w_references.mean(axis=0)
    gap = log_w_reference - log_w
    sd = log_w_references.std(axis=0)                      # 1/B inside, as in step 3 of the paper
    s = np.sqrt(1 + 1 / n_references) * sd

    best_k = None
    for k in range(1, max_k):
        # arrays start at k = 1, so k is at position k - 1 and k + 1 at position k
        if gap[k - 1] >= gap[k] - s[k]:
            best_k = k
            break

    return {"k": np.arange(1, max_k + 1), "log_w": log_w, "log_w_reference": log_w_reference,
            "gap": gap, "sd": sd, "s": s, "best_k": best_k}
