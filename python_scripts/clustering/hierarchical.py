"""
Agglomerative hierarchical clustering (Ward) of pixel curves, with scipy.cluster.hierarchy.

Two different things are needed:
  1. The distance between two PIXELS: the Euclidean distance between their curves, after removing
     each curve's own mean (level removed, amplitude kept). Two pixels are close when they change by
     the same amount, with the same shape and in the same years.
  2. The distance between two GROUPS of pixels (the "linkage"): Ward. It merges, at each step, the two
     groups whose union increases the spread inside the group the least:
         Delta(A, B) = nA * nB / (nA + nB) * || mean curve of A - mean curve of B ||^2
     For two single pixels this is half their squared Euclidean distance, so step 1 and step 2 agree
     at the start; they only differ once groups have several pixels.
"""
from scipy.cluster.hierarchy import fcluster, linkage


def centred_curves(curves):
    """Each row (pixel curve) minus its own mean in time: the level is removed, the amplitude kept."""
    return curves - curves.mean(axis=1, keepdims=True)


def ward_linkage(curves):
    """Ward tree of the rows of `curves`, with the Euclidean distance (scipy's linkage matrix)."""
    return linkage(curves, method="ward", metric="euclidean")


def cut_tree(tree, n_clusters):
    """Cut the tree into exactly n_clusters groups. Returns one label per pixel, 0 .. n_clusters - 1."""
    labels_from_1 = fcluster(tree, t=n_clusters, criterion="maxclust")
    return labels_from_1 - 1
