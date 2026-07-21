"""Graph-index construction for the GemNet encoder.

GemNet's forward pass does not build its own neighbor graph. Instead it expects a
collection of precomputed index tensors describing edges and triplets (c -> a <- b).
In the reference implementation these are produced by
:class:`gemnet.training.data_container.DataContainer` from a batch of molecules.

Here we reproduce only the triplet-based indexing (GemNet-T / GemNet-dT) and adapt it
to operate directly on a PyTorch Geometric mini-batch ``(z, pos, batch)`` rather than
on the original npz dataset. The two ``numba``-compiled helpers from the reference
(``repeat_blocks`` and ``ragged_range``) are reimplemented in pure NumPy so that this
module has no numba dependency.

Adapted from the PyTorch implementation of GemNet by Gasteiger et al.
(https://github.com/TUM-DAML/gemnet_pytorch, MIT License; see GEMNET_LICENSE).
"""

import numpy as np
import scipy.sparse as sp
import torch


def _bmat_fast(mats: list[sp.csr_matrix]) -> sp.csr_matrix:
    """Combine per-molecule adjacency matrices into one block-diagonal sparse matrix.

    This mirrors :meth:`DataContainer._bmat_fast`; the block offsets reproduce the
    global atom indices of the PyG batch (atoms are stored molecule-by-molecule).
    """
    assert len(mats) > 0
    new_data = np.concatenate([mat.data for mat in mats])

    ind_offset = np.zeros(1 + len(mats), dtype="int32")
    ind_offset[1:] = np.cumsum([mat.shape[0] for mat in mats])
    new_indices = np.concatenate([mats[i].indices + ind_offset[i] for i in range(len(mats))])

    indptr_offset = np.zeros(1 + len(mats))
    indptr_offset[1:] = np.cumsum([mat.nnz for mat in mats])
    new_indptr = np.concatenate(
        [mats[i].indptr[i >= 1 :] + indptr_offset[i] for i in range(len(mats))]
    )

    shape = (ind_offset[-1], ind_offset[-1])

    if len(new_data) == 0:
        return sp.csr_matrix(shape)

    return sp.csr_matrix((new_data, new_indices, new_indptr), shape=shape)


def _ragged_range(sizes: np.ndarray) -> np.ndarray:
    """Pure-NumPy replacement for the numba ``ragged_range`` helper.

    Example: ``sizes = [1, 3, 2]`` -> ``[0,  0, 1, 2,  0, 1]``.
    """
    sizes = np.asarray(sizes)
    if len(sizes) == 0 or sizes.sum() == 0:
        return np.array([], dtype="int32")
    a = np.arange(sizes.max())
    indices = np.empty(int(sizes.sum()), dtype="int32")
    start = 0
    for size in sizes:
        end = start + size
        indices[start:end] = a[:size]
        start = end
    return indices


def _get_triplets(idx_s: np.ndarray, idx_t: np.ndarray, edge_ids: sp.csr_matrix):
    """Triplets c -> a <- b (drops the degenerate case c == b).

    Identical logic to :meth:`DataContainer.get_triplets`.
    """
    id3_expand_ba = edge_ids[idx_s].data.astype("int32").flatten()
    id3_reduce_ca = edge_ids[idx_s].tocoo().row.astype("int32").flatten()

    id3_i = idx_t[id3_reduce_ca]
    id3_k = idx_s[id3_expand_ba]
    mask = id3_i != id3_k
    return id3_expand_ba[mask], id3_reduce_ca[mask]


def build_triplet_inputs(
    z: torch.Tensor,
    pos: torch.Tensor,
    batch: torch.Tensor,
    cutoff: float,
) -> dict[str, torch.Tensor]:
    """Build the GemNet-T index tensors for a PyG mini-batch.

    Atoms within ``cutoff`` (Angstrom) of one another are connected by an edge; edges
    are made undirected and ordered so that opposite directions can be paired via
    ``id_swap``. Triplets are then enumerated for the triplet message-passing block.

    Args:
        z: Atomic numbers, shape ``[nAtoms]``.
        pos: Atom positions, shape ``[nAtoms, 3]``.
        batch: Molecule assignment per atom, shape ``[nAtoms]``.
        cutoff: Edge cutoff distance in Angstrom.

    Returns:
        Dict of ``torch.long`` tensors on ``z.device`` with keys ``id_c``, ``id_a``,
        ``id_undir``, ``id_swap``, ``id3_expand_ba``, ``id3_reduce_ca`` and ``Kidx3``.
    """
    device = z.device
    R = pos.detach().cpu().numpy().astype("float32")
    batch_np = batch.detach().cpu().numpy()

    # Per-molecule adjacency (block diagonal across the batch).
    n_mol = int(batch_np.max()) + 1
    adj_matrices = []
    for m in range(n_mol):
        sel = np.where(batch_np == m)[0]
        n = len(sel)
        Rm = R[sel]
        d_ij = np.linalg.norm(Rm[:, None, :] - Rm[None, :, :], axis=-1)
        adj = sp.csr_matrix(d_ij <= cutoff)
        adj -= sp.eye(n, dtype=bool)
        adj_matrices.append(adj)

    adj_matrix = _bmat_fast(adj_matrices)
    # Entry A_ij denotes edge j -> i, i.e. target = i (row), source = j (column).
    idx_t, idx_s = adj_matrix.nonzero()

    def _empty_inputs() -> dict[str, torch.Tensor]:
        keys = [
            "id_c", "id_a", "id_undir", "id_swap", "id3_expand_ba", "id3_reduce_ca", "Kidx3",
        ]
        return {k: torch.zeros(0, dtype=torch.long, device=device) for k in keys}

    if len(idx_t) == 0:
        return _empty_inputs()

    # Reorder edges so that edge i and edge i + nEdges/2 are opposite directions:
    # [[0,1],[0,2], ..., [1,0],[2,0], ...]
    edges = np.stack([idx_t, idx_s], axis=0)
    mask = edges[0] < edges[1]
    edges = edges[:, mask]
    edges = np.concatenate([edges, edges[::-1]], axis=-1).astype("int32")
    idx_t, idx_s = edges[0], edges[1]

    indices = np.arange(len(mask) / 2, dtype="int32")
    id_undir = np.concatenate(2 * [indices], axis=-1).astype("int32")

    id_c = idx_s  # source atom c
    id_a = idx_t  # target atom a

    n_undir_edges = int(len(idx_s) / 2)
    ind = np.arange(n_undir_edges, dtype="int32")
    id_swap = np.concatenate([ind + n_undir_edges, ind])

    # Assign an edge id to each (target, source) pair.
    edge_ids = sp.csr_matrix(
        (np.arange(len(idx_s)), (idx_t, idx_s)), shape=adj_matrix.shape, dtype="int32"
    )

    id3_expand_ba, id3_reduce_ca = _get_triplets(idx_s, idx_t, edge_ids)
    # We want c -> a <- k, so map k -> a -> c onto c -> a via id_swap.
    id3_reduce_ca = id_swap[id3_reduce_ca]

    # The efficient triplet implementation needs id3_reduce_ca grouped/sorted so that
    # Kidx3 indexes neighbours into a dense matrix.
    if len(id3_reduce_ca) > 0:
        idx_sorted = np.argsort(id3_reduce_ca)
        id3_reduce_ca = id3_reduce_ca[idx_sorted]
        id3_expand_ba = id3_expand_ba[idx_sorted]
        _, k_counts = np.unique(id3_reduce_ca, return_counts=True)
        kidx3 = _ragged_range(k_counts)
    else:
        kidx3 = np.array([], dtype="int32")

    out = {
        "id_c": id_c,
        "id_a": id_a,
        "id_undir": id_undir,
        "id_swap": id_swap,
        "id3_expand_ba": id3_expand_ba,
        "id3_reduce_ca": id3_reduce_ca,
        "Kidx3": kidx3,
    }
    return {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in out.items()}
