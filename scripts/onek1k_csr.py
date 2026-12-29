"""Read contiguous cell ranges from an HDF5-backed CSR matrix."""

from scipy.sparse import csr_matrix


class CSRRows:
    def __init__(self, group):
        self.data = group["data"]
        self.indices = group["indices"]
        self.indptr = group["indptr"]
        self.shape = tuple(group.attrs["shape"])

    def __getitem__(self, rows: slice):
        # Read three contiguous arrays instead of fetching and concatenating a pair per cell.
        start, stop, stride = rows.indices(self.shape[0])
        if stride != 1 or stop < start:
            raise ValueError("CSR reads require a contiguous forward row slice.")
        pointers = self.indptr[start:stop + 1]
        lo, hi = int(pointers[0]), int(pointers[-1])
        return csr_matrix((self.data[lo:hi], self.indices[lo:hi], pointers - lo),
                          shape=(stop - start, self.shape[1]))
