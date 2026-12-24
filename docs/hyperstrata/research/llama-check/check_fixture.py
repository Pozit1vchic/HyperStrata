"""Cross-check the output from roundtrip.cpp via the upstream gguf-py package."""
import sys
import numpy as np
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
t, = r.tensors
assert t.name == "audit.tensor" and t.n_bytes == 384
np.testing.assert_array_equal(t.data.reshape(3, 32), (np.arange(96, dtype=np.float32).reshape(3,32)-48)/16)
print("GGUF-PY CROSS-READ: stored_dims=%s array_shape=%s data=OK" % (t.shape.tolist(),t.data.shape))
