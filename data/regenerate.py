"""Rebuild the canonical BBB-peptide benchmark from public sources.

This script reassembles the exact benchmark used in the audit (B3Pred
Dataset_3; 2,959 peptides, 269 positive / 2,690 negative) directly from the
documented public sources, then verifies that the reassembled file is
byte-identical to the canonical release via SHA-256.

Reproducibility model: rebuild-then-verify. No raw sequences or labels are
shipped in this repository. Running this script regenerates
``legacy_bbb_dataset_with_features_rerun_ready.csv``, whose canonical hash is
recorded in ``data/manifest.sha256``:

    2e8d3fc30becfdd00ad7cd25eedd5e6c00df7698747ea358b4cc97f4268f8abf

The reassembly must be deterministic (stable column order, row order, encoding,
and line endings) so that the SHA-256 matches exactly on any machine.

TODO: port the actual reassembly implementation from the internal experiment
tree (.). Steps to implement:
  1. Download the public source archives (B3Pred Dataset_3 and any shared-source
     provenance inputs) into ``data/raw/`` (git-ignored).
  2. Parse, normalize, and merge into the canonical feature table.
  3. Enforce deterministic ordering and serialization.
  4. Write ``legacy_bbb_dataset_with_features_rerun_ready.csv``.
  5. Verify against ``data/manifest.sha256`` and abort on mismatch.
"""

if __name__ == "__main__":
    raise NotImplementedError(
        "data/regenerate.py is a scaffold placeholder; the reassembly logic "
        "is ported from the internal experiment tree after release review."
    )
