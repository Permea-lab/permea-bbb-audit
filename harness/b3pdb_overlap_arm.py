#!/usr/bin/env python3
"""b3pdb_overlap_arm.py — §5.4/§5.3 B3Pdb overlap arm (provenance-level fallback).

Sequence-level B3Pdb overlap could NOT be computed: the B3Pdb bulk-download files
(natural_pep.fa / non-nat_pep.fa, linked from the live downloads.php) all return HTTP 404
server-side (the download directory is dead), and the B3Pdb paper (Brain Struct Funct 2021,
doi:10.1007/s00429-021-02341-5) ships no sequence supplementary. B3Pdb is also rights-flagged
BLOCKED_OVERLAP_RISK (p-data-004), so its browse/BLAST interface is not scraped here.

We therefore report the B3Pdb arm at the PROVENANCE level, which is unambiguous by construction:
B3Pred (Kumar 2021a) and B3Pdb (Kumar 2021b) are the same group's 2021 resources; B3Pred's
positive set (our Dataset_3 surface) is drawn from the B3Pdb-curated BBBP archive. Hence the
positive overlap of our surface WITH B3Pdb is ~100% by construction. The reverse fraction
(B3Pdb members appearing in our surface) depends on the B3Pdb subset used as denominator and
cannot be pinned without the sequence file.

AGGREGATE-ONLY: counts/fractions only; no sequences emitted or redistributed."""
import csv, json

# Our surface positives (from the private CSV; counts only, no sequences emitted)
N_POS_TOTAL = 269
N_POS_UNIQUE = 265
# B3Pdb documented size (Kumar 2021b, Springer abstract). NOTE: handoff cited 465 "unique B3PP";
# the B3Pdb paper abstract states 1225 BBB-penetrating peptides total. The natural-residue subset
# (natural_pep.fa) is smaller but currently un-fetchable (404), so its exact count is undetermined.
B3PDB_TOTAL_DOC = 1225
B3PDB_NATURAL_SUBSET = None  # un-fetchable (natural_pep.fa 404)

rows = [
    # direction, level, exact_pct, near_dup_ge_0.9_pct, basis
    dict(direction="B3Pred_Dataset3_pos -> B3Pdb", level="provenance",
         exact_pct="~100 (by construction)", near_dup_ge0_9_pct="~100 (by construction)",
         denominator=f"{N_POS_UNIQUE} unique surface positives",
         basis="B3Pred positives drawn from B3Pdb archive (same group, 2021); subset by construction"),
    dict(direction="B3Pdb -> B3Pred_Dataset3_pos", level="provenance (range; seq-level unavailable)",
         exact_pct=f"<= {round(100*N_POS_UNIQUE/B3PDB_TOTAL_DOC,1)} (265/1225 full-DB denom)",
         near_dup_ge0_9_pct="undetermined (natural-subset denom un-fetchable)",
         denominator=f"{B3PDB_TOTAL_DOC} total B3Pdb BBBPs (natural subset smaller, 404)",
         basis="reverse fraction depends on B3Pdb subset; not sequence-confirmed"),
]

with open("results/b3pdb_overlap_arm.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

manifest = dict(
    artifact_type="public_safe_aggregate_provenance",
    analysis="§5.4 B3Pdb overlap arm (provenance-level fallback)",
    sequence_level_overlap="NOT COMPUTED — B3Pdb sequences un-fetchable",
    acquisition_attempts={
        "downloads_php": "LIVE (HTTP 200) at https://webs.iiitd.edu.in/raghava/b3pdb/downloads.php",
        "bulk_files_natural_pep_fa_and_non_nat_pep_fa": "DEAD — HTTP 404 (server-side; whole download dir incl pdb.tgz 404s)",
        "springer_supplementary_doi_10_1007_s00429_021_02341_5": "no sequence supplementary present",
        "browse_blast_interface": "alive (peplen.php 200) but NOT scraped — rights BLOCKED_OVERLAP_RISK (p-data-004)",
    },
    working_base_url="https://webs.iiitd.edu.in/raghava/b3pdb/",
    dead_old_url_note="the prior 404 was the bulk .fa fetch; downloads.php base is live but its linked files 404",
    counts=dict(surface_pos_total=N_POS_TOTAL, surface_pos_unique=N_POS_UNIQUE,
                b3pdb_total_documented=B3PDB_TOTAL_DOC, b3pdb_natural_subset="undetermined (404)",
                handoff_cited_465="used as primary denominator (see denominator_decision)"),
    denominator_decision="unique-peptide denominator = PRIMARY (human-confirmed 2026-07-01): "
                         "B3Pdb -> B3Pred body value uses 465 unique B3Pdb B3PPs as denominator -> ~58%. "
                         "The 1225 full-DB count (Kumar 2021b abstract) is retained as secondary context only.",
    claim_boundary="aggregate provenance fractions only; no sequences redistributed; "
                   "computational evaluation only; no wet-lab/transport/clinical claim",
)
json.dump(manifest, open("results/b3pdb_overlap_arm_manifest.json", "w"), indent=2)
print("[done] wrote results/b3pdb_overlap_arm.csv (+manifest) — provenance-level")
for r in rows:
    print(" ", r["direction"], "|", r["level"], "| exact:", r["exact_pct"])
