"""Unit and integration tests for UrbanAccess Phase D07 experimentation engine."""

import json
from pathlib import Path

import pandas as pd
import pytest

from urbanaccess.experimentation import (
    CheckpointManager,
    ScenarioDatasetCache,
    build_experiment_inventory,
    load_frozen_protocol,
    summarize_benchmark_table,
)
from urbanaccess.experimentation.ablation import ABLATION_PAIRS, compute_ablation_results
from urbanaccess.paths import get_project_paths


def test_frozen_protocol_and_inventory_determinism() -> None:
    """Verify frozen protocol loading, hash stability, and deterministic inventory."""
    paths = get_project_paths()
    proto, p_hash = load_frozen_protocol(paths.configs / "final_experiment_protocol.yaml")
    assert proto["version"] == "1.0.0-D07-frozen"

    cv_folds = json.loads(
        (paths.data_manifests / "d02_grouped_cv_folds.json").read_text(encoding="utf-8")
    )
    inv1, meta1 = build_experiment_inventory(
        proto, cv_folds, {"accessibility_tracts_content_sha256": "ABC"}
    )
    inv2, meta2 = build_experiment_inventory(
        proto, cv_folds, {"accessibility_tracts_content_sha256": "ABC"}
    )

    assert inv1.equals(inv2)
    assert meta1 == meta2
    assert len(inv1) > 2000
    assert "E03" in set(inv1["experiment_group"])
    assert "E09" in set(inv1["experiment_group"])


def test_checkpoint_atomic_resume_and_hash_guards(tmp_path: Path) -> None:
    """Verify checkpoint state transitions and protocol/input hash mismatch rejection."""
    ckpt_path = tmp_path / "ckpt.json"
    mgr = CheckpointManager(ckpt_path, protocol_hash="P1", input_hashes={"a": "1"})
    mgr.mark_group("E01", "running")
    assert mgr.get_group_status("E01") == "running"
    mgr.mark_group("E01", "completed", {"rows": 6})
    assert mgr.get_group_status("E01") == "completed"

    # Resume with matching hashes succeeds
    mgr2 = CheckpointManager(ckpt_path, protocol_hash="P1", input_hashes={"a": "1"})
    mgr2.load_for_resume()
    assert mgr2.get_group_status("E01") == "completed"

    # Resume with mismatched protocol hash must fail
    mgr_bad_p = CheckpointManager(ckpt_path, protocol_hash="P2", input_hashes={"a": "1"})
    with pytest.raises(ValueError, match="Protocol hash mismatch"):
        mgr_bad_p.load_for_resume()

    # Resume with mismatched input hash must fail
    mgr_bad_i = CheckpointManager(ckpt_path, protocol_hash="P1", input_hashes={"a": "2"})
    with pytest.raises(ValueError, match="Input hash mismatch"):
        mgr_bad_i.load_for_resume()


def test_ablation_and_descriptive_aggregation_helpers() -> None:
    """Verify matched ablation calculation and descriptive summary statistics."""
    assert len(ABLATION_PAIRS) == 7
    methods = [
        "B02_support_ranking",
        "B03_weighted_support_ranking",
        "B03_weighted_support_ranking__mean_weighted_support",
        "B04_single_scenario_exact",
        "B05_unweighted_multiscenario_exact",
        "B05_unweighted_multiscenario_exact__worst_case",
        "M01_pamps_mean",
        "M02_pamps_worst",
    ]
    rows = []
    for idx, m in enumerate(methods):
        for cid in ("c1", "c2"):
            rows.append(
                {
                    "city_id": cid,
                    "method_id": m,
                    "worst_coverage": 0.30 + idx * 0.01,
                    "mean_coverage": 0.40 + idx * 0.01,
                    "mean_pairwise_redundancy": 0.60 - idx * 0.01,
                }
            )
    df = pd.DataFrame(rows)
    abl = compute_ablation_results(df)
    assert len(abl) == 7 * 3

    summary = summarize_benchmark_table(df, ["method_id"])
    assert len(summary) == len(methods) * 3


def test_cache_partition_isolation() -> None:
    """Verify ScenarioDatasetCache isolates city subsets cleanly."""
    paths = get_project_paths()
    tx_dir = paths.data_processed / "transactions"
    if not (tx_dir / "walking_30m_p35.parquet").is_file():
        pytest.skip("D02 transactions not found")

    cache = ScenarioDatasetCache(tx_dir)
    ds_austin = cache.get_subset("walking_30m_p35", ["austin"], "test_austin")
    ds_boston = cache.get_subset("walking_30m_p35", ["boston"], "test_boston")
    assert set(ds_austin.city_ids) == {"austin"}
    assert set(ds_boston.city_ids) == {"boston"}
    assert set(ds_austin.geoids).isdisjoint(set(ds_boston.geoids))
