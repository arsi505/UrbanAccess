"""UrbanAccess ingestion and D01 integrity audit package."""

from urbanaccess.ingestion.archive import (
    ArchiveMemberInfo,
    is_safe_archive_path,
    list_city_members,
    open_city_csv_stream,
    validate_zip_archive,
)
from urbanaccess.ingestion.audit import (
    audit_accessibility_statistics,
    audit_city_duplicates_and_conflicts,
    audit_geoid_integrity,
    audit_percentile_ties,
    audit_population_integrity,
    audit_threshold_consistency,
)
from urbanaccess.ingestion.eligibility import (
    classify_city_eligibility,
    reconcile_preliminary_findings,
)
from urbanaccess.ingestion.hashing import sha256_bytes, sha256_file, sha256_stream
from urbanaccess.ingestion.inventory import build_city_inventory_row
from urbanaccess.ingestion.metric_catalog import (
    build_required_metric_mapping,
    load_and_audit_metric_catalog,
)
from urbanaccess.ingestion.overlap import audit_cross_city_overlap
from urbanaccess.ingestion.schema import audit_city_schema

__all__ = [
    "ArchiveMemberInfo",
    "audit_accessibility_statistics",
    "audit_city_duplicates_and_conflicts",
    "audit_city_schema",
    "audit_cross_city_overlap",
    "audit_geoid_integrity",
    "audit_percentile_ties",
    "audit_population_integrity",
    "audit_threshold_consistency",
    "build_city_inventory_row",
    "build_required_metric_mapping",
    "classify_city_eligibility",
    "is_safe_archive_path",
    "list_city_members",
    "load_and_audit_metric_catalog",
    "open_city_csv_stream",
    "reconcile_preliminary_findings",
    "sha256_bytes",
    "sha256_file",
    "sha256_stream",
    "validate_zip_archive",
]
