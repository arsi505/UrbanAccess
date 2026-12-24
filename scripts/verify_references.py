"""Lightweight reference and bibliography verification script for Phase D11."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
from pathlib import Path

from urbanaccess.paths import get_project_paths


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify_references(refs_dir: Path, online_doi_check: bool = False) -> dict[str, object]:
    """Validate bibliography completeness, uniqueness, cross-file parity, and claim mappings."""
    required_files = [
        "bibliography.bib",
        "bibliography.json",
        "bibliography_ieee.md",
        "verified_reference_metadata.csv",
        "literature_evidence_matrix.csv",
        "closely_related_work_comparison.csv",
        "claim_reference_mapping.csv",
        "search_log.csv",
        "excluded_references.csv",
        "source_access_register.csv",
    ]
    missing_files = [f for f in required_files if not (refs_dir / f).is_file()]
    if missing_files:
        raise FileNotFoundError(f"Missing required reference files: {missing_files}")

    meta_rows = _load_csv(refs_dir / "verified_reference_metadata.csv")
    ev_rows = _load_csv(refs_dir / "literature_evidence_matrix.csv")
    claim_rows = _load_csv(refs_dir / "claim_reference_mapping.csv")
    access_rows = _load_csv(refs_dir / "source_access_register.csv")
    bib_json = json.loads((refs_dir / "bibliography.json").read_text("utf-8"))
    bib_text = (refs_dir / "bibliography.bib").read_text("utf-8")
    ieee_text = (refs_dir / "bibliography_ieee.md").read_text("utf-8")

    errors: list[str] = []

    # 1. Field completeness & uniqueness
    seen_ids: set[str] = set()
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    for row in meta_rows:
        rid = row["ref_id"].strip()
        if not rid:
            errors.append("Empty ref_id in verified_reference_metadata.csv")
            continue
        if rid in seen_ids:
            errors.append(f"Duplicate ref_id: {rid}")
        seen_ids.add(rid)

        for field in ("title", "authors", "year", "venue", "url", "verification_status"):
            if not row.get(field, "").strip():
                errors.append(f"{rid}: missing required field '{field}'")

        if row.get("access_level") not in {"A", "B", "C"}:
            errors.append(f"{rid}: invalid access_level '{row.get('access_level')}'")

        doi = row.get("doi", "").strip().lower()
        if doi:
            if doi in seen_dois:
                errors.append(f"Duplicate DOI: {doi}")
            seen_dois.add(doi)

        norm_title = re.sub(r"\W+", "", row.get("title", "").lower())
        if norm_title in seen_titles:
            errors.append(f"Duplicate normalized title for {rid}")
        seen_titles.add(norm_title)

    # 2. Cross-file ID consistency
    json_ids = {item["ref_id"] for item in bib_json}
    ev_ids = {r["ref_id"] for r in ev_rows}
    acc_ids = {r["ref_id"] for r in access_rows}
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))

    for name, id_set in [
        ("bibliography.json", json_ids),
        ("bibliography.bib", bib_keys),
        ("literature_evidence_matrix.csv", ev_ids),
        ("source_access_register.csv", acc_ids),
    ]:
        if id_set != seen_ids:
            errors.append(f"ID mismatch in {name}: diff={id_set ^ seen_ids}")

    for rid in seen_ids:
        if rid not in ieee_text:
            errors.append(f"Missing {rid} in bibliography_ieee.md")

    # 3. Claim-to-reference mapping validation
    for crow in claim_rows:
        cid = crow["claim_id"]
        ref_list = [x.strip() for x in crow["supporting_ref_ids"].split(";") if x.strip()]
        if not ref_list:
            errors.append(f"{cid}: no supporting_ref_ids")
        for rid in ref_list:
            if rid not in seen_ids:
                errors.append(f"{cid}: unknown supporting ref_id '{rid}'")
        if crow.get("verification_status") != "verified":
            errors.append(f"{cid}: unverified claim status '{crow.get('verification_status')}'")

    # 4. Optional live DOI resolution check
    online_checked = 0
    if online_doi_check:
        for doi in sorted(seen_dois):
            if "figshare" in doi:
                url = "https://api.figshare.com/v2/articles/28330463"
            else:
                url = f"https://api.crossref.org/works/{doi}"
            req = urllib.request.Request(
                url, headers={"User-Agent": "UrbanAccess-D11-Verify/1.0"}
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    if resp.status != 200:
                        errors.append(f"DOI HTTP {resp.status}: {doi}")
                online_checked += 1
            except Exception as exc:
                errors.append(f"DOI check failed for {doi}: {exc}")

    return {
        "references_count": len(meta_rows),
        "claims_mapped": len(claim_rows),
        "unique_dois": len(seen_dois),
        "online_dois_checked": online_checked,
        "error_count": len(errors),
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
    }


def main() -> None:
    """CLI entry point for reference verification."""
    parser = argparse.ArgumentParser(description="Verify UrbanAccess D11 references.")
    parser.add_argument(
        "--online-doi-check",
        action="store_true",
        help="Verify DOIs against live Crossref/Figshare APIs.",
    )
    args = parser.parse_args()

    refs_dir = get_project_paths().root / "references"
    report = verify_references(refs_dir, online_doi_check=args.online_doi_check)
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
