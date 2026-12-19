"""
Beyond the Diagnosis: METABRIC Breast Cancer Survival & Treatment Analytics

This self-contained Streamlit application retrieves the verified, de-identified
METABRIC clinical files directly from cBioPortal DataHub (Git LFS media endpoint),
validates schema and patient-level integrity, performs non-destructive cleaning
and missingness auditing, and presents interactive aggregate-only analytics.

Strict constraints enforced:
- No machine learning training or predictive modeling.
- No fabricated, mocked, or placeholder fallback data.
- No individual patient records or identifiers displayed in the UI.
- Two-file submission architecture (app.py + requirements.txt).
"""

from __future__ import annotations

import hashlib
import html
import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

# ---------------------------------------------------------------------------
# Constants & Verified Source Configuration (Phase 2 Findings)
# ---------------------------------------------------------------------------

PATIENT_DATA_URL = (
    "https://media.githubusercontent.com/media/cBioPortal/datahub/master/"
    "public/brca_metabric/data_clinical_patient.txt"
)
SAMPLE_DATA_URL = (
    "https://media.githubusercontent.com/media/cBioPortal/datahub/master/"
    "public/brca_metabric/data_clinical_sample.txt"
)
SOURCE_REPO_URL = (
    "https://github.com/cBioPortal/datahub/tree/master/public/brca_metabric"
)
SOURCE_STUDY_URL = "https://www.cbioportal.org/study/summary?id=brca_metabric"

# SHA-256 checksums recorded during Phase 2 live verification (informational check;
# mismatches warn rather than break if cBioPortal publishes a legitimate update).
VERIFIED_SHA256 = {
    "patient": "2a6bbadc6e4b2b07c0505559d438da959fc5c9aba55c7194abc394e2d6454995",
    "sample": "9a2291e065e2a0a5337b4eaeb09836e70b1bc3e1ed17714a013b53515697e6dc",
}

HTTP_TIMEOUT_SECONDS = 30
LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1"

# Essential columns verified present in Phase 2
ESSENTIAL_PATIENT_COLUMNS: Tuple[str, ...] = (
    "PATIENT_ID",
    "AGE_AT_DIAGNOSIS",
    "OS_STATUS",
    "OS_MONTHS",
    "VITAL_STATUS",
    "BREAST_SURGERY",
    "CHEMOTHERAPY",
    "HORMONE_THERAPY",
    "RADIO_THERAPY",
    "LYMPH_NODES_EXAMINED_POSITIVE",
)
ESSENTIAL_SAMPLE_COLUMNS: Tuple[str, ...] = (
    "PATIENT_ID",
    "SAMPLE_ID",
    "TUMOR_SIZE",
    "TUMOR_STAGE",
    "GRADE",
)

# Documented literal null markers (lowercase comparison after .strip())
NULL_MARKERS = frozenset(
    {
        "",
        "na",
        "n/a",
        "null",
        "nan",
        "not available",
        "[not available]",
        "[unknown]",
        "[not applicable]",
    }
)

# Expected domain vocabularies verified from Phase 2 inspection
EXPECTED_CATEGORIES: Dict[str, frozenset] = {
    "OS_STATUS": frozenset({"0:LIVING", "1:DECEASED"}),
    "VITAL_STATUS": frozenset(
        {"Living", "Died of Disease", "Died of Other Causes"}
    ),
    "RFS_STATUS": frozenset({"0:Not Recurred", "1:Recurred"}),
    "BREAST_SURGERY": frozenset({"MASTECTOMY", "BREAST CONSERVING"}),
    "CHEMOTHERAPY": frozenset({"YES", "NO"}),
    "HORMONE_THERAPY": frozenset({"YES", "NO"}),
    "RADIO_THERAPY": frozenset({"YES", "NO"}),
    "ER_STATUS": frozenset({"Positive", "Negative"}),
    "PR_STATUS": frozenset({"Positive", "Negative"}),
    "HER2_STATUS": frozenset({"Positive", "Negative"}),
    "SEX": frozenset({"Female", "Male"}),
}

VITAL_STATUS_LABELS: Dict[str, str] = {
    "Living": "Alive at last follow-up",
    "Died of Disease": "Death attributed to disease",
    "Died of Other Causes": "Death attributed to other causes",
}
OS_STATUS_DISPLAY_LABELS: Dict[str, str] = {
    "0:LIVING": "Alive at last follow-up",
    "1:DECEASED": "Recorded deceased",
}
UNKNOWN_OUTCOME_LABEL = "Unknown or unavailable outcome"

# Mutually exclusive age group definitions: [left, right)
AGE_BINS: List[float] = [0.0, 40.0, 50.0, 60.0, 70.0, 80.0, float("inf")]
AGE_LABELS: List[str] = [
    "Below 40",
    "40-49",
    "50-59",
    "60-69",
    "70-79",
    "80 and above",
]

STAGE_LABELS: Dict[int, str] = {
    0: "Stage 0",
    1: "Stage 1",
    2: "Stage 2",
    3: "Stage 3",
    4: "Stage 4",
}
GRADE_LABELS: Dict[int, str] = {
    1: "Grade 1",
    2: "Grade 2",
    3: "Grade 3",
}


# ---------------------------------------------------------------------------
# Custom Exceptions & Structured Audit Objects
# ---------------------------------------------------------------------------


class DataLoadError(RuntimeError):
    """Raised when remote clinical files cannot be retrieved or are invalid."""


class DataValidationError(ValueError):
    """Raised when downloaded clinical data fails schema or integrity checks."""


@dataclass
class SourceFileReport:
    """Metadata and validation summary for a single downloaded TSV file."""

    name: str
    url: str
    status_code: int
    content_type: str
    byte_size: int
    sha256: str
    matches_phase2_sha256: bool
    metadata_line_count: int
    raw_row_count: int
    raw_column_count: int
    missing_patient_ids: int
    duplicate_patient_ids: int
    missing_sample_ids: Optional[int] = None
    duplicate_sample_ids: Optional[int] = None
    column_metadata: Dict[str, Dict[str, str]] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Container returned by the end-to-end METABRIC data engineering pipeline."""

    df: pd.DataFrame
    patient_report: SourceFileReport
    sample_report: SourceFileReport
    join_report: Dict[str, Any]
    validation_issues: List[Dict[str, Any]]
    column_source_map: Dict[str, str]
    notes: List[str]
    raw_patient_missingness: pd.DataFrame
    raw_sample_missingness: pd.DataFrame
    er_discordance: Dict[str, int]


# ---------------------------------------------------------------------------
# Reusable Low-Level Helpers (Ingestion, Parsing, Validation)
# ---------------------------------------------------------------------------


def validate_raw_content(content: bytes, label: str) -> str:
    """
    Ensure downloaded bytes represent real UTF-8 tabular text rather than
    an empty body, Git LFS pointer, or HTML error/redirect page.
    """
    if not content or not content.strip():
        raise DataLoadError(f"The {label} file is empty (0 usable bytes).")

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataLoadError(
            f"The {label} file could not be decoded as UTF-8 text."
        ) from exc

    stripped_head = text.lstrip()[:512]
    if stripped_head.startswith(LFS_POINTER_PREFIX):
        raise DataLoadError(
            f"The {label} URL returned a Git LFS pointer instead of clinical "
            "data. Verify that the media.githubusercontent.com endpoint is used."
        )

    head_lower = stripped_head.lower()
    if head_lower.startswith("<!doctype html") or head_lower.startswith("<html"):
        raise DataLoadError(
            f"The {label} URL returned an HTML page instead of a TSV dataset."
        )

    return text


def fetch_remote_file(url: str, label: str, timeout: int = HTTP_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """
    Download a remote clinical data file over HTTPS with explicit error handling.
    Never falls back to synthetic or sample data.
    """
    headers = {"User-Agent": "BeyondTheDiagnosis-Dashboard/1.0"}
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
    except requests.Timeout as exc:
        raise DataLoadError(
            f"Timed out after {timeout}s while fetching the {label} dataset."
        ) from exc
    except requests.ConnectionError as exc:
        raise DataLoadError(
            f"Network connection failed while fetching the {label} dataset. "
            "Check internet connectivity and try again."
        ) from exc
    except requests.RequestException as exc:
        raise DataLoadError(
            f"Unexpected request error while fetching the {label} dataset: {exc}"
        ) from exc

    if response.status_code != 200:
        raise DataLoadError(
            f"Unable to download the {label} dataset (HTTP {response.status_code}). "
            "The source URL may be temporarily unavailable."
        )

    raw_bytes = response.content
    text = validate_raw_content(raw_bytes, label)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    return {
        "text": text,
        "status_code": response.status_code,
        "content_type": response.headers.get("Content-Type", "unknown"),
        "byte_size": len(raw_bytes),
        "sha256": sha256,
    }


def parse_cbioportal_tsv(
    text: str,
    label: str,
    essential_columns: Sequence[str],
) -> Tuple[pd.DataFrame, int, Dict[str, Dict[str, str]]]:
    """
    Parse a cBioPortal clinical TSV while preserving the actual column header
    and extracting leading '#' metadata rows cleanly.

    Stripping only leading '#' lines (instead of passing comment='#' blindly)
    prevents any accidental truncation if a future data value contains '#'.
    """
    lines = text.splitlines()
    if not lines:
        raise DataValidationError(f"The {label} file contains no lines.")

    meta_rows: List[List[str]] = []
    header_idx = 0
    while header_idx < len(lines) and lines[header_idx].startswith("#"):
        meta_rows.append(lines[header_idx].lstrip("#").split("\t"))
        header_idx += 1

    if header_idx >= len(lines):
        raise DataValidationError(
            f"The {label} file contains only metadata comment lines and no header row."
        )

    header_line = lines[header_idx]
    if "\t" not in header_line:
        raise DataValidationError(
            f"The {label} header row does not appear to be tab-separated."
        )

    data_lines = [ln for ln in lines[header_idx + 1 :] if ln.strip() != ""]
    if not data_lines:
        raise DataValidationError(
            f"The {label} file contains a header row but 0 clinical data rows."
        )

    header_cols = [col.strip() for col in header_line.split("\t")]
    if len(header_cols) != len(set(header_cols)):
        raise DataValidationError(
            f"The {label} file contains duplicate column names in its header."
        )

    # Check row widths before parsing to catch truncated/corrupted downloads
    expected_width = len(header_cols)
    malformed_rows = sum(
        1 for ln in data_lines if len(ln.split("\t")) != expected_width
    )
    if malformed_rows > 0:
        raise DataValidationError(
            f"The {label} file has {malformed_rows} rows whose column count "
            f"does not match the header ({expected_width} columns)."
        )

    body = "\n".join([header_line] + data_lines)
    try:
        df = pd.read_csv(
            io.StringIO(body),
            sep="\t",
            dtype=str,
            keep_default_na=False,
        )
    except Exception as exc:
        raise DataValidationError(
            f"Failed to parse the {label} TSV content with Pandas: {exc}"
        ) from exc

    df.columns = [str(c).strip() for c in df.columns]

    missing_essential = [c for c in essential_columns if c not in df.columns]
    if missing_essential:
        raise DataValidationError(
            f"The {label} file is missing essential column(s): "
            f"{', '.join(missing_essential)}."
        )

    column_metadata: Dict[str, Dict[str, str]] = {}
    for idx, col in enumerate(df.columns):
        column_metadata[col] = {
            "display_name": (
                meta_rows[0][idx]
                if len(meta_rows) > 0 and idx < len(meta_rows[0])
                else col
            ),
            "description": (
                meta_rows[1][idx]
                if len(meta_rows) > 1 and idx < len(meta_rows[1])
                else ""
            ),
            "declared_type": (
                meta_rows[2][idx]
                if len(meta_rows) > 2 and idx < len(meta_rows[2])
                else "UNKNOWN"
            ),
            "priority": (
                meta_rows[3][idx]
                if len(meta_rows) > 3 and idx < len(meta_rows[3])
                else ""
            ),
        }

    return df, header_idx, column_metadata


def normalize_null_markers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trim whitespace and convert documented literal null strings to np.nan.
    Legitimate values such as '0', 'No', or 'NC' (not classified) are preserved.
    """
    cleaned = df.copy()
    for col in cleaned.columns:
        series = cleaned[col].astype(str).str.strip()
        is_null_token = series.str.lower().isin(NULL_MARKERS)
        cleaned[col] = series.mask(is_null_token, np.nan)
    return cleaned


def safe_to_numeric(
    series: pd.Series,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strict_min: bool = False,
    require_integer: bool = False,
) -> Tuple[pd.Series, Dict[str, int]]:
    """
    Convert a string series to numeric safely without silent zero-filling.
    Returns (cleaned_numeric_series, audit_counts).
    """
    non_null_mask = series.notna()
    coerced = pd.to_numeric(series, errors="coerce")

    non_numeric_count = int((non_null_mask & coerced.isna()).sum())

    invalid_range_mask = pd.Series(False, index=series.index)
    if min_value is not None:
        if strict_min:
            invalid_range_mask |= coerced.notna() & (coerced <= min_value)
        else:
            invalid_range_mask |= coerced.notna() & (coerced < min_value)
    if max_value is not None:
        invalid_range_mask |= coerced.notna() & (coerced > max_value)

    non_integer_count = 0
    if require_integer:
        non_int_mask = coerced.notna() & (~invalid_range_mask) & (
            (coerced % 1).abs() > 1e-9
        )
        non_integer_count = int(non_int_mask.sum())
        invalid_range_mask |= non_int_mask

    invalid_range_count = int(invalid_range_mask.sum())
    cleaned = coerced.mask(invalid_range_mask, np.nan)

    return cleaned, {
        "non_numeric": non_numeric_count,
        "invalid_range_or_type": invalid_range_count,
        "non_integer": non_integer_count,
        "total_invalid": non_numeric_count + invalid_range_count,
    }


def count_unique_patients(df: pd.DataFrame) -> int:
    """Always count patients via unique non-null PATIENT_ID values."""
    if df.empty or "PATIENT_ID" not in df.columns:
        return 0
    return int(df["PATIENT_ID"].dropna().nunique())


def unique_patient_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per identified patient for patient-level calculations."""
    if "PATIENT_ID" not in df.columns:
        return df.iloc[0:0].copy()
    return df.loc[df["PATIENT_ID"].notna()].drop_duplicates("PATIENT_ID").copy()


def compute_kpi_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute overview indicators from the selected, unique-patient cohort."""
    patients = unique_patient_rows(df)
    n_total = len(patients)

    ages = patients["AGE_AT_DIAGNOSIS_NUM"].dropna()
    os_status = patients["OS_EVENT"].dropna()
    durations = patients["OS_MONTHS_NUM"].dropna()
    chemo = patients["CHEMOTHERAPY_LABEL"].dropna()

    return {
        "total_patients": n_total,
        "average_age": float(ages.mean()) if not ages.empty else None,
        "average_age_n": len(ages),
        "alive": int((os_status == 0).sum()),
        "recorded_deaths": int((os_status == 1).sum()),
        "known_os_status_n": len(os_status),
        "unknown_os_status_n": n_total - len(os_status),
        "median_recorded_os_duration": (
            float(durations.median()) if not durations.empty else None
        ),
        "recorded_os_duration_n": len(durations),
        "chemotherapy_utilisation_pct": (
            100.0 * int((chemo == "Yes").sum()) / len(chemo) if not chemo.empty else None
        ),
        "known_chemotherapy_n": len(chemo),
        "unknown_chemotherapy_n": n_total - len(chemo),
    }


def compute_missingness_summary(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    source_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Calculate missing and non-missing counts and percentages per column."""
    target_cols = list(columns) if columns is not None else list(df.columns)
    total = len(df)
    rows: List[Dict[str, Any]] = []
    for col in target_cols:
        if col not in df.columns:
            continue
        missing_n = int(df[col].isna().sum())
        non_missing_n = total - missing_n
        missing_pct = round(100.0 * missing_n / total, 2) if total > 0 else 0.0
        rows.append(
            {
                "Column": col,
                "Source": source_map.get(col, "derived") if source_map else "source",
                "Non-Missing": non_missing_n,
                "Missing": missing_n,
                "Missing (%)": missing_pct,
                "Total Rows": total,
            }
        )
    return pd.DataFrame(rows)


def audit_unexpected_categories(
    series: pd.Series,
    allowed: frozenset,
) -> Tuple[int, Dict[str, int]]:
    """Identify non-null values outside the documented category set."""
    non_null = series.dropna()
    unexpected = non_null[~non_null.isin(allowed)]
    if unexpected.empty:
        return 0, {}
    return int(len(unexpected)), unexpected.value_counts().to_dict()


# ---------------------------------------------------------------------------
# Cached Remote Fetch (Raises on Failure — Errors Are Never Cached)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner=False)
def download_metabric_raw() -> Dict[str, Dict[str, Any]]:
    """
    Cached download of the verified METABRIC patient and sample TSV files.
    Exceptions raised inside @st.cache_data are not cached by Streamlit, so
    transient outages can be retried cleanly.
    """
    patient_payload = fetch_remote_file(PATIENT_DATA_URL, "patient clinical")
    sample_payload = fetch_remote_file(SAMPLE_DATA_URL, "sample clinical")
    return {"patient": patient_payload, "sample": sample_payload}


# ---------------------------------------------------------------------------
# Cleaning, Patient-Level Join & Validation Pipeline
# ---------------------------------------------------------------------------


def build_patient_dataset(raw_payloads: Dict[str, Dict[str, Any]]) -> PipelineResult:
    """
    Validate, normalize, merge (1:1 patient-anchored), and audit the METABRIC
    patient and sample datasets without globally dropping patients for optional
    missing fields or inventing any clinical values.
    """
    notes: List[str] = []
    issues: List[Dict[str, Any]] = []

    pat_payload = raw_payloads["patient"]
    smp_payload = raw_payloads["sample"]

    df_pat_raw, pat_meta_lines, pat_meta = parse_cbioportal_tsv(
        pat_payload["text"], "patient clinical", ESSENTIAL_PATIENT_COLUMNS
    )
    df_smp_raw, smp_meta_lines, smp_meta = parse_cbioportal_tsv(
        smp_payload["text"], "sample clinical", ESSENTIAL_SAMPLE_COLUMNS
    )

    df_pat = normalize_null_markers(df_pat_raw)
    df_smp = normalize_null_markers(df_smp_raw)

    # Track source-level missingness prior to cleaning/derivation
    pat_source_map = {c: "patient_file" for c in df_pat.columns}
    smp_source_map = {c: "sample_file" for c in df_smp.columns}
    raw_pat_miss = compute_missingness_summary(df_pat, source_map=pat_source_map)
    raw_smp_miss = compute_missingness_summary(df_smp, source_map=smp_source_map)

    # Identifier integrity checks BEFORE merging
    pat_missing_id = int(df_pat["PATIENT_ID"].isna().sum())
    pat_dup_id = int(df_pat["PATIENT_ID"].dropna().duplicated().sum())
    smp_missing_id = int(df_smp["PATIENT_ID"].isna().sum())
    smp_dup_pat_id = int(df_smp["PATIENT_ID"].dropna().duplicated().sum())
    smp_missing_sid = int(df_smp["SAMPLE_ID"].isna().sum())
    smp_dup_sid = int(df_smp["SAMPLE_ID"].dropna().duplicated().sum())

    if pat_missing_id > 0:
        issues.append(
            {
                "Check": "Missing PATIENT_ID (patient file)",
                "Field": "PATIENT_ID",
                "Count": pat_missing_id,
                "Severity": "Error",
                "Action": "Rows without PATIENT_ID excluded before merge.",
            }
        )
        df_pat = df_pat[df_pat["PATIENT_ID"].notna()].copy()

    if pat_dup_id > 0:
        raise DataValidationError(
            f"Patient file contains {pat_dup_id} duplicate PATIENT_ID row(s). "
            "Refusing to proceed without an explicit deduplication policy."
        )

    if smp_missing_id > 0:
        issues.append(
            {
                "Check": "Missing PATIENT_ID (sample file)",
                "Field": "PATIENT_ID",
                "Count": smp_missing_id,
                "Severity": "Warning",
                "Action": "Excluded from patient-sample join.",
            }
        )
        df_smp = df_smp[df_smp["PATIENT_ID"].notna()].copy()

    if smp_dup_pat_id > 0:
        # Strict safeguard: Phase 2 confirmed 1:1 in current METABRIC release.
        # If upstream ever adds multiple samples per patient, stop cleanly rather
        # than inventing a representative sample or running a many-to-many join.
        raise DataValidationError(
            f"Sample file contains {smp_dup_pat_id} extra row(s) with repeated "
            "PATIENT_ID. A deterministic sample-selection rule is required "
            "before merging."
        )

    patient_report = SourceFileReport(
        name="data_clinical_patient.txt",
        url=PATIENT_DATA_URL,
        status_code=pat_payload["status_code"],
        content_type=pat_payload["content_type"],
        byte_size=pat_payload["byte_size"],
        sha256=pat_payload["sha256"],
        matches_phase2_sha256=pat_payload["sha256"] == VERIFIED_SHA256["patient"],
        metadata_line_count=pat_meta_lines,
        raw_row_count=len(df_pat_raw),
        raw_column_count=df_pat_raw.shape[1],
        missing_patient_ids=pat_missing_id,
        duplicate_patient_ids=pat_dup_id,
        column_metadata=pat_meta,
    )
    sample_report = SourceFileReport(
        name="data_clinical_sample.txt",
        url=SAMPLE_DATA_URL,
        status_code=smp_payload["status_code"],
        content_type=smp_payload["content_type"],
        byte_size=smp_payload["byte_size"],
        sha256=smp_payload["sha256"],
        matches_phase2_sha256=smp_payload["sha256"] == VERIFIED_SHA256["sample"],
        metadata_line_count=smp_meta_lines,
        raw_row_count=len(df_smp_raw),
        raw_column_count=df_smp_raw.shape[1],
        missing_patient_ids=smp_missing_id,
        duplicate_patient_ids=smp_dup_pat_id,
        missing_sample_ids=smp_missing_sid,
        duplicate_sample_ids=smp_dup_sid,
        column_metadata=smp_meta,
    )

    if not patient_report.matches_phase2_sha256 or not sample_report.matches_phase2_sha256:
        notes.append(
            "One or both downloaded file checksums differ from the Phase 2 "
            "verification snapshot. Upstream cBioPortal may have updated the "
            "dataset; schema validation checks passed."
        )

    # 1:1 Patient-anchored left merge
    pat_ids = set(df_pat["PATIENT_ID"])
    smp_ids = set(df_smp["PATIENT_ID"])
    matched_ids = pat_ids & smp_ids
    only_pat_ids = pat_ids - smp_ids
    only_smp_ids = smp_ids - pat_ids

    overlapping_cols = [
        c for c in df_smp.columns if c in df_pat.columns and c != "PATIENT_ID"
    ]
    if overlapping_cols:
        df_smp_to_merge = df_smp.rename(
            columns={c: f"{c}_SAMPLE" for c in overlapping_cols}
        )
    else:
        df_smp_to_merge = df_smp

    df = df_pat.merge(
        df_smp_to_merge,
        on="PATIENT_ID",
        how="left",
        validate="one_to_one",
    )

    post_merge_dup_ids = int(df["PATIENT_ID"].duplicated().sum())
    if post_merge_dup_ids != 0 or len(df) != count_unique_patients(df):
        raise DataValidationError(
            "Post-merge patient uniqueness check failed; unexpected duplicate PATIENT_ID."
        )

    sample_counts_per_patient = df_smp.groupby("PATIENT_ID").size()
    join_report = {
        "patient_rows_before_merge": len(df_pat_raw),
        "sample_rows_before_merge": len(df_smp_raw),
        "unique_patient_ids_patient_file": len(pat_ids),
        "unique_patient_ids_sample_file": len(smp_ids),
        "max_samples_per_patient": (
            int(sample_counts_per_patient.max())
            if not sample_counts_per_patient.empty
            else 0
        ),
        "matched_patients": len(matched_ids),
        "unmatched_patient_only": len(only_pat_ids),
        "unmatched_sample_only": len(only_smp_ids),
        "rows_after_merge": len(df),
        "unique_patients_after_merge": count_unique_patients(df),
        "duplicated_patient_ids_after_merge": post_merge_dup_ids,
        "join_policy": "Patient-anchored left join (validate='one_to_one')",
    }

    column_source_map: Dict[str, str] = {}
    for col in df_pat.columns:
        column_source_map[col] = "patient_file"
    for col in df_smp_to_merge.columns:
        if col != "PATIENT_ID":
            column_source_map[col] = "sample_file"

    # ------------------------------------------------------------------
    # Safe Numeric Conversions & Range Audits (never zero-fill missing)
    # ------------------------------------------------------------------
    numeric_rules = [
        ("AGE_AT_DIAGNOSIS", "AGE_AT_DIAGNOSIS_NUM", 0.0, 120.0, True, False, "years"),
        ("OS_MONTHS", "OS_MONTHS_NUM", 0.0, None, False, False, "months"),
        ("RFS_MONTHS", "RFS_MONTHS_NUM", 0.0, None, False, False, "months"),
        ("TUMOR_SIZE", "TUMOR_SIZE_NUM", 0.0, None, True, False, "recorded units (unit omitted in header)"),
        ("LYMPH_NODES_EXAMINED_POSITIVE", "LYMPH_NODES_POSITIVE_NUM", 0.0, None, False, True, "count"),
        ("NPI", "NPI_NUM", 0.0, None, True, False, "index"),
        ("TMB_NONSYNONYMOUS", "TMB_NONSYNONYMOUS_NUM", 0.0, None, False, False, "mut/Mb"),
    ]

    for raw_col, clean_col, min_v, max_v, strict_min, req_int, unit in numeric_rules:
        if raw_col not in df.columns:
            continue
        series_num, stats = safe_to_numeric(
            df[raw_col],
            min_value=min_v,
            max_value=max_v,
            strict_min=strict_min,
            require_integer=req_int,
        )
        df[clean_col] = series_num
        column_source_map[clean_col] = f"derived ({raw_col})"
        if stats["total_invalid"] > 0:
            issues.append(
                {
                    "Check": f"Invalid numeric values ({unit})",
                    "Field": raw_col,
                    "Count": stats["total_invalid"],
                    "Severity": "Warning",
                    "Action": (
                        f"Set to NaN (non-numeric={stats['non_numeric']}, "
                        f"out-of-range/type={stats['invalid_range_or_type']})."
                    ),
                }
            )

    # Explicitly track exact zero-duration follow-up records (not negative/corrupt,
    # yet relevant for survival curve inclusion rules).
    for dur_col in ("OS_MONTHS_NUM", "RFS_MONTHS_NUM"):
        if dur_col in df.columns:
            zero_n = int((df[dur_col] == 0).sum())
            if zero_n > 0:
                issues.append(
                    {
                        "Check": "Zero survival duration (== 0 months)",
                        "Field": dur_col.replace("_NUM", ""),
                        "Count": zero_n,
                        "Severity": "Info",
                        "Action": (
                            "Preserved as 0.0 and valid for survival analysis; "
                            "excluded only when the optional 0-month control is enabled."
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # Ordinal Tumour Stage & Grade (preserve Stage 0!)
    # ------------------------------------------------------------------
    if "TUMOR_STAGE" in df.columns:
        stage_num, stage_stats = safe_to_numeric(
            df["TUMOR_STAGE"], min_value=0.0, max_value=4.0, require_integer=True
        )
        df["TUMOR_STAGE_NUM"] = stage_num.astype("Int64")
        df["TUMOR_STAGE_LABEL"] = pd.Categorical(
            df["TUMOR_STAGE_NUM"].map(STAGE_LABELS),
            categories=[STAGE_LABELS[k] for k in sorted(STAGE_LABELS)],
            ordered=True,
        )
        column_source_map["TUMOR_STAGE_NUM"] = "derived (TUMOR_STAGE)"
        column_source_map["TUMOR_STAGE_LABEL"] = "derived (TUMOR_STAGE)"
        if stage_stats["total_invalid"] > 0:
            issues.append(
                {
                    "Check": "Unexpected TUMOR_STAGE category",
                    "Field": "TUMOR_STAGE",
                    "Count": stage_stats["total_invalid"],
                    "Severity": "Warning",
                    "Action": "Set to NaN; valid categories preserved (Stage 0–4).",
                }
            )

    if "GRADE" in df.columns:
        grade_num, grade_stats = safe_to_numeric(
            df["GRADE"], min_value=1.0, max_value=3.0, require_integer=True
        )
        df["GRADE_NUM"] = grade_num.astype("Int64")
        df["GRADE_LABEL"] = pd.Categorical(
            df["GRADE_NUM"].map(GRADE_LABELS),
            categories=[GRADE_LABELS[k] for k in sorted(GRADE_LABELS)],
            ordered=True,
        )
        column_source_map["GRADE_NUM"] = "derived (GRADE)"
        column_source_map["GRADE_LABEL"] = "derived (GRADE)"
        if grade_stats["total_invalid"] > 0:
            issues.append(
                {
                    "Check": "Unexpected GRADE category",
                    "Field": "GRADE",
                    "Count": grade_stats["total_invalid"],
                    "Severity": "Warning",
                    "Action": "Set to NaN; valid categories preserved (Grade 1–3).",
                }
            )

    # ------------------------------------------------------------------
    # Categorical Domain Checks (outcomes, treatments, surgery, receptors)
    # ------------------------------------------------------------------
    for col, allowed in EXPECTED_CATEGORIES.items():
        if col not in df.columns:
            continue
        bad_n, bad_vals = audit_unexpected_categories(df[col], allowed)
        if bad_n > 0:
            issues.append(
                {
                    "Check": "Unexpected category value",
                    "Field": col,
                    "Count": bad_n,
                    "Severity": "Warning",
                    "Action": f"Retained as-is in raw column; values: {bad_vals}",
                }
            )

    # Clean ER_IHC known source typo ('Positve' -> 'Positive') while logging it
    er_discordance: Dict[str, int] = {}
    if "ER_IHC" in df.columns:
        typo_n = int((df["ER_IHC"] == "Positve").sum())
        if typo_n > 0:
            issues.append(
                {
                    "Check": "Source spelling typo ('Positve' -> 'Positive')",
                    "Field": "ER_IHC",
                    "Count": typo_n,
                    "Severity": "Info",
                    "Action": "Preserved raw ER_IHC; corrected in ER_IHC_CLEAN.",
                }
            )
        df["ER_IHC_CLEAN"] = df["ER_IHC"].replace({"Positve": "Positive"})
        column_source_map["ER_IHC_CLEAN"] = "derived (ER_IHC)"

        if "ER_STATUS" in df.columns:
            both_er = df["ER_IHC_CLEAN"].notna() & df["ER_STATUS"].notna()
            er_discordance = {
                "both_recorded": int(both_er.sum()),
                "concordant": int(
                    (both_er & (df["ER_IHC_CLEAN"] == df["ER_STATUS"])).sum()
                ),
                "discordant": int(
                    (both_er & (df["ER_IHC_CLEAN"] != df["ER_STATUS"])).sum()
                ),
            }
            if er_discordance["discordant"] > 0:
                notes.append(
                    f"ER_IHC (patient file) and ER_STATUS (sample file) disagree "
                    f"on {er_discordance['discordant']} of {er_discordance['both_recorded']} "
                    "patients with both recorded. Downstream analyses should use a "
                    "single documented ER field consistently."
                )

    # Preserve CLAUDIN_SUBTYPE 'NC' explicitly rather than coercing to null
    if "CLAUDIN_SUBTYPE" in df.columns:
        nc_n = int((df["CLAUDIN_SUBTYPE"] == "NC").sum())
        if nc_n > 0:
            issues.append(
                {
                    "Check": "Source 'NC' (Not Classified) code preserved",
                    "Field": "CLAUDIN_SUBTYPE",
                    "Count": nc_n,
                    "Severity": "Info",
                    "Action": "Preserved separately from missing/null values.",
                }
            )

    # ------------------------------------------------------------------
    # Survival Status Encoding (preserve documented source categories only)
    # ------------------------------------------------------------------
    df["OS_EVENT"] = (
        df["OS_STATUS"]
        .map({"0:LIVING": 0, "1:DECEASED": 1})
        .astype("Int64")
    )
    column_source_map["OS_EVENT"] = "derived (OS_STATUS)"

    df["VITAL_STATUS_LABEL"] = (
        df["VITAL_STATUS"].map(VITAL_STATUS_LABELS).fillna(UNKNOWN_OUTCOME_LABEL)
    )
    column_source_map["VITAL_STATUS_LABEL"] = "derived (VITAL_STATUS)"

    # Verify cross-consistency between OS_STATUS and VITAL_STATUS
    os_vital_mismatch = int(
        (
            (df["OS_STATUS"] == "0:LIVING")
            & (df["VITAL_STATUS"].notna())
            & (df["VITAL_STATUS"] != "Living")
        ).sum()
        + (
            (df["OS_STATUS"] == "1:DECEASED")
            & (df["VITAL_STATUS"] == "Living")
        ).sum()
    )
    if os_vital_mismatch > 0:
        issues.append(
            {
                "Check": "OS_STATUS vs VITAL_STATUS contradiction",
                "Field": "OS_STATUS / VITAL_STATUS",
                "Count": os_vital_mismatch,
                "Severity": "Warning",
                "Action": "Flagged for review; neither field modified.",
            }
        )

    # Flag deceased OS_STATUS rows with missing broad cause in VITAL_STATUS
    deceased_no_cause = int(
        ((df["OS_STATUS"] == "1:DECEASED") & df["VITAL_STATUS"].isna()).sum()
    )
    if deceased_no_cause > 0:
        issues.append(
            {
                "Check": "OS_STATUS=1:DECEASED with missing VITAL_STATUS",
                "Field": "VITAL_STATUS",
                "Count": deceased_no_cause,
                "Severity": "Info",
                "Action": (
                    "Preserved as 'Unknown or unavailable outcome' in "
                    "VITAL_STATUS_LABEL; OS_EVENT remains 1."
                ),
            }
        )

    if "RFS_STATUS" in df.columns:
        df["RFS_EVENT"] = (
            df["RFS_STATUS"]
            .map({"0:Not Recurred": 0, "1:Recurred": 1})
            .astype("Int64")
        )
        column_source_map["RFS_EVENT"] = "derived (RFS_STATUS)"

    # ------------------------------------------------------------------
    # Clean Display Labels for Surgery & Treatments (missing stays NaN)
    # ------------------------------------------------------------------
    if "BREAST_SURGERY" in df.columns:
        df["BREAST_SURGERY_LABEL"] = df["BREAST_SURGERY"].map(
            {
                "MASTECTOMY": "Mastectomy",
                "BREAST CONSERVING": "Breast Conserving",
            }
        )
        column_source_map["BREAST_SURGERY_LABEL"] = "derived (BREAST_SURGERY)"

    for tx_col in ("CHEMOTHERAPY", "HORMONE_THERAPY", "RADIO_THERAPY"):
        if tx_col in df.columns:
            label_col = f"{tx_col}_LABEL"
            df[label_col] = df[tx_col].map({"YES": "Yes", "NO": "No"})
            column_source_map[label_col] = f"derived ({tx_col})"

    # ------------------------------------------------------------------
    # Mutually Exclusive Analytical Age Groups: [left, right)
    # ------------------------------------------------------------------
    df["AGE_GROUP"] = pd.cut(
        df["AGE_AT_DIAGNOSIS_NUM"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )
    column_source_map["AGE_GROUP"] = "derived (AGE_AT_DIAGNOSIS)"

    return PipelineResult(
        df=df,
        patient_report=patient_report,
        sample_report=sample_report,
        join_report=join_report,
        validation_issues=issues,
        column_source_map=column_source_map,
        notes=notes,
        raw_patient_missingness=raw_pat_miss,
        raw_sample_missingness=raw_smp_miss,
        er_discordance=er_discordance,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_pipeline() -> PipelineResult:
    """
    Cached end-to-end pipeline so widget interactions do not re-run parsing,
    validation and cleaning. Exceptions are never cached, so failures can be
    retried; the sidebar reload button clears this cache together with the
    raw download cache.
    """
    return build_patient_dataset(download_metabric_raw())


# ---------------------------------------------------------------------------
# Aggregate Data-Quality & Analytical Summary Functions (No Patient Rows)
# ---------------------------------------------------------------------------


def compute_analysis_eligibility(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute eligible and excluded unique-patient counts for each major
    downstream analysis without globally deleting incomplete patients.
    """
    total = count_unique_patients(df)

    def _row(name: str, mask: pd.Series, criteria: str) -> Dict[str, Any]:
        eligible = count_unique_patients(df.loc[mask])
        excluded = total - eligible
        pct = round(100.0 * eligible / total, 2) if total > 0 else 0.0
        return {
            "Analysis Subset": name,
            "Eligible Patients": eligible,
            "Excluded Patients": excluded,
            "Coverage (%)": pct,
            "Criteria": criteria,
        }

    os_valid_gt0 = (
        df["OS_MONTHS_NUM"].notna()
        & (df["OS_MONTHS_NUM"] > 0)
        & df["OS_EVENT"].notna()
    )
    os_valid_ge0 = (
        df["OS_MONTHS_NUM"].notna()
        & (df["OS_MONTHS_NUM"] >= 0)
        & df["OS_EVENT"].notna()
    )

    rows = [
        _row("All Patients (Cohort Denominator)", df["PATIENT_ID"].notna(), "Valid unique PATIENT_ID"),
        _row("Age Analysis", df["AGE_AT_DIAGNOSIS_NUM"].notna(), "Valid AGE_AT_DIAGNOSIS (0 < age <= 120)"),
        _row("Overall Survival (OS > 0 mo)", os_valid_gt0, "OS_MONTHS > 0 and valid OS_STATUS"),
        _row("Overall Survival (OS >= 0 mo)", os_valid_ge0, "OS_MONTHS >= 0 and valid OS_STATUS"),
    ]

    if "RFS_MONTHS_NUM" in df.columns and "RFS_EVENT" in df.columns:
        rfs_valid_gt0 = (
            df["RFS_MONTHS_NUM"].notna()
            & (df["RFS_MONTHS_NUM"] > 0)
            & df["RFS_EVENT"].notna()
        )
        rows.append(
            _row("Relapse-Free Survival (RFS > 0 mo)", rfs_valid_gt0, "RFS_MONTHS > 0 and valid RFS_STATUS")
        )

    rows.extend(
        [
            _row(
                "OS (>0 mo) + Breast Surgery",
                os_valid_gt0 & df["BREAST_SURGERY_LABEL"].notna(),
                "Valid OS (>0) and documented BREAST_SURGERY",
            ),
            _row(
                "OS (>0 mo) + All 3 Therapies",
                os_valid_gt0
                & df["CHEMOTHERAPY_LABEL"].notna()
                & df["HORMONE_THERAPY_LABEL"].notna()
                & df["RADIO_THERAPY_LABEL"].notna(),
                "Valid OS (>0) and chemo, hormone, radio therapy recorded",
            ),
            _row(
                "OS (>0 mo) + Tumour Stage",
                os_valid_gt0 & df["TUMOR_STAGE_LABEL"].notna(),
                "Valid OS (>0) and TUMOR_STAGE (0–4)",
            ),
            _row(
                "OS (>0 mo) + Full Core Clinical Set",
                os_valid_gt0
                & df["AGE_AT_DIAGNOSIS_NUM"].notna()
                & df["BREAST_SURGERY_LABEL"].notna()
                & df["TUMOR_STAGE_LABEL"].notna()
                & df["GRADE_LABEL"].notna()
                & df["TUMOR_SIZE_NUM"].notna()
                & df["LYMPH_NODES_POSITIVE_NUM"].notna(),
                "Valid OS (>0) + age, surgery, stage, grade, size, nodes",
            ),
        ]
    )

    return pd.DataFrame(rows)


def compute_age_group_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate patient counts by mutually exclusive age group (plus Missing)."""
    total = count_unique_patients(df)
    rows: List[Dict[str, Any]] = []
    for label in AGE_LABELS:
        n = count_unique_patients(df.loc[df["AGE_GROUP"] == label])
        rows.append(
            {
                "Age Group": label,
                "Unique Patients": n,
                "Share of Cohort (%)": round(100.0 * n / total, 2) if total else 0.0,
            }
        )
    missing_n = count_unique_patients(df.loc[df["AGE_GROUP"].isna()])
    rows.append(
        {
            "Age Group": "Missing / Unavailable",
            "Unique Patients": missing_n,
            "Share of Cohort (%)": round(100.0 * missing_n / total, 2) if total else 0.0,
        }
    )
    return pd.DataFrame(rows)


def compute_categorical_summary(
    df: pd.DataFrame,
    column: str,
    display_label: str,
    missing_label: str = "Missing / Unavailable",
) -> pd.DataFrame:
    """Aggregate unique patient counts and percentages for a categorical field."""
    total = count_unique_patients(df)
    counts = (
        df.groupby(column, dropna=False, observed=False)["PATIENT_ID"]
        .nunique()
        .reset_index(name="Unique Patients")
    )
    counts[column] = counts[column].astype("object").fillna(missing_label)
    counts = counts.rename(columns={column: display_label})
    counts["Share of Cohort (%)"] = (
        (100.0 * counts["Unique Patients"] / total).round(2) if total else 0.0
    )
    return counts


def compute_cohort_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize structured missingness across METABRIC sub-cohorts (aggregate only).
    """
    if "COHORT" not in df.columns:
        return pd.DataFrame()

    key_cols = [
        ("AGE_AT_DIAGNOSIS_NUM", "Age Missing"),
        ("OS_MONTHS_NUM", "OS Months Missing"),
        ("OS_STATUS", "OS Status Missing"),
        ("VITAL_STATUS", "Vital Status Missing"),
        ("BREAST_SURGERY", "Surgery Missing"),
        ("CHEMOTHERAPY", "Chemo Missing"),
        ("TUMOR_STAGE", "Stage Missing"),
        ("GRADE", "Grade Missing"),
        ("TUMOR_SIZE", "Size Missing"),
    ]
    present = [(c, lbl) for c, lbl in key_cols if c in df.columns]

    working = df.copy()
    working["_COHORT_GRP"] = working["COHORT"].fillna("Missing Cohort")

    rows: List[Dict[str, Any]] = []
    for cohort_val, grp in working.groupby("_COHORT_GRP", sort=True):
        entry: Dict[str, Any] = {
            "Cohort": str(cohort_val),
            "Unique Patients": count_unique_patients(grp),
        }
        for col, lbl in present:
            entry[lbl] = int(grp[col].isna().sum())
        rows.append(entry)
    return pd.DataFrame(rows)


def compute_column_catalog(result: PipelineResult) -> pd.DataFrame:
    """Build a schema table of all columns present in the merged patient table."""
    pat_meta = result.patient_report.column_metadata
    smp_meta = result.sample_report.column_metadata
    df = result.df
    rows: List[Dict[str, Any]] = []
    for col in df.columns:
        meta = pat_meta.get(col) or smp_meta.get(col) or {}
        rows.append(
            {
                "Column": col,
                "Source": result.column_source_map.get(col, "derived"),
                "Display Name": meta.get("display_name", "—"),
                "Source Declared Type": meta.get("declared_type", "derived"),
                "Pandas Dtype": str(df[col].dtype),
                "Non-Missing": int(df[col].notna().sum()),
                "Missing": int(df[col].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phase 4: Visual Identity, Theme & Colour System
# ---------------------------------------------------------------------------

COLOR_BG = "#F8F7FA"
COLOR_CARD_BG = "#FFFFFF"
COLOR_PRIMARY = "#A8325A"
COLOR_DARK_ACCENT = "#662842"
COLOR_SECONDARY = "#8E80B8"
COLOR_TEXT = "#252331"
COLOR_MUTED = "#6F6B79"
COLOR_BORDER = "#E7E3EA"

# Consistent semantic colours across all sections (colourblind-aware pairings)
COLOR_ALIVE = "#3B7A75"         # Muted clinical teal
COLOR_DEATH_DISEASE = "#A8325A" # Primary berry-rose (consistent for disease death)
COLOR_DEATH_OTHER = "#662842"   # Dark plum accent (consistent for other-cause death)
COLOR_UNKNOWN = "#C3BDC9"       # Neutral muted grey-lavender

VITAL_STATUS_COLORS: Dict[str, str] = {
    "Alive at last follow-up": COLOR_ALIVE,
    "Death attributed to disease": COLOR_DEATH_DISEASE,
    "Death attributed to other causes": COLOR_DEATH_OTHER,
    UNKNOWN_OUTCOME_LABEL: COLOR_UNKNOWN,
}
BINARY_YES_NO_COLORS: Dict[str, str] = {
    "Yes": COLOR_PRIMARY,
    "No": COLOR_SECONDARY,
    "Missing / Unavailable": COLOR_UNKNOWN,
}
SURGERY_COLORS: Dict[str, str] = {
    "Mastectomy": COLOR_DARK_ACCENT,
    "Breast Conserving": COLOR_ALIVE,
    "Missing / Unavailable": COLOR_UNKNOWN,
}
STAGE_COLORS: Dict[str, str] = {
    "Stage 0": "#A9C8C5",
    "Stage 1": COLOR_ALIVE,
    "Stage 2": COLOR_SECONDARY,
    "Stage 3": COLOR_PRIMARY,
    "Stage 4": COLOR_DARK_ACCENT,
    "Missing / Unavailable": COLOR_UNKNOWN,
}
GRADE_COLORS: Dict[str, str] = {
    "Grade 1": COLOR_ALIVE,
    "Grade 2": COLOR_SECONDARY,
    "Grade 3": COLOR_PRIMARY,
    "Missing / Unavailable": COLOR_UNKNOWN,
}
SERIES_PALETTE: List[str] = [
    COLOR_PRIMARY,
    COLOR_ALIVE,
    COLOR_SECONDARY,
    COLOR_DARK_ACCENT,
    "#B86E35",
    "#4D6D9A",
    "#6D8B74",
]
LINE_DASH_STYLES: List[str] = [
    "solid",
    "dash",
    "dot",
    "dashdot",
    "longdash",
    "longdashdot",
    "solid",
]

PLOTLY_CONFIG = {"displayModeBar": "hover", "responsive": True}
FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

SMALL_CELL_CAUTION = 10
SMALL_CELL_SUPPRESS = 5
MIN_KM_GROUP_N = SMALL_CELL_CAUTION

NODAL_LABELS: List[str] = [
    "0 (Node-negative)",
    "1–3 positive",
    "4–9 positive",
    "10+ positive",
]


def inject_custom_css() -> None:
    """Apply restrained, high-contrast healthcare analytics styling within app.py."""
    css = f"""
    <style>
        /* Canvas & base typography */
        .stApp {{
            background-color: {COLOR_BG};
            color: {COLOR_TEXT};
            font-family: {FONT_STACK};
        }}
        header[data-testid="stHeader"] {{
            background-color: {COLOR_BG};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {COLOR_CARD_BG};
            border-right: 1px solid {COLOR_BORDER};
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.4rem;
        }}

        /* Header brand block */
        .btd-header {{
            background-color: {COLOR_CARD_BG};
            border: 1px solid {COLOR_BORDER};
            border-top: 4px solid {COLOR_PRIMARY};
            border-radius: 12px;
            padding: 1.35rem 1.65rem 1.2rem 1.65rem;
            margin-bottom: 0.9rem;
        }}
        .btd-eyebrow {{
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: {COLOR_PRIMARY};
            margin-bottom: 0.25rem;
        }}
        .btd-title {{
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            color: {COLOR_TEXT};
            line-height: 1.15;
            margin: 0;
            padding: 0;
        }}
        .btd-subtitle {{
            font-size: 1.05rem;
            font-weight: 500;
            color: {COLOR_DARK_ACCENT};
            margin: 0.25rem 0 0.55rem 0;
        }}
        .btd-desc {{
            font-size: 0.92rem;
            color: {COLOR_MUTED};
            margin: 0;
            line-height: 1.48;
            max-width: 900px;
        }}

        /* Methodology / status strip */
        .btd-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 1.1rem;
        }}
        .btd-pill {{
            background-color: {COLOR_CARD_BG};
            border: 1px solid {COLOR_BORDER};
            border-radius: 999px;
            padding: 0.28rem 0.78rem;
            font-size: 0.8rem;
            color: {COLOR_TEXT};
            font-weight: 500;
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
        }}
        .btd-pill-accent {{
            border-color: #D8B4C1;
            background-color: #FAF1F4;
            color: {COLOR_DARK_ACCENT};
        }}
        .btd-pill-muted {{
            color: {COLOR_MUTED};
        }}

        /* KPI cards */
        .btd-kpi-card {{
            background-color: {COLOR_CARD_BG};
            border: 1px solid {COLOR_BORDER};
            border-left: 3px solid {COLOR_PRIMARY};
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            min-height: 112px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .btd-kpi-card.secondary {{
            border-left-color: {COLOR_SECONDARY};
        }}
        .btd-kpi-card.teal {{
            border-left-color: {COLOR_ALIVE};
        }}
        .btd-kpi-card.dark {{
            border-left-color: {COLOR_DARK_ACCENT};
        }}
        .btd-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {COLOR_MUTED};
            line-height: 1.25;
        }}
        .btd-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {COLOR_TEXT};
            margin: 0.28rem 0 0.22rem 0;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .btd-kpi-foot {{
            font-size: 0.78rem;
            color: {COLOR_MUTED};
            line-height: 1.3;
        }}

        /* Section headers & cards */
        .btd-section-title {{
            font-size: 1.18rem;
            font-weight: 650;
            color: {COLOR_TEXT};
            margin: 0.2rem 0 0.15rem 0;
        }}
        .btd-section-sub {{
            font-size: 0.88rem;
            color: {COLOR_MUTED};
            margin: 0 0 0.85rem 0;
        }}
        .btd-insight-box {{
            background-color: {COLOR_CARD_BG};
            border: 1px solid {COLOR_BORDER};
            border-left: 3px solid {COLOR_SECONDARY};
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-top: 0.5rem;
        }}
        .btd-insight-title {{
            font-size: 0.9rem;
            font-weight: 650;
            color: {COLOR_DARK_ACCENT};
            margin-bottom: 0.45rem;
        }}
        .btd-insight-list {{
            margin: 0;
            padding-left: 1.15rem;
            font-size: 0.9rem;
            color: {COLOR_TEXT};
            line-height: 1.55;
        }}
        .btd-insight-list li {{
            margin-bottom: 0.3rem;
        }}
        .btd-caveat-box {{
            background-color: #FAF1F4;
            border: 1px solid #E8CFD7;
            border-radius: 8px;
            padding: 0.72rem 0.95rem;
            font-size: 0.85rem;
            color: {COLOR_DARK_ACCENT};
            line-height: 1.45;
            margin: 0.55rem 0;
        }}
        .btd-limitation-card {{
            background-color: {COLOR_CARD_BG};
            border: 1px solid {COLOR_BORDER};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            height: 100%;
            margin-bottom: 0.5rem;
        }}
        .btd-limitation-card h4 {{
            font-size: 0.92rem;
            font-weight: 650;
            color: {COLOR_DARK_ACCENT};
            margin: 0 0 0.3rem 0;
            padding: 0;
        }}
        .btd-limitation-card p {{
            font-size: 0.84rem;
            color: {COLOR_MUTED};
            margin: 0;
            line-height: 1.45;
        }}
        .btd-sidebar-heading {{
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {COLOR_DARK_ACCENT};
            margin: 0.25rem 0 0.45rem 0;
        }}
        .btd-footer {{
            background-color: {COLOR_CARD_BG};
            border: 1px solid {COLOR_BORDER};
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-top: 1.5rem;
            font-size: 0.83rem;
            color: {COLOR_MUTED};
            line-height: 1.52;
        }}
        .btd-footer a {{
            color: {COLOR_PRIMARY};
            text-decoration: none;
            font-weight: 500;
        }}
        .btd-footer a:hover {{
            text-decoration: underline;
        }}

        /* Streamlit native containers & tabs refinement */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {COLOR_CARD_BG};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 0.35rem 0.4rem;
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            gap: 0.35rem;
            border-bottom: 1px solid {COLOR_BORDER};
            padding-bottom: 0;
            margin-bottom: 0.95rem;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            font-size: 0.9rem;
            font-weight: 600;
            color: {COLOR_MUTED};
            padding: 0.55rem 0.95rem;
            border-bottom: 2px solid transparent;
            background-color: transparent;
        }}
        div[data-testid="stTabs"] button[aria-selected="true"] {{
            color: {COLOR_PRIMARY};
            border-bottom: 2px solid {COLOR_PRIMARY};
            background-color: transparent;
        }}

        /* Dataframe crispness */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {COLOR_BORDER};
            border-radius: 8px;
            overflow: hidden;
        }}

        /* Responsive stacking tweak */
        @media (max-width: 900px) {{
            .btd-title {{ font-size: 1.48rem; }}
            .btd-kpi-value {{ font-size: 1.38rem; }}
            .btd-header {{ padding: 1.05rem 1.1rem; }}
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def style_plotly_figure(
    fig: go.Figure,
    *,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
    show_legend: bool = True,
    legend_bottom: bool = True,
    barmode: Optional[str] = None,
) -> go.Figure:
    """Apply a consistent, accessible, responsive Plotly theme across all charts."""
    layout_kwargs: Dict[str, Any] = {
        "font": {"family": FONT_STACK, "size": 12, "color": COLOR_TEXT},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": COLOR_CARD_BG,
        "height": height,
        "hoverlabel": {
            "bgcolor": COLOR_CARD_BG,
            "bordercolor": COLOR_BORDER,
            "font": {"family": FONT_STACK, "size": 12, "color": COLOR_TEXT},
        },
        "margin": {
            "l": 56,
            "r": 22,
            "t": 50 if title else 24,
            "b": 88 if (show_legend and legend_bottom) else 52,
        },
        "showlegend": show_legend,
        "xaxis": {
            "title": {"text": xaxis_title, "font": {"size": 12.5, "color": COLOR_MUTED}},
            "tickfont": {"size": 11.5, "color": COLOR_TEXT},
            "gridcolor": "#F0ECF3",
            "linecolor": "#D7D1DD",
            "zeroline": False,
            "automargin": True,
        },
        "yaxis": {
            "title": {"text": yaxis_title, "font": {"size": 12.5, "color": COLOR_MUTED}},
            "tickfont": {"size": 11.5, "color": COLOR_TEXT},
            "gridcolor": "#EDE8F1",
            "linecolor": "#D7D1DD",
            "zeroline": False,
            "automargin": True,
        },
    }
    if title:
        # NOTE: font "weight" intentionally omitted for compatibility with older
        # Plotly versions allowed by requirements.txt.
        layout_kwargs["title"] = {
            "text": title,
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 14.5, "color": COLOR_TEXT},
        }
    if show_legend and legend_bottom:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11.5, "color": COLOR_TEXT},
            "bgcolor": "rgba(0,0,0,0)",
            "title": {"text": ""},
        }
    elif show_legend:
        layout_kwargs["legend"] = {
            "font": {"size": 11.5, "color": COLOR_TEXT},
            "bgcolor": "rgba(0,0,0,0)",
        }
    if barmode:
        layout_kwargs["barmode"] = barmode

    fig.update_layout(**layout_kwargs)
    return fig


def render_kpi_card(
    label: str,
    value: str,
    footnote: str,
    accent: str = "primary",
) -> None:
    """Render a restrained, accessible KPI card with explicit denominator copy."""
    accent_cls = "" if accent == "primary" else f" {accent}"
    st.markdown(
        f"""
        <div class="btd-kpi-card{accent_cls}">
            <div class="btd-kpi-label">{html.escape(label)}</div>
            <div class="btd-kpi-value">{html.escape(value)}</div>
            <div class="btd-kpi-foot">{html.escape(footnote)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_section(df: pd.DataFrame) -> None:
    """Render requested cohort KPIs with explicit source and denominators."""
    metrics = compute_kpi_metrics(df)
    cards = [
        (
            "Total Patients",
            f"{metrics['total_patients']:,}",
            "Unique patients in the selected cohort",
            "primary",
        ),
        (
            "Average Age at Diagnosis",
            f"{metrics['average_age']:.1f} years"
            if metrics["average_age"] is not None
            else "N/A",
            f"Valid age recorded for {metrics['average_age_n']:,} patients",
            "teal",
        ),
        (
            "Alive at Last Follow-up",
            f"{metrics['alive']:,}",
            f"Of {metrics['known_os_status_n']:,} with recorded survival status; "
            f"{metrics['unknown_os_status_n']:,} missing / unrecognized",
            "primary",
        ),
        (
            "Recorded Deaths",
            f"{metrics['recorded_deaths']:,}",
            f"Of {metrics['known_os_status_n']:,} with recorded survival status; "
            f"{metrics['unknown_os_status_n']:,} missing / unrecognized",
            "dark",
        ),
        (
            "Median Recorded OS Duration",
            f"{metrics['median_recorded_os_duration']:.1f} months"
            if metrics["median_recorded_os_duration"] is not None
            else "N/A",
            f"OS_MONTHS available for {metrics['recorded_os_duration_n']:,} patients",
            "secondary",
        ),
        (
            "Chemotherapy Utilisation",
            f"{metrics['chemotherapy_utilisation_pct']:.1f}%"
            if metrics["chemotherapy_utilisation_pct"] is not None
            else "N/A",
            f"Yes among {metrics['known_chemotherapy_n']:,} known; "
            f"{metrics['unknown_chemotherapy_n']:,} missing / unrecognized",
            "teal",
        ),
    ]

    for offset in (0, 3):
        columns = st.columns(3)
        for column, card in zip(columns, cards[offset : offset + 3]):
            with column:
                render_kpi_card(*card[:3], accent=card[3])

    st.caption(
        "All figures use the selected unique-patient cohort. Alive/deceased counts use "
        "recorded OS_STATUS at last follow-up; they do not represent permanent cancer "
        "survival or national breast-cancer death totals. The median is the median of "
        "recorded OS_MONTHS durations, not a Kaplan–Meier median survival estimate. "
        "Chemotherapy utilisation excludes missing or unrecognized status from its denominator."
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a crisp section title and supporting one-line description."""
    sub_html = (
        f'<p class="btd-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    )
    st.markdown(
        f'<h3 class="btd-section-title">{html.escape(title)}</h3>{sub_html}',
        unsafe_allow_html=True,
    )


def render_insights_box(title: str, bullets: Sequence[str]) -> None:
    """Render dynamic, data-computed analytical takeaways."""
    if not bullets:
        return
    items = "".join(f"<li>{html.escape(b)}</li>" for b in bullets)
    st.markdown(
        f"""
        <div class="btd-insight-box">
            <div class="btd-insight-title">{html.escape(title)}</div>
            <ul class="btd-insight-list">{items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_caveat_box(text: str) -> None:
    """Render an inline clinical/statistical interpretation caveat."""
    st.markdown(
        f'<div class="btd-caveat-box">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def hex_to_rgba(hex_color: str, alpha: float = 0.14) -> str:
    """Convert a #RRGGBB hex string to rgba() for subtle Plotly CI bands."""
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})"


# ---------------------------------------------------------------------------
# Phase 4: Analytical & Survival Helper Functions (Aggregate-Only Outputs)
# ---------------------------------------------------------------------------


def derive_nodal_group(series: pd.Series) -> pd.Categorical:
    """Bin verified positive lymph node counts into clinical aggregate bands."""
    bins = [-0.1, 0.5, 3.5, 9.5, float("inf")]
    return pd.cut(series, bins=bins, labels=NODAL_LABELS, right=True)


def get_survival_subset(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    *,
    strict_positive: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Keep finite nonnegative durations and binary events; zero is valid by default."""
    patients = unique_patient_rows(df)
    total = len(patients)
    if duration_col not in df.columns or event_col not in df.columns:
        return patients.iloc[0:0].copy(), total

    durations = pd.Series(
        pd.to_numeric(patients[duration_col], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        ),
        index=patients.index,
    )
    events = pd.Series(
        pd.to_numeric(patients[event_col], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        ),
        index=patients.index,
    )
    duration_valid = pd.Series(
        np.isfinite(durations.to_numpy()), index=patients.index
    )
    if strict_positive:
        duration_valid &= durations.gt(0)
    else:
        duration_valid &= durations.ge(0)
    event_valid = events.isin((0.0, 1.0))
    mask = duration_valid & event_valid

    subset = patients.loc[mask].copy()
    subset[duration_col] = durations.loc[mask]
    subset[event_col] = events.loc[mask].astype(int)
    return subset, total - len(subset)


def compute_km_overall_metrics(
    df: pd.DataFrame,
    duration_col: str = "OS_MONTHS_NUM",
    event_col: str = "OS_EVENT",
    strict_positive: bool = False,
) -> Dict[str, Any]:
    """Compute aggregate Kaplan–Meier summary metrics for the active cohort."""
    sub, excluded = get_survival_subset(
        df, duration_col, event_col, strict_positive=strict_positive
    )
    n = count_unique_patients(sub)
    if n == 0:
        return {
            "n": 0,
            "excluded": excluded,
            "events": 0,
            "median_followup": None,
            "median_survival": None,
            "median_display": "Unavailable",
            "surv_60m": None,
            "surv_120m": None,
        }
    durations = sub[duration_col].astype(float)
    events = sub[event_col].astype(int)
    kmf = KaplanMeierFitter()
    kmf.fit(durations, event_observed=events)
    med = float(kmf.median_survival_time_)
    med_display = "Not reached" if np.isinf(med) or np.isnan(med) else f"{med:.1f} mo"
    s60 = float(kmf.predict(60.0)) if durations.max() >= 60.0 else None
    s120 = float(kmf.predict(120.0)) if durations.max() >= 120.0 else None
    return {
        "n": n,
        "excluded": excluded,
        "events": int(events.sum()),
        "median_followup": float(durations.median()),
        "median_survival": None if (np.isinf(med) or np.isnan(med)) else med,
        "median_display": med_display,
        "surv_60m": s60,
        "surv_120m": s120,
    }


def _ordered_categories_for_column(df: pd.DataFrame, col: str) -> List[Any]:
    """Return consistent display order for known ordinal/categorical columns."""
    s = df[col]
    if isinstance(s.dtype, pd.CategoricalDtype):
        present = set(s.dropna().unique())
        return [c for c in s.cat.categories if c in present]
    present_list = sorted(s.dropna().unique(), key=lambda x: str(x))
    return present_list


def build_km_figure_and_tables(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    group_col: Optional[str],
    outcome_label: str,
    *,
    show_ci: bool = True,
    strict_positive: bool = False,
) -> Tuple[go.Figure, pd.DataFrame, pd.DataFrame, Optional[str], int, int]:
    """
    Fit Kaplan–Meier curve(s) using lifelines and return:
    (figure, summary_df, at_risk_df, logrank_text, n_included, n_excluded).
    """
    sub, n_excluded = get_survival_subset(
        df, duration_col, event_col, strict_positive=strict_positive
    )
    if group_col is not None:
        if group_col not in sub.columns:
            return go.Figure(), pd.DataFrame(), pd.DataFrame(), None, 0, n_excluded
        n_missing_group = count_unique_patients(sub.loc[sub[group_col].isna()])
        sub = sub.loc[sub[group_col].notna()].copy()
        n_excluded += n_missing_group

    fig = go.Figure()
    if sub.empty:
        return fig, pd.DataFrame(), pd.DataFrame(), None, 0, n_excluded

    time_points = [0, 60, 120, 180, 240, 300]
    max_t = float(sub[duration_col].max())
    visible_tp = [tp for tp in time_points if tp <= max_t + 1e-6] or [0]

    if group_col is None:
        groups: List[Tuple[str, pd.DataFrame]] = [("All Filtered Patients", sub)]
    else:
        cats = _ordered_categories_for_column(sub, group_col)
        groups = [(str(cat), sub.loc[sub[group_col] == cat]) for cat in cats]

    summary_rows: List[Dict[str, Any]] = []
    at_risk_rows: List[Dict[str, Any]] = []
    eligible_for_logrank: List[Tuple[str, pd.DataFrame]] = []
    n_included = 0
    n_small_groups_suppressed = 0

    for idx, (label, gdf) in enumerate(groups):
        n_g = count_unique_patients(gdf)
        if n_g == 0:
            continue
        if group_col is not None and n_g < MIN_KM_GROUP_N:
            n_small_groups_suppressed += n_g
            continue
        n_included += n_g
        color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        dash = LINE_DASH_STYLES[idx % len(LINE_DASH_STYLES)]
        durations = gdf[duration_col].astype(float)
        events = gdf[event_col].astype(int)
        n_events = int(events.sum())
        n_censored = n_g - n_events

        kmf = KaplanMeierFitter()
        kmf.fit(durations, event_observed=events, label=label)

        timeline = kmf.survival_function_.index.to_numpy()
        surv_vals = (kmf.survival_function_[label].to_numpy() * 100.0)
        ci_lower = (kmf.confidence_interval_survival_function_.iloc[:, 0].to_numpy() * 100.0)
        ci_upper = (kmf.confidence_interval_survival_function_.iloc[:, 1].to_numpy() * 100.0)

        # Shaded 95% CI ribbon
        if show_ci and n_g >= SMALL_CELL_SUPPRESS:
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([timeline, timeline[::-1]]),
                    y=np.concatenate([ci_upper, ci_lower[::-1]]),
                    fill="toself",
                    fillcolor=hex_to_rgba(color, 0.11),
                    line={"width": 0},
                    hoverinfo="skip",
                    showlegend=False,
                    name=f"{label} 95% CI",
                )
            )

        caution_tag = " *" if n_g < SMALL_CELL_CAUTION else ""
        fig.add_trace(
            go.Scatter(
                x=timeline,
                y=surv_vals,
                mode="lines",
                name=f"{label} (n={n_g:,}){caution_tag}",
                line={"color": color, "width": 2.4, "dash": dash, "shape": "hv"},
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Time: %{x:.1f} months<br>"
                    "Estimated probability: %{y:.1f}%<extra></extra>"
                ),
            )
        )

        # Median survival is only reported when the Kaplan–Meier curve reaches 0.5.
        med = float(kmf.median_survival_time_)
        if np.isinf(med) or np.isnan(med):
            med_str = "Not reached"
        else:
            med_str = f"{med:.1f} mo"

        def _rate_str(tp: float) -> str:
            if n_g < SMALL_CELL_SUPPRESS:
                return "Suppressed (n<5)"
            if durations.max() < tp:
                return "—"
            return f"{float(kmf.predict(tp)) * 100.0:.1f}%"

        summary_rows.append(
            {
                "Group": f"{label}{caution_tag}",
                "Patients (n)": n_g,
                "Events": n_events if n_g >= SMALL_CELL_SUPPRESS else "n<5",
                "Censored": n_censored if n_g >= SMALL_CELL_SUPPRESS else "n<5",
                "Median Survival": (
                    med_str
                    if med_str == "Not reached" or n_g >= SMALL_CELL_SUPPRESS
                    else "Suppressed (n<5)"
                ),
                "5-Year (60 mo)": _rate_str(60.0),
                "10-Year (120 mo)": _rate_str(120.0),
            }
        )

        # At-risk counts follow the same small-cell suppression rule
        risk_entry: Dict[str, Any] = {"Group": f"{label}{caution_tag}"}
        for tp in visible_tp:
            at_risk_n = int((durations >= tp).sum())
            risk_entry[f"{tp} mo"] = (
                at_risk_n if n_g >= SMALL_CELL_SUPPRESS else "n<5"
            )
        at_risk_rows.append(risk_entry)

        if group_col is not None and n_g >= MIN_KM_GROUP_N:
            eligible_for_logrank.append((label, gdf))

    n_excluded += n_small_groups_suppressed

    # Unadjusted log-rank test (only when >=2 strata with n >= 5)
    logrank_text: Optional[str] = None
    if group_col is not None:
        if len(eligible_for_logrank) == 2:
            (_, g1), (_, g2) = eligible_for_logrank
            lr = logrank_test(
                g1[duration_col].astype(float),
                g2[duration_col].astype(float),
                event_observed_A=g1[event_col].astype(int),
                event_observed_B=g2[event_col].astype(int),
            )
            p_str = "p < 0.0001" if lr.p_value < 0.0001 else f"p = {lr.p_value:.4f}"
            logrank_text = (
                f"Unadjusted log-rank test (2 groups, n ≥ {MIN_KM_GROUP_N}; "
                f"smaller groups are suppressed and excluded): "
                f"χ² = {lr.test_statistic:.2f}, {p_str}"
            )
        elif len(eligible_for_logrank) > 2:
            lr_df = pd.concat([g for _, g in eligible_for_logrank], ignore_index=True)
            mlr = multivariate_logrank_test(
                lr_df[duration_col].astype(float),
                lr_df[group_col].astype(str),
                lr_df[event_col].astype(int),
            )
            p_str = "p < 0.0001" if mlr.p_value < 0.0001 else f"p = {mlr.p_value:.4f}"
            logrank_text = (
                f"Unadjusted multivariate log-rank test "
                f"({len(eligible_for_logrank)} groups, n ≥ {MIN_KM_GROUP_N}; "
                f"smaller groups are suppressed and excluded): "
                f"χ² = {mlr.test_statistic:.2f}, {p_str}"
            )
        else:
            logrank_text = (
                "Log-rank test skipped: fewer than two groups meet the minimum "
                f"size (n ≥ {MIN_KM_GROUP_N})."
            )

    title_suffix = f" by {group_col.replace('_LABEL', '').replace('_', ' ').title()}" if group_col else " (Overall Cohort)"
    fig.update_yaxes(range=[0, 103], ticksuffix="%")
    style_plotly_figure(
        fig,
        title=f"Kaplan–Meier {outcome_label}{title_suffix}",
        xaxis_title="Time since diagnosis (months)",
        yaxis_title=f"{outcome_label} probability (%)",
        height=440,
        show_legend=True,
        legend_bottom=True,
    )

    return (
        fig,
        pd.DataFrame(summary_rows),
        pd.DataFrame(at_risk_rows),
        logrank_text,
        n_included,
        n_excluded,
    )


def compute_subgroup_outcomes_table(
    df: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    """
    Build an aggregate-only subgroup outcome table with small-cell caution (<10)
    and rate suppression (<5). Never exposes patient rows or IDs.
    """
    cats = _ordered_categories_for_column(df, group_col)
    rows: List[Dict[str, Any]] = []
    include_missing = bool(df[group_col].isna().any())

    iter_items: List[Tuple[str, pd.DataFrame]] = [
        (str(cat), df.loc[df[group_col] == cat]) for cat in cats
    ]
    if include_missing:
        iter_items.append(("Missing / Unavailable", df.loc[df[group_col].isna()]))

    for label, gdf in iter_items:
        n = count_unique_patients(gdf)
        if n == 0:
            continue
        caution = " *" if n < SMALL_CELL_CAUTION else ""
        os_evaluable = gdf.loc[
            gdf["OS_MONTHS_NUM"].notna()
            & (gdf["OS_MONTHS_NUM"] >= 0)
            & gdf["OS_EVENT"].notna()
        ]
        n_os = count_unique_patients(os_evaluable)
        valid_ages = gdf["AGE_AT_DIAGNOSIS_NUM"].dropna()
        med_age = float(valid_ages.median()) if not valid_ages.empty else None

        if n < SMALL_CELL_SUPPRESS:
            rows.append(
                {
                    "Subgroup": f"{label}{caution}",
                    "Patients (n)": n,
                    "Median Age (yr)": "Suppressed (n<5)",
                    "OS Evaluable (n)": "n<5",
                    "Recorded Deceased (%)": "Suppressed (n<5)",
                    "Disease-Attributed Death (%)": "Suppressed (n<5)",
                    "Median Follow-Up (mo)": "Suppressed (n<5)",
                }
            )
            continue

        deceased_pct = (
            f"{100.0 * int(os_evaluable['OS_EVENT'].sum()) / n_os:.1f}%"
            if n_os >= SMALL_CELL_SUPPRESS
            else ("Suppressed (n<5)" if n_os > 0 else "—")
        )
        known_vital = gdf.loc[gdf["VITAL_STATUS"].notna()]
        n_vital = count_unique_patients(known_vital)
        dod_pct = (
            f"{100.0 * int((known_vital['VITAL_STATUS'] == 'Died of Disease').sum()) / n_vital:.1f}%"
            if n_vital >= SMALL_CELL_SUPPRESS
            else ("Suppressed (n<5)" if n_vital > 0 else "—")
        )
        med_fu = (
            f"{float(os_evaluable['OS_MONTHS_NUM'].median()):.1f}"
            if n_os >= SMALL_CELL_SUPPRESS
            else "—"
        )
        rows.append(
            {
                "Subgroup": f"{label}{caution}",
                "Patients (n)": n,
                "Median Age (yr)": f"{med_age:.1f}" if med_age is not None else "—",
                "OS Evaluable (n)": n_os if n_os >= SMALL_CELL_SUPPRESS else "n<5",
                "Recorded Deceased (%)": deceased_pct,
                "Disease-Attributed Death (%)": dod_pct,
                "Median Follow-Up (mo)": med_fu,
            }
        )
    return pd.DataFrame(rows)


def compute_key_findings(df: pd.DataFrame) -> List[str]:
    """Create three denominator-explicit, descriptive findings for the active cohort."""
    patients = unique_patient_rows(df)
    if patients.empty:
        return [
            "Age distribution finding unavailable: no patients match the selected filters.",
            "Stage-outcome pattern unavailable: no patients match the selected filters.",
            "Treatment pattern unavailable: no patients match the selected filters.",
        ]

    findings: List[str] = []
    if "AGE_GROUP" in patients.columns:
        valid_age = patients.loc[patients["AGE_GROUP"].notna()]
        age_counts = {
            label: count_unique_patients(valid_age.loc[valid_age["AGE_GROUP"] == label])
            for label in AGE_LABELS
        }
        age_counts = {label: n for label, n in age_counts.items() if n > 0}
    else:
        age_counts = {}
        valid_age = patients.iloc[0:0]

    if age_counts:
        top_age = max(AGE_LABELS, key=lambda label: age_counts.get(label, 0))
        n_age_valid = count_unique_patients(valid_age)
        n_selected = count_unique_patients(patients)
        top_age_n = age_counts[top_age]
        findings.append(
            f"The largest age group represented in the selected cohort is {top_age}: "
            f"{top_age_n:,} of {n_age_valid:,} patients with valid age data "
            f"({100.0 * top_age_n / n_age_valid:.1f}% of age-valid patients; "
            f"{100.0 * top_age_n / n_selected:.1f}% of all selected patients). "
            "This describes the selected "
            "study cohort, not population-wide incidence."
        )
    else:
        findings.append(
            "The largest age group represented in the selected cohort is unavailable "
            "because no patients have valid age-group data."
        )

    stage_rates: List[Dict[str, Any]] = []
    if {"TUMOR_STAGE_LABEL", "OS_EVENT"}.issubset(patients.columns):
        stage_values = patients["TUMOR_STAGE_LABEL"].astype("object")
        known_status = patients["OS_EVENT"].isin((0, 1))
        stage_order = [STAGE_LABELS[k] for k in sorted(STAGE_LABELS)]
        for stage in stage_order:
            stage_mask = stage_values.eq(stage)
            stage_n = count_unique_patients(patients.loc[stage_mask])
            stage_known = patients.loc[stage_mask & known_status]
            n_known = count_unique_patients(stage_known)
            if n_known >= SMALL_CELL_CAUTION:
                deaths = int(stage_known["OS_EVENT"].eq(1).sum())
                stage_rates.append(
                    {
                        "stage": stage,
                        "patients": stage_n,
                        "known": n_known,
                        "deaths": deaths,
                        "rate": 100.0 * deaths / stage_n,
                        "known_rate": 100.0 * deaths / n_known,
                    }
                )

    if len(stage_rates) >= 2:
        lowest = min(stage_rates, key=lambda row: row["rate"])
        highest = max(stage_rates, key=lambda row: row["rate"])
        if highest["stage"] == lowest["stage"]:
            findings.append(
                "Recorded death proportions were equal across tumour stages with "
                f"at least {SMALL_CELL_CAUTION} known OS_STATUS records in the selected "
                f"cohort ({highest['deaths']:,}/{highest['patients']:,} patients in each "
                f"stage; {highest['rate']:.1f}%). Percentages use the full stage-group "
                "denominator, matching the chart; this is descriptive, not causal."
            )
        else:
            findings.append(
                "Among tumour stages with at least "
                f"{SMALL_CELL_CAUTION} known OS_STATUS records, the recorded-death "
                f"share of all patients in each stage (the chart denominator) ranged "
                f"from {lowest['stage']} ({lowest['deaths']:,}/{lowest['patients']:,}; "
                f"{lowest['rate']:.1f}%; {lowest['known']:,} known OS statuses, of which "
                f"{lowest['known_rate']:.1f}% were recorded deceased) to {highest['stage']} "
                f"({highest['deaths']:,}/{highest['patients']:,}; {highest['rate']:.1f}%; "
                f"{highest['known']:,} known OS statuses, of which "
                f"{highest['known_rate']:.1f}% were recorded deceased). These are "
                "observed cohort proportions and do not imply causation."
            )
    else:
        findings.append(
            "Stage-outcome comparison is unavailable: fewer than two tumour stages "
            f"have at least {SMALL_CELL_CAUTION} patients with known OS_STATUS."
        )

    surgery_known = (
        patients["BREAST_SURGERY_LABEL"].dropna()
        if "BREAST_SURGERY_LABEL" in patients.columns
        else pd.Series(dtype="object")
    )
    chemo_known = (
        patients["CHEMOTHERAPY_LABEL"].dropna()
        if "CHEMOTHERAPY_LABEL" in patients.columns
        else pd.Series(dtype="object")
    )
    if len(surgery_known) >= len(chemo_known) and len(surgery_known) >= SMALL_CELL_CAUTION:
        surgery_counts = surgery_known.value_counts()
        largest_n = int(surgery_counts.max())
        most_common = [
            str(category) for category, count in surgery_counts.items()
            if int(count) == largest_n
        ]
        category_text = ", ".join(most_common)
        n_selected = count_unique_patients(patients)
        findings.append(
            f"The most commonly recorded surgery type in the selected cohort is "
            f"{category_text} ({largest_n:,} of {len(surgery_known):,} patients "
            f"with a recognized surgery type; "
            f"{100.0 * largest_n / len(surgery_known):.1f}% of recognized surgery "
            f"records; {100.0 * largest_n / n_selected:.1f}% of all selected "
            "patients). This is a descriptive "
            "treatment pattern, not a measure of effectiveness or safety."
        )
    elif len(chemo_known) >= SMALL_CELL_CAUTION:
        chemo_yes = int(chemo_known.eq("Yes").sum())
        findings.append(
            f"Chemotherapy was recorded for {chemo_yes:,} of {len(chemo_known):,} "
            f"patients with known chemotherapy status in the selected cohort "
            f"({100.0 * chemo_yes / len(chemo_known):.1f}%). Missing or unrecognized "
            "statuses are excluded; this is not an estimate of treatment effectiveness."
        )
    else:
        findings.append(
            "Treatment pattern unavailable: fewer than "
            f"{SMALL_CELL_CAUTION} patients have a recognized surgery or chemotherapy status."
        )

    return findings


AGGREGATE_GROUP_SPECS: Dict[str, str] = {
    "Age group": "AGE_GROUP",
    "Tumour stage": "TUMOR_STAGE_LABEL",
    "Breast surgery type": "BREAST_SURGERY_LABEL",
}


def compute_aggregate_group_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Return grouped patient-level outcomes only; never return patient identifiers."""
    if group_col not in AGGREGATE_GROUP_SPECS.values():
        raise ValueError(f"Unsupported aggregate grouping column: {group_col}")

    patients = unique_patient_rows(df)
    output_columns = [
        "Group",
        "Unique patients",
        "Known OS status (n)",
        "Recorded deaths (n)",
        "Recorded deaths among all group patients (%)",
        "Recorded deaths among known OS status (%)",
        "Missing OS status (n)",
        "Missing age (n)",
        "Missing group value (n)",
    ]
    if patients.empty or group_col not in patients.columns:
        return pd.DataFrame(columns=output_columns)

    if group_col == "AGE_GROUP":
        group_values = patients[group_col].astype("object").copy()
        group_values.loc[group_values.isna()] = FILTER_MISSING_LABEL
        preferred_order = AGE_LABELS + [FILTER_MISSING_LABEL]
    elif group_col == "TUMOR_STAGE_LABEL":
        group_values = _filter_category_series(patients, "Tumour stage")
        preferred_order = [STAGE_LABELS[k] for k in sorted(STAGE_LABELS)] + [
            FILTER_MISSING_LABEL
        ]
    else:
        group_values = _filter_category_series(patients, "Breast surgery type")
        preferred_order = ["Mastectomy", "Breast Conserving", FILTER_MISSING_LABEL]

    observed = set(group_values.astype(str).unique())
    ordered_groups = [value for value in preferred_order if value in observed]
    ordered_groups.extend(sorted(observed.difference(ordered_groups)))

    rows: List[Dict[str, Any]] = []
    for group in ordered_groups:
        group_mask = group_values.astype(str).eq(group)
        subgroup = patients.loc[group_mask]
        known_status = subgroup["OS_EVENT"].isin((0, 1))
        n_patients = count_unique_patients(subgroup)
        n_known = count_unique_patients(subgroup.loc[known_status])
        deaths = int(subgroup.loc[known_status, "OS_EVENT"].eq(1).sum())
        if n_patients < SMALL_CELL_SUPPRESS or n_known < SMALL_CELL_SUPPRESS:
            all_group_death_pct = "Suppressed (n<5)" if n_known > 0 else "N/A"
            death_pct = "Suppressed (n<5)" if n_known > 0 else "N/A"
        else:
            all_group_death_pct = f"{100.0 * deaths / n_patients:.1f}%"
            death_pct = f"{100.0 * deaths / n_known:.1f}%"

        rows.append(
            {
                "Group": group,
                "Unique patients": n_patients,
                "Known OS status (n)": n_known,
                "Recorded deaths (n)": deaths,
                "Recorded deaths among all group patients (%)": all_group_death_pct,
                "Recorded deaths among known OS status (%)": death_pct,
                "Missing OS status (n)": n_patients - n_known,
                "Missing age (n)": int(subgroup["AGE_AT_DIAGNOSIS_NUM"].isna().sum()),
                "Missing group value (n)": (
                    n_patients if group == FILTER_MISSING_LABEL else 0
                ),
            }
        )
    return pd.DataFrame(rows, columns=output_columns)


def compute_data_quality_summary(
    result: PipelineResult, df_filtered: pd.DataFrame
) -> pd.DataFrame:
    """Summarize source, selected-cohort missingness, and analysis exclusions."""
    full = unique_patient_rows(result.df)
    selected = unique_patient_rows(df_filtered)
    n_full = count_unique_patients(full)
    n_selected = count_unique_patients(selected)
    rows: List[Dict[str, Any]] = []

    def add_row(
        metric: str,
        full_value: Any,
        selected_value: Any,
        definition: str,
    ) -> None:
        rows.append(
            {
                "Measure": metric,
                "Full/source cohort": full_value,
                "Selected cohort": selected_value,
                "Definition": definition,
            }
        )

    add_row(
        "Input records — patient file",
        result.patient_report.raw_row_count,
        None,
        "Raw source rows before merge or patient-ID exclusion.",
    )
    add_row(
        "Input records — sample file",
        result.sample_report.raw_row_count,
        None,
        "Raw source rows before merge or patient-ID exclusion.",
    )
    add_row("Unique patients", n_full, n_selected, "Unique non-missing PATIENT_ID values.")

    for label, column, definition in (
        ("Records with valid age", "AGE_AT_DIAGNOSIS_NUM", "Valid numeric age in years."),
        ("Records with known outcomes", "OS_EVENT", "OS_STATUS mapped to recorded living or deceased."),
    ):
        full_n = count_unique_patients(full.loc[full[column].notna()])
        selected_n = count_unique_patients(selected.loc[selected[column].notna()])
        add_row(label, full_n, selected_n, definition)

    missing_columns = [
        ("Age at diagnosis", "AGE_AT_DIAGNOSIS"),
        ("OS duration", "OS_MONTHS"),
        ("OS status", "OS_STATUS"),
        ("Vital status", "VITAL_STATUS"),
        ("Tumour stage", "TUMOR_STAGE"),
        ("Breast surgery", "BREAST_SURGERY"),
        ("Chemotherapy", "CHEMOTHERAPY"),
        ("Hormonal therapy", "HORMONE_THERAPY"),
        ("Radiotherapy", "RADIO_THERAPY"),
    ]
    for label, column in missing_columns:
        if column not in full.columns:
            continue
        full_missing = count_unique_patients(full.loc[full[column].isna()])
        selected_missing = count_unique_patients(selected.loc[selected[column].isna()])
        add_row(
            f"Missing values — {label}",
            full_missing,
            selected_missing,
            "Missing source values; not imputed or interpreted as zero.",
        )

    invalid_checks = (
        "Invalid numeric values",
        "Unexpected TUMOR_STAGE category",
        "Unexpected GRADE category",
        "Unexpected category value",
    )
    invalid_value_flags = sum(
        int(issue["Count"])
        for issue in result.validation_issues
        if any(str(issue.get("Check", "")).startswith(prefix) for prefix in invalid_checks)
    )
    add_row(
        "Invalid-value validation flags",
        invalid_value_flags,
        None,
        "Full-source field occurrences flagged by validation; flags may overlap records.",
    )

    _, full_km_excluded = get_survival_subset(
        full, "OS_MONTHS_NUM", "OS_EVENT"
    )
    _, selected_km_excluded = get_survival_subset(
        selected, "OS_MONTHS_NUM", "OS_EVENT"
    )
    add_row(
        "Excluded from Kaplan–Meier OS analysis",
        full_km_excluded,
        selected_km_excluded,
        "Missing/invalid duration or event status; valid duration must be finite and ≥0 months.",
    )
    full_stage_eligible = full.loc[
        full["TUMOR_STAGE_LABEL"].notna()
        & full["OS_EVENT"].isin((0, 1))
    ]
    selected_stage_eligible = selected.loc[
        selected["TUMOR_STAGE_LABEL"].notna()
        & selected["OS_EVENT"].isin((0, 1))
    ]
    add_row(
        "Excluded from stage / OS-status comparison",
        n_full - count_unique_patients(full_stage_eligible),
        n_selected - count_unique_patients(selected_stage_eligible),
        "Missing/invalid tumour stage or OS status.",
    )
    add_row(
        "Excluded from age-group analysis",
        n_full - count_unique_patients(full.loc[full["AGE_GROUP"].notna()]),
        n_selected - count_unique_patients(selected.loc[selected["AGE_GROUP"].notna()]),
        "No valid age value for assigning an age group.",
    )

    summary = pd.DataFrame(rows)
    for column in ("Full/source cohort", "Selected cohort"):
        summary[column] = pd.array(summary[column], dtype="Int64")
    return summary


# ---------------------------------------------------------------------------
# Phase 4: Sidebar Filter Engine (Shared Across All Sections)
# ---------------------------------------------------------------------------

FILTER_ALL_LABEL = "All (including missing / unrecognized)"
FILTER_MISSING_LABEL = "Missing / Unavailable"
FILTER_WIDGET_KEYS = (
    "filter_age_range",
    "filter_include_missing_age",
    "filter_stage",
    "filter_surgery",
    "filter_chemotherapy",
    "filter_hormone_therapy",
    "filter_radiotherapy",
    "filter_survival_status",
)

COHORT_FILTER_SPECS: Dict[str, Tuple[str, Optional[str], Optional[Dict[str, str]]]] = {
    "Tumour stage": ("TUMOR_STAGE", "TUMOR_STAGE_LABEL", None),
    "Breast surgery type": ("BREAST_SURGERY", "BREAST_SURGERY_LABEL", None),
    "Chemotherapy status": ("CHEMOTHERAPY", "CHEMOTHERAPY_LABEL", None),
    "Hormonal therapy status": ("HORMONE_THERAPY", "HORMONE_THERAPY_LABEL", None),
    "Radiotherapy status": ("RADIO_THERAPY", "RADIO_THERAPY_LABEL", None),
    "Recorded survival status": (
        "OS_STATUS",
        None,
        {"0:LIVING": "Alive at last follow-up", "1:DECEASED": "Recorded deceased"},
    ),
}


def _filter_category_series(df: pd.DataFrame, filter_name: str) -> pd.Series:
    """Create transparent display values while preserving unknown source values."""
    source_col, display_col, value_map = COHORT_FILTER_SPECS[filter_name]
    source = df[source_col]
    if value_map is not None:
        labels = source.map(value_map).astype("object")
    else:
        labels = df[display_col].astype("object")

    missing = source.isna()
    unrecognized = source.notna() & labels.isna()
    labels = labels.copy()
    labels.loc[missing] = FILTER_MISSING_LABEL
    labels.loc[unrecognized] = (
        "Unrecognized: " + source.loc[unrecognized].astype(str)
    )
    return labels.astype(str)


def _filter_category_options(df: pd.DataFrame, filter_name: str) -> List[str]:
    """Return observed filter choices only, with All first."""
    observed = _filter_category_series(df, filter_name).unique().tolist()
    return [FILTER_ALL_LABEL] + sorted(observed)


def _mapped_source_category_series(
    df: pd.DataFrame,
    source_column: str,
    value_map: Dict[str, str],
) -> pd.Series:
    """Map known source values and keep missing and unrecognized values distinct."""
    source = df[source_column]
    labels = source.map(value_map).astype("object")
    missing = source.isna()
    unrecognized = source.notna() & labels.isna()
    labels.loc[missing] = FILTER_MISSING_LABEL
    labels.loc[unrecognized] = "Unrecognized: " + source.loc[unrecognized].astype(str)
    return labels.astype(str)


def compute_source_category_summary(
    df: pd.DataFrame,
    filter_name: str,
) -> pd.DataFrame:
    """Count observed source categories, retaining missing and unknown values."""
    patients = unique_patient_rows(df)
    if filter_name not in COHORT_FILTER_SPECS:
        raise ValueError(f"Unsupported cohort filter: {filter_name}")
    categories = _filter_category_series(patients, filter_name)
    total = len(patients)
    counts = categories.value_counts(sort=False)
    return pd.DataFrame(
        [
            {
                "Category": category,
                "Unique Patients": int(count),
                "Share of Cohort (%)": 100.0 * int(count) / total if total else 0.0,
            }
            for category, count in counts.items()
        ]
    )


def compute_grouped_status_counts(
    df: pd.DataFrame,
    group_values: pd.Series,
    status_values: pd.Series,
    group_order: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return unique-patient counts by group and recorded status."""
    patients = unique_patient_rows(df)
    grouped = pd.DataFrame(
        {
            "Group": group_values.reindex(patients.index).astype(str),
            "Status": status_values.reindex(patients.index).astype(str),
            "PATIENT_ID": patients["PATIENT_ID"],
        },
        index=patients.index,
    )
    counts = pd.crosstab(grouped["Group"], grouped["Status"])
    if group_order is not None:
        ordered = [label for label in group_order if label in counts.index]
        ordered.extend(label for label in counts.index if label not in ordered)
        counts = counts.reindex(ordered, fill_value=0)
    return counts


def apply_cohort_filters(
    df: pd.DataFrame,
    *,
    age_range: Optional[Tuple[float, float]] = None,
    include_missing_age: bool = True,
    category_selections: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Apply all supplied filters together and return unique patient rows."""
    patients = unique_patient_rows(df)
    mask = pd.Series(True, index=patients.index)

    if age_range is not None:
        age_mask = patients["AGE_AT_DIAGNOSIS_NUM"].between(
            age_range[0], age_range[1], inclusive="both"
        )
        if include_missing_age:
            age_mask |= patients["AGE_AT_DIAGNOSIS_NUM"].isna()
        mask &= age_mask

    for filter_name, selected in (category_selections or {}).items():
        if selected and selected != FILTER_ALL_LABEL:
            if filter_name not in COHORT_FILTER_SPECS:
                raise ValueError(f"Unsupported cohort filter: {filter_name}")
            mask &= _filter_category_series(patients, filter_name).eq(selected)

    return patients.loc[mask].copy()


def apply_sidebar_filters(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build clean, labelled sidebar filters strictly from verified columns and
    return (filtered_df, active_filter_descriptions).
    """
    category_selections: Dict[str, str] = {}
    active_labels: List[str] = []
    valid_ages = df["AGE_AT_DIAGNOSIS_NUM"].dropna()
    age_range: Optional[Tuple[float, float]] = None
    include_missing_age = True

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.1rem 0 0.5rem 0; border-bottom: 1px solid {COLOR_BORDER}; margin-bottom: 0.8rem;">
                <div style="font-size:0.72rem; font-weight:700; letter-spacing:0.1em; color:{COLOR_PRIMARY}; text-transform:uppercase;">
                    Clinical Analytics
                </div>
                <div style="font-size:1.12rem; font-weight:700; color:{COLOR_TEXT};">
                    Beyond the Diagnosis
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="btd-sidebar-heading">Cohort Filters</div>', unsafe_allow_html=True)

        if st.button("Reset Filters", width="stretch", key="reset_cohort_filters"):
            for key in FILTER_WIDGET_KEYS:
                st.session_state.pop(key, None)
            st.rerun()

        if not valid_ages.empty:
            min_age = float(valid_ages.min())
            max_age = float(valid_ages.max())
            age_range = st.slider(
                "Age at diagnosis (years)",
                min_value=min_age,
                max_value=max_age,
                value=(min_age, max_age),
                step=1.0,
                key="filter_age_range",
            )
        else:
            st.caption("No valid age values are available in the source cohort.")

        include_missing_age = st.checkbox(
            "Include patients with missing age",
            value=True,
            key="filter_include_missing_age",
        )
        if age_range is not None:
            min_age = float(valid_ages.min())
            max_age = float(valid_ages.max())
            if age_range != (min_age, max_age) or not include_missing_age:
                active_labels.append(
                    f"Age {age_range[0]:g}–{age_range[1]:g}"
                    + ("" if include_missing_age else " (missing excluded)")
                )
        elif not include_missing_age:
            active_labels.append("Age: missing excluded")

        category_widget_keys = {
            "Tumour stage": "filter_stage",
            "Breast surgery type": "filter_surgery",
            "Chemotherapy status": "filter_chemotherapy",
            "Hormonal therapy status": "filter_hormone_therapy",
            "Radiotherapy status": "filter_radiotherapy",
            "Recorded survival status": "filter_survival_status",
        }
        for filter_name, widget_key in category_widget_keys.items():
            if filter_name not in COHORT_FILTER_SPECS:
                continue
            options = _filter_category_options(df, filter_name)
            selected = st.selectbox(
                filter_name,
                options=options,
                index=0,
                key=widget_key,
                help="Choices are derived from observed source data; missing and unrecognized values are separate.",
            )
            category_selections[filter_name] = selected
            if selected != FILTER_ALL_LABEL:
                active_labels.append(f"{filter_name}: {selected}")

        st.divider()

        # Separated explanatory & source controls section
        st.markdown(
            '<div class="btd-sidebar-heading">Source & Methodology</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "**Source:** cBioPortal DataHub (`brca_metabric`), retrieved over HTTPS "
            "at runtime and cached for 1 hour. Internet connectivity is required on "
            "initial uncached load."
        )
        st.caption(
            "**Privacy:** Only aggregate statistics are displayed. Subgroups with "
            f"n < {SMALL_CELL_CAUTION} carry a caution marker (*); rates with "
            f"n < {SMALL_CELL_SUPPRESS} are suppressed."
        )
        if st.button("Reload from Source (Clear Cache)", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    filtered = apply_cohort_filters(
        df,
        age_range=age_range,
        include_missing_age=include_missing_age,
        category_selections=category_selections,
    )
    return filtered, active_labels


# ---------------------------------------------------------------------------
# Phase 4: Tab Rendering Functions
# ---------------------------------------------------------------------------


def render_overview_tab(df: pd.DataFrame) -> None:
    """Tab 1: Executive overview with KPI cards, core distributions & insights."""
    render_kpi_section(df)

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Core distribution charts
    col_l, col_r = st.columns([1.08, 1.0])
    with col_l:
        with st.container(border=True):
            age_sum = compute_age_group_summary(df)
            age_bar_colors = [
                COLOR_UNKNOWN if g == "Missing / Unavailable" else COLOR_PRIMARY
                for g in age_sum["Age Group"]
            ]
            cohort_n = count_unique_patients(df)
            fig_age = go.Figure(
                go.Bar(
                    x=age_sum["Age Group"],
                    y=age_sum["Unique Patients"],
                    marker_color=age_bar_colors,
                    text=[
                        f"{int(n):,}<br>({p:.1f}%)"
                        for n, p in zip(age_sum["Unique Patients"], age_sum["Share of Cohort (%)"])
                    ],
                    textposition="outside",
                    textfont={"size": 11, "color": COLOR_TEXT},
                    customdata=age_sum["Share of Cohort (%)"],
                    hovertemplate=(
                        "<b>%{x}</b><br>Unique patients: %{y:,}"
                        "<br>Share of selected cohort: %{customdata:.1f}%"
                        f"<br>Selected cohort n={cohort_n:,}<extra></extra>"
                    ),
                )
            )
            max_y = max(int(age_sum["Unique Patients"].max()), 1)
            fig_age.update_yaxes(range=[0, max_y * 1.24])
            style_plotly_figure(
                fig_age,
                title="Cohort Distribution by Age Group",
                xaxis_title="Age at diagnosis (years)",
                yaxis_title="Unique patients (n)",
                height=370,
                show_legend=False,
            )
            st.plotly_chart(fig_age, width="stretch", config=PLOTLY_CONFIG)

    with col_r:
        with st.container(border=True):
            vital_status = _mapped_source_category_series(
                unique_patient_rows(df), "VITAL_STATUS", VITAL_STATUS_LABELS
            )
            vs_counts = vital_status.value_counts(sort=False).rename_axis(
                "Outcome Category"
            ).reset_index(name="Unique Patients")
            vs_counts["Share of Cohort (%)"] = (
                100.0 * vs_counts["Unique Patients"] / cohort_n if cohort_n else 0.0
            )
            fig_vs = go.Figure(
                go.Bar(
                    y=vs_counts["Outcome Category"],
                    x=vs_counts["Unique Patients"],
                    orientation="h",
                    marker_color=[
                        VITAL_STATUS_COLORS.get(k, COLOR_UNKNOWN)
                        for k in vs_counts["Outcome Category"]
                    ],
                    text=[
                        f"{int(n):,} ({p:.1f}%)"
                        for n, p in zip(
                            vs_counts["Unique Patients"],
                            vs_counts["Share of Cohort (%)"],
                        )
                    ],
                    textposition="outside",
                    textfont={"size": 11, "color": COLOR_TEXT},
                    customdata=vs_counts["Share of Cohort (%)"],
                    hovertemplate=(
                        "<b>%{y}</b><br>Unique patients: %{x:,}"
                        "<br>Share of selected cohort: %{customdata:.1f}%"
                        f"<br>Selected cohort n={cohort_n:,}<extra></extra>"
                    ),
                )
            )
            max_x = max(int(vs_counts["Unique Patients"].max()), 1)
            fig_vs.update_xaxes(range=[0, max_x * 1.32])
            style_plotly_figure(
                fig_vs,
                title="Recorded Vital Status by Outcome Category",
                xaxis_title="Unique patients (n)",
                yaxis_title="Recorded outcome category",
                height=370,
                show_legend=False,
            )
            st.plotly_chart(fig_vs, width="stretch", config=PLOTLY_CONFIG)
            st.caption(
                f"Denominator: {cohort_n:,} unique patients in the selected cohort. "
                "Missing and unrecognized VITAL_STATUS values are shown separately."
            )

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    col_s, col_i = st.columns([1.08, 1.0])
    with col_s:
        with st.container(border=True):
            if "TUMOR_STAGE" in df.columns and "TUMOR_STAGE_LABEL" in df.columns:
                stg_sum = compute_source_category_summary(df, "Tumour stage")
                stg_order = [
                    STAGE_LABELS[k] for k in sorted(STAGE_LABELS)
                ] + [FILTER_MISSING_LABEL]
                stg_sum["_order"] = stg_sum["Category"].map(
                    {label: index for index, label in enumerate(stg_order)}
                )
                stg_sum = stg_sum.sort_values(
                    ["_order", "Category"], na_position="last"
                )
                stage_n = count_unique_patients(df)
                fig_stg = go.Figure(
                    go.Bar(
                        x=stg_sum["Category"],
                        y=stg_sum["Unique Patients"],
                        marker_color=[
                            STAGE_COLORS.get(str(category), COLOR_UNKNOWN)
                            for category in stg_sum["Category"]
                        ],
                        text=[
                            f"{int(n):,}<br>({p:.1f}%)"
                            for n, p in zip(
                                stg_sum["Unique Patients"],
                                stg_sum["Share of Cohort (%)"],
                            )
                        ],
                        textposition="outside",
                        textfont={"size": 11, "color": COLOR_TEXT},
                        customdata=stg_sum["Share of Cohort (%)"],
                        hovertemplate=(
                            "<b>%{x}</b><br>Unique patients: %{y:,}"
                            "<br>Share of selected cohort: %{customdata:.1f}%"
                            f"<br>Selected cohort n={stage_n:,}<extra></extra>"
                        ),
                    )
                )
                max_sy = max(int(stg_sum["Unique Patients"].max()), 1)
                fig_stg.update_yaxes(range=[0, max_sy * 1.24])
                style_plotly_figure(
                    fig_stg,
                    title="Tumour Stage Distribution (Source Categories)",
                    xaxis_title="Recorded tumour stage",
                    yaxis_title="Unique patients (n)",
                    height=360,
                    show_legend=False,
                )
                st.plotly_chart(fig_stg, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    f"Denominator: {stage_n:,} selected unique patients. Missing and "
                    "unrecognized source values remain visible as separate categories."
                )
            else:
                st.info(
                    "Tumour-stage chart unavailable: the verified stage source/label "
                    "columns are not present."
                )

    with col_i:
        render_insights_box("Key Findings", compute_key_findings(df))
        render_caveat_box(
            "Sample distributions describe the historical METABRIC research cohort "
            "and must not be interpreted as national breast cancer incidence rates "
            "or individual prognostic predictions."
        )


def render_survival_tab(df: pd.DataFrame) -> None:
    """Render overall and stratified Kaplan–Meier analyses."""
    render_section_header(
        "Kaplan–Meier Survival Analysis",
        "Overall survival uses all-cause death as the event and living at last follow-up as censoring.",
    )
    st.info(
        "The verified cBioPortal metadata describes OS_MONTHS as overall survival in "
        "months since diagnosis and OS_STATUS as overall patient survival status. "
        "Source codes 1:DECEASED and 0:LIVING map to event and censoring, respectively; "
        "missing or unrecognized OS_STATUS is excluded, never treated as alive. "
        "VITAL_STATUS records a separate broad vital/death-cause category and is not "
        "used to define the OS event. Missing durations are not imputed; finite "
        "non-negative durations, including 0 months, are valid. Age strata use the "
        "validated groups: below 40, 40–49, 50–59, 60–69, 70–79, and 80 years or older. "
        "The optional RFS endpoint is recurrence-free survival, not overall survival."
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.35, 0.85, 0.9])
        with c1:
            outcome_options: Dict[str, Tuple[str, str, str]] = {}
            if {"OS_MONTHS_NUM", "OS_EVENT"}.issubset(df.columns):
                outcome_options["Overall Survival (OS)"] = (
                    "OS_MONTHS_NUM",
                    "OS_EVENT",
                    "Overall Survival",
                )
            if "RFS_MONTHS_NUM" in df.columns and "RFS_EVENT" in df.columns:
                outcome_options["Relapse-Free Survival (RFS)"] = (
                    "RFS_MONTHS_NUM",
                    "RFS_EVENT",
                    "Relapse-Free Survival",
                )
            if not outcome_options:
                st.warning(
                    "Survival analysis unavailable: no verified duration/event endpoint "
                    "columns are present."
                )
                return
            selected_outcome = st.selectbox(
                "Outcome endpoint",
                list(outcome_options.keys()),
                key="survival_outcome",
            )
        dur_col, evt_col, outcome_label = outcome_options[selected_outcome]

        strat_options: Dict[str, Optional[str]] = {
            "Overall (unstratified)": None,
            "Tumour Stage": "TUMOR_STAGE_LABEL",
            "Histologic Grade": "GRADE_LABEL",
            "Breast Surgery Type": "BREAST_SURGERY_LABEL",
            "Age Group": "AGE_GROUP",
            "Chemotherapy": "CHEMOTHERAPY_LABEL",
            "Hormone Therapy": "HORMONE_THERAPY_LABEL",
            "Radiotherapy": "RADIO_THERAPY_LABEL",
            "ER Status (sample)": "ER_STATUS",
            "PAM50 + Claudin-low Subtype": "CLAUDIN_SUBTYPE",
        }
        strat_options = {k: v for k, v in strat_options.items() if v is None or v in df.columns}
        with c2:
            strat_label = st.selectbox(
                "Stratify curves by",
                list(strat_options.keys()),
                index=0,
                key="survival_stratifier",
                help=(
                    f"Stratified groups with fewer than {MIN_KM_GROUP_N} valid "
                    "observations are not plotted."
                ),
            )
        with c3:
            show_ci = st.checkbox("Show 95% CI", value=True, key="survival_show_ci")
        with c4:
            strict_pos = st.checkbox(
                "Exclude 0-month",
                value=False,
                key="survival_exclude_zero",
                help="Zero-month durations are valid and included by default.",
            )

    group_col = strat_options[strat_label]
    nonnegative_survival, invalid_survival_n = get_survival_subset(
        df, dur_col, evt_col, strict_positive=False
    )
    valid_survival, _ = get_survival_subset(
        df, dur_col, evt_col, strict_positive=strict_pos
    )
    n_valid_survival = count_unique_patients(valid_survival)
    n_zero_excluded = len(nonnegative_survival) - n_valid_survival
    fig, sum_df, risk_df, lr_text, n_inc, _ = build_km_figure_and_tables(
        df,
        dur_col,
        evt_col,
        group_col,
        outcome_label,
        show_ci=show_ci,
        strict_positive=strict_pos,
    )

    if n_inc == 0:
        st.warning(
            "No patients are available for the selected survival curve. "
            "Broaden the filters or choose a different grouping."
        )
        st.caption(
            f"Valid non-negative duration/event records: {len(nonnegative_survival):,}. "
            f"Excluded for missing or invalid survival information: {invalid_survival_n:,}. "
            f"Zero-month records excluded by the optional control: {n_zero_excluded:,}. "
            f"Valid records not plotted because of missing stratifier values or "
            f"subgroup size below {MIN_KM_GROUP_N}: "
            f"{max(n_valid_survival - n_inc, 0):,}."
        )
        return

    with st.container(border=True):
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        st.caption(
            f"Records used in displayed curve(s): **{n_inc:,}** unique patients. "
            f"Valid non-negative duration/event records: {len(nonnegative_survival):,}. "
            f"Excluded for missing or invalid survival information: "
            f"{invalid_survival_n:,}. Zero-month records excluded by the optional "
            f"control: {n_zero_excluded:,}. "
            f"Valid records not plotted because of missing stratifier values or "
            f"subgroup size below {MIN_KM_GROUP_N}: "
            f"{max(n_valid_survival - n_inc, 0):,}."
        )
        if lr_text:
            st.info(lr_text)

    col_t1, col_t2 = st.columns([1.25, 1.0])
    with col_t1:
        st.markdown("**Survival Summary Table (Aggregate)**")
        st.dataframe(sum_df, width="stretch", hide_index=True)
    with col_t2:
        st.markdown("**Numbers at Risk (Patients Still Under Observation)**")
        st.dataframe(risk_df, width="stretch", hide_index=True)

    st.caption(
        f"Subgroup curves require at least {MIN_KM_GROUP_N} valid unique patients. "
        f"Counts and estimates in groups below {SMALL_CELL_SUPPRESS} are suppressed "
        "where applicable."
    )
    render_caveat_box(
        "These are observational associations. Differences between surgery groups may "
        "reflect underlying patient and tumour characteristics. The chart does not "
        "establish that one surgical procedure causes better survival. Overall survival "
        "is not the probability of surgical success; censored patients are not guaranteed "
        "to survive beyond follow-up. This dashboard does not estimate breast cancer-specific "
        "survival or make individual medical predictions. Log-rank tests are unadjusted "
        "and do not establish treatment effectiveness."
    )


def render_severity_tab(df: pd.DataFrame) -> None:
    """Tab 3: Patient age and tumour characteristics."""
    render_section_header(
        "Age at Diagnosis & Tumour Severity",
        "Distributions of age, tumour stage, histologic grade, tumour size, lymph-node "
        "involvement, and receptor profiles within the active filtered cohort.",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            ages = unique_patient_rows(df)["AGE_AT_DIAGNOSIS_NUM"].dropna()
            if not ages.empty:
                bin_width = 5.0
                bin_start = float(np.floor(ages.min() / bin_width) * bin_width)
                bin_end = float((np.floor(ages.max() / bin_width) + 1) * bin_width)
                age_edges = np.arange(
                    bin_start, bin_end + bin_width * 0.5, bin_width
                )
                age_bins = pd.cut(
                    ages,
                    bins=age_edges,
                    right=False,
                    include_lowest=True,
                )
                age_bin_counts = age_bins.value_counts(sort=False)
                age_bin_labels = [
                    f"{interval.left:g}–<{interval.right:g}"
                    for interval in age_bin_counts.index
                ]
                age_valid_n = len(ages)
                fig_hist = go.Figure(
                    go.Bar(
                        x=age_bin_labels,
                        y=age_bin_counts.to_numpy(),
                        marker_color=COLOR_PRIMARY,
                        marker_line_color=COLOR_CARD_BG,
                        marker_line_width=0.8,
                        customdata=(
                            100.0 * age_bin_counts.to_numpy() / age_valid_n
                        ),
                        hovertemplate=(
                            "<b>%{x} years</b><br>Unique patients: %{y:,}"
                            "<br>Share of patients with age recorded: %{customdata:.1f}%"
                            f"<br>Age recorded n={age_valid_n:,}<extra></extra>"
                        ),
                    )
                )
                style_plotly_figure(
                    fig_hist,
                    title=f"Age at Diagnosis: Patient Distribution (n={age_valid_n:,})",
                    xaxis_title="Age at diagnosis (5-year bins; years)",
                    yaxis_title="Unique patients (n)",
                    height=360,
                    show_legend=False,
                )
                st.plotly_chart(fig_hist, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    f"5-year bins. Missing age: {int(df['AGE_AT_DIAGNOSIS_NUM'].isna().sum()):,} "
                    "patients. This describes the METABRIC study cohort, not population "
                    "incidence rates."
                )
            else:
                st.info("No valid age records available in current selection.")

    with c2:
        with st.container(border=True):
            if (
                "TUMOR_STAGE" in df.columns
                and "TUMOR_STAGE_LABEL" in df.columns
                and "AGE_GROUP" in df.columns
                and df["AGE_GROUP"].notna().any()
            ):
                patients = unique_patient_rows(df)
                age_groups = patients["AGE_GROUP"].astype("object")
                stage_values = _filter_category_series(patients, "Tumour stage")
                age_valid_patients = patients.loc[age_groups.notna()]
                age_stage_counts = compute_grouped_status_counts(
                    age_valid_patients,
                    age_groups.loc[age_groups.notna()],
                    stage_values.loc[age_groups.notna()],
                    group_order=AGE_LABELS,
                )
                group_sizes = age_stage_counts.sum(axis=1)
                ct = age_stage_counts.div(
                    group_sizes.replace(0, np.nan), axis=0
                ).multiply(100.0)
                stage_cols = [
                    stage
                    for stage in (
                        [STAGE_LABELS[k] for k in sorted(STAGE_LABELS)]
                        + [FILTER_MISSING_LABEL]
                    )
                    if stage in ct.columns
                ]
                stage_cols.extend(
                    stage for stage in ct.columns if stage not in stage_cols
                )
                fig_st = go.Figure()
                for sc in stage_cols:
                    customdata = np.column_stack(
                        [
                            age_stage_counts[sc].to_numpy(),
                            group_sizes.to_numpy(),
                        ]
                    )
                    fig_st.add_trace(
                        go.Bar(
                            name=sc,
                            x=[
                                f"{age_group} (n={int(group_sizes[age_group]):,})"
                                for age_group in ct.index
                            ],
                            y=ct[sc],
                            marker_color=STAGE_COLORS.get(sc, COLOR_UNKNOWN),
                            customdata=customdata,
                            hovertemplate=(
                                f"<b>{sc}</b><br>%{{x}}"
                                "<br>Unique patients: %{customdata[0]:,}"
                                "<br>Age-group denominator: %{customdata[1]:,}"
                                "<br>Share within age group: %{y:.1f}%<extra></extra>"
                            ),
                        )
                    )
                fig_st.update_yaxes(range=[0, 102], ticksuffix="%")
                style_plotly_figure(
                    fig_st,
                    title="Tumour Stage Composition by Age Group (%)",
                    xaxis_title="Age group (years)",
                    yaxis_title="Share within age group (%)",
                    height=360,
                    barmode="stack",
                )
                st.plotly_chart(fig_st, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    "Missing/unrecognized stage categories are retained. The missing-age "
                    "group is excluded because age is the grouping variable; each "
                    "percentage uses the displayed age-group denominator."
                )
            else:
                st.info("Insufficient age/stage records to display stacked distribution.")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            sizes = unique_patient_rows(df)["TUMOR_SIZE_NUM"].dropna()
            if not sizes.empty:
                size_bin_width = 10.0
                size_bin_start = float(
                    np.floor(sizes.min() / size_bin_width) * size_bin_width
                )
                size_bin_end = float(
                    (np.floor(sizes.max() / size_bin_width) + 1) * size_bin_width
                )
                size_edges = np.arange(
                    size_bin_start,
                    size_bin_end + size_bin_width * 0.5,
                    size_bin_width,
                )
                size_bins = pd.cut(
                    sizes,
                    bins=size_edges,
                    right=False,
                    include_lowest=True,
                )
                size_bin_counts = size_bins.value_counts(sort=False)
                size_bin_labels = [
                    f"{interval.left:g}–<{interval.right:g}"
                    for interval in size_bin_counts.index
                ]
                size_valid_n = len(sizes)
                size_bin_share = (
                    100.0 * size_bin_counts.to_numpy() / size_valid_n
                )
                fig_sz = go.Figure(
                    go.Bar(
                        x=size_bin_labels,
                        y=size_bin_counts.to_numpy(),
                        marker_color=COLOR_SECONDARY,
                        marker_line_color=COLOR_CARD_BG,
                        marker_line_width=0.7,
                        customdata=size_bin_share,
                        hovertemplate=(
                            "<b>%{x} source values</b><br>Unique patients: %{y:,}"
                            "<br>Share of patients with size recorded: %{customdata:.1f}%"
                            f"<br>Valid size denominator n={size_valid_n:,}<extra></extra>"
                        ),
                    )
                )
                style_plotly_figure(
                    fig_sz,
                    title=f"Tumour Size Distribution (n={size_valid_n:,})",
                    xaxis_title=(
                        "Tumour size (10-unit bins; source unit not specified)"
                    ),
                    yaxis_title="Unique patients (n)",
                    height=355,
                    show_legend=False,
                )
                st.plotly_chart(fig_sz, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    f"The verified TUMOR_SIZE metadata describes tumour size but "
                    f"does not declare a measurement unit. Values remain in source units. "
                    f"10-source-unit bins; missing: "
                    f"{int(df['TUMOR_SIZE_NUM'].isna().sum()):,} patients."
                )
            else:
                st.info("No valid tumour size values in current selection.")

    with c4:
        with st.container(border=True):
            nodal = derive_nodal_group(df["LYMPH_NODES_POSITIVE_NUM"])
            n_sum_rows = []
            tot = count_unique_patients(df)
            for lbl in NODAL_LABELS:
                cnt = int((nodal == lbl).sum())
                n_sum_rows.append({"Group": lbl, "Patients": cnt, "Pct": 100.0 * cnt / tot if tot else 0.0})
            miss_ln = int(nodal.isna().sum())
            n_sum_rows.append({"Group": "Missing / Unavailable", "Patients": miss_ln, "Pct": 100.0 * miss_ln / tot if tot else 0.0})
            ndf = pd.DataFrame(n_sum_rows)
            node_colors = [COLOR_ALIVE, COLOR_SECONDARY, COLOR_PRIMARY, COLOR_DARK_ACCENT, COLOR_UNKNOWN]
            fig_ln = go.Figure(
                go.Bar(
                    x=ndf["Group"],
                    y=ndf["Patients"],
                    marker_color=node_colors,
                    text=[f"{int(n):,}<br>({p:.1f}%)" for n, p in zip(ndf["Patients"], ndf["Pct"])],
                    textposition="outside",
                    textfont={"size": 11, "color": COLOR_TEXT},
                    customdata=np.column_stack(
                        [ndf["Pct"], np.full(len(ndf), tot)]
                    ),
                    hovertemplate=(
                        "<b>%{x}</b><br>Unique patients: %{y:,}"
                        "<br>Share of selected cohort: %{customdata[0]:.1f}%"
                        "<br>Selected cohort denominator: %{customdata[1]:,}<extra></extra>"
                    ),
                )
            )
            fig_ln.update_yaxes(range=[0, max(int(ndf["Patients"].max()), 1) * 1.24])
            style_plotly_figure(
                fig_ln,
                title="Positive Lymph Node Burden",
                xaxis_title="Positive lymph nodes examined",
                yaxis_title="Unique patients (n)",
                height=355,
                show_legend=False,
            )
            st.plotly_chart(fig_ln, width="stretch", config=PLOTLY_CONFIG)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    c5, c6 = st.columns(2)
    with c5:
        with st.container(border=True):
            grd = compute_categorical_summary(df, "GRADE_LABEL", "Grade")
            g_order = [GRADE_LABELS[k] for k in sorted(GRADE_LABELS)] + ["Missing / Unavailable"]
            grd["Grade"] = pd.Categorical(grd["Grade"], categories=g_order, ordered=True)
            grd = grd.sort_values("Grade")
            fig_g = go.Figure(
                go.Bar(
                    x=grd["Grade"],
                    y=grd["Unique Patients"],
                    marker_color=[GRADE_COLORS.get(str(k), COLOR_UNKNOWN) for k in grd["Grade"]],
                    text=[f"{int(n):,}<br>({p:.1f}%)" for n, p in zip(grd["Unique Patients"], grd["Share of Cohort (%)"])],
                    textposition="outside",
                    textfont={"size": 11, "color": COLOR_TEXT},
                    customdata=np.column_stack(
                        [
                            grd["Share of Cohort (%)"],
                            np.full(len(grd), count_unique_patients(df)),
                        ]
                    ),
                    hovertemplate=(
                        "<b>%{x}</b><br>Unique patients: %{y:,}"
                        "<br>Share of selected cohort: %{customdata[0]:.1f}%"
                        "<br>Selected cohort denominator: %{customdata[1]:,}<extra></extra>"
                    ),
                )
            )
            fig_g.update_yaxes(range=[0, max(int(grd["Unique Patients"].max()), 1) * 1.24])
            style_plotly_figure(
                fig_g,
                title="Neoplasm Histologic Grade",
                xaxis_title="Recorded grade",
                yaxis_title="Unique patients (n)",
                height=340,
                show_legend=False,
            )
            st.plotly_chart(fig_g, width="stretch", config=PLOTLY_CONFIG)

    with c6:
        with st.container(border=True):
            rec_cols = [
                ("ER_STATUS", "ER Status"),
                ("PR_STATUS", "PR Status"),
                ("HER2_STATUS", "HER2 Status"),
            ]
            rec_rows = []
            tot = count_unique_patients(df)
            for col, lbl in rec_cols:
                if col not in df.columns:
                    continue
                for cat in ("Positive", "Negative"):
                    cnt = int((df[col] == cat).sum())
                    rec_rows.append({"Receptor": lbl, "Status": cat, "Patients": cnt, "Pct": 100.0 * cnt / tot if tot else 0.0})
                mcnt = int(df[col].isna().sum())
                rec_rows.append({"Receptor": lbl, "Status": "Missing / Unavailable", "Patients": mcnt, "Pct": 100.0 * mcnt / tot if tot else 0.0})
            rdf = pd.DataFrame(rec_rows)
            if not rdf.empty:
                fig_rec = go.Figure()
                for st_val, col_hex in [("Positive", COLOR_PRIMARY), ("Negative", COLOR_SECONDARY), ("Missing / Unavailable", COLOR_UNKNOWN)]:
                    sub_r = rdf[rdf["Status"] == st_val]
                    fig_rec.add_trace(
                        go.Bar(
                            name=st_val,
                            x=sub_r["Receptor"],
                            y=sub_r["Pct"],
                            marker_color=col_hex,
                            text=[f"{p:.1f}%" if p >= 6 else "" for p in sub_r["Pct"]],
                            textposition="inside",
                            textfont={"color": COLOR_CARD_BG if st_val != "Missing / Unavailable" else COLOR_TEXT, "size": 11},
                            customdata=np.column_stack(
                                [
                                    sub_r["Patients"],
                                    np.full(len(sub_r), tot),
                                ]
                            ),
                            hovertemplate=(
                                f"<b>%{{x}} — {st_val}</b>"
                                "<br>Unique patients: %{customdata[0]:,}"
                                "<br>Selected-cohort denominator: %{customdata[1]:,}"
                                "<br>Share of selected cohort: %{y:.1f}%<extra></extra>"
                            ),
                        )
                    )
                fig_rec.update_yaxes(range=[0, 102], ticksuffix="%")
                style_plotly_figure(
                    fig_rec,
                    title="Receptor Status Profile (Sample File)",
                    xaxis_title="Receptor assay",
                    yaxis_title="Share of filtered cohort (%)",
                    height=340,
                    barmode="stack",
                )
                st.plotly_chart(fig_rec, width="stretch", config=PLOTLY_CONFIG)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    render_section_header(
        "Survival and Tumour-Size Relationships",
        "Descriptive comparisons within the selected cohort; observed associations do not establish causation.",
    )
    rel_left, rel_right = st.columns(2)
    with rel_left:
        with st.container(border=True):
            required = {"TUMOR_STAGE", "TUMOR_STAGE_LABEL", "OS_STATUS"}
            if required.issubset(df.columns):
                patients = unique_patient_rows(df)
                stage_values = _filter_category_series(patients, "Tumour stage")
                os_status_values = _mapped_source_category_series(
                    patients, "OS_STATUS", OS_STATUS_DISPLAY_LABELS
                )
                stage_order = [
                    STAGE_LABELS[k] for k in sorted(STAGE_LABELS)
                ] + [FILTER_MISSING_LABEL]
                stage_counts = compute_grouped_status_counts(
                    patients,
                    stage_values,
                    os_status_values,
                    group_order=stage_order,
                )
                group_sizes = stage_counts.sum(axis=1)
                status_order = [
                    OS_STATUS_DISPLAY_LABELS["0:LIVING"],
                    OS_STATUS_DISPLAY_LABELS["1:DECEASED"],
                    FILTER_MISSING_LABEL,
                ]
                status_order.extend(
                    status for status in stage_counts.columns
                    if status not in status_order
                )
                status_order = [s for s in status_order if s in stage_counts.columns]
                stage_pct = stage_counts.div(
                    group_sizes.replace(0, np.nan), axis=0
                ).multiply(100.0)
                fig_stage_outcome = go.Figure()
                for status in status_order:
                    customdata = np.column_stack(
                        [
                            stage_counts[status].to_numpy(),
                            group_sizes.to_numpy(),
                        ]
                    )
                    fig_stage_outcome.add_trace(
                        go.Bar(
                            name=status,
                            x=[
                                f"{stage} (n={int(group_sizes[stage]):,})"
                                for stage in stage_counts.index
                            ],
                            y=stage_pct[status].fillna(0.0),
                            marker_color={
                                "Alive at last follow-up": COLOR_ALIVE,
                                "Recorded deceased": COLOR_DARK_ACCENT,
                                FILTER_MISSING_LABEL: COLOR_UNKNOWN,
                            }.get(status, COLOR_UNKNOWN),
                            customdata=customdata,
                            hovertemplate=(
                                f"<b>{status}</b><br>%{{x}}"
                                "<br>Unique patients: %{customdata[0]:,}"
                                "<br>Stage denominator: %{customdata[1]:,}"
                                "<br>Share within stage: %{y:.1f}%<extra></extra>"
                            ),
                        )
                    )
                fig_stage_outcome.update_yaxes(range=[0, 102], ticksuffix="%")
                style_plotly_figure(
                    fig_stage_outcome,
                    title="Recorded OS Status by Tumour Stage (%)",
                    xaxis_title="Recorded tumour stage (group n shown)",
                    yaxis_title="Share within stage (%)",
                    height=380,
                    barmode="stack",
                )
                st.plotly_chart(
                    fig_stage_outcome, width="stretch", config=PLOTLY_CONFIG
                )
                st.caption(
                    "Each stage bar includes all selected patients with that source "
                    "stage, including missing/unrecognized OS_STATUS; percentages "
                    "use the stage-group denominator."
                )
            else:
                st.info(
                    "Stage outcome chart unavailable: tumour-stage or OS_STATUS "
                    "source columns are not present."
                )

    with rel_right:
        with st.container(border=True):
            required = {"TUMOR_SIZE_NUM", "TUMOR_STAGE", "TUMOR_STAGE_LABEL"}
            if required.issubset(df.columns):
                patients = unique_patient_rows(df)
                stage_values = _filter_category_series(patients, "Tumour stage")
                valid_size = patients["TUMOR_SIZE_NUM"].notna()
                size_groups = stage_values.loc[valid_size]
                sizes = patients.loc[valid_size, "TUMOR_SIZE_NUM"]
                fig_size_stage = go.Figure()
                omitted_small_groups = 0
                for stage in size_groups.unique():
                    group_sizes = sizes.loc[size_groups == stage]
                    if len(group_sizes) < SMALL_CELL_SUPPRESS:
                        omitted_small_groups += 1
                        continue
                    q1 = float(group_sizes.quantile(0.25))
                    median = float(group_sizes.median())
                    q3 = float(group_sizes.quantile(0.75))
                    low = float(group_sizes.min())
                    high = float(group_sizes.max())
                    color = STAGE_COLORS.get(str(stage), COLOR_UNKNOWN)
                    fig_size_stage.add_trace(
                        go.Box(
                            name=f"{stage} (n={len(group_sizes):,})",
                            q1=[q1],
                            median=[median],
                            q3=[q3],
                            lowerfence=[low],
                            upperfence=[high],
                            marker_color=color,
                            line={"color": color, "width": 2},
                            fillcolor=hex_to_rgba(color, 0.22),
                            boxpoints=False,
                            hovertemplate=(
                                f"<b>{stage}</b><br>Patients: {len(group_sizes):,}"
                                f"<br>Min–max: {low:.1f}–{high:.1f}"
                                f"<br>Q1: {q1:.1f}<br>Median: {median:.1f}"
                                f"<br>Q3: {q3:.1f}<extra></extra>"
                            ),
                        )
                    )
                if fig_size_stage.data:
                    style_plotly_figure(
                        fig_size_stage,
                        title="Tumour Size by Stage (Summary Only)",
                        xaxis_title="Recorded tumour stage (group n shown)",
                        yaxis_title="Tumour size (source units; unit unspecified)",
                        height=380,
                        show_legend=False,
                    )
                    st.plotly_chart(
                        fig_size_stage, width="stretch", config=PLOTLY_CONFIG
                    )
                    st.caption(
                        f"Source metadata does not specify a tumour-size unit. "
                        f"Values are shown in source units; {int((~valid_size).sum()):,} "
                        f"patients have no valid size. Groups with n < "
                        f"{SMALL_CELL_SUPPRESS} are suppressed; {omitted_small_groups} "
                        "small groups omitted. Box summaries show min, Q1, median, Q3, max."
                    )
                else:
                    st.info(
                        "No stage group has at least five valid tumour-size records."
                    )
            else:
                st.info(
                    "Tumour-size relationship unavailable: cleaned size or stage "
                    "columns are not present."
                )


def render_treatment_tab(df: pd.DataFrame) -> None:
    """Tab 4: Surgery types, systemic/radiation therapies & confounding-by-indication."""
    render_section_header(
        "Treatment & Surgery Patterns",
        "Aggregate receipt of breast surgery and adjuvant therapies, alongside baseline "
        "tumour severity profiles illustrating why observational comparisons require caution.",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            if {"BREAST_SURGERY", "BREAST_SURGERY_LABEL"}.issubset(df.columns):
                surg_sum = compute_source_category_summary(
                    df, "Breast surgery type"
                )
                surgery_order = [
                    "Mastectomy",
                    "Breast Conserving",
                    FILTER_MISSING_LABEL,
                ]
                surg_sum["_order"] = surg_sum["Category"].map(
                    {label: index for index, label in enumerate(surgery_order)}
                )
                surg_sum = surg_sum.sort_values(
                    ["_order", "Category"], na_position="last"
                )
                surgery_n = count_unique_patients(df)
                fig_s = go.Figure(
                    go.Bar(
                        x=surg_sum["Category"],
                        y=surg_sum["Unique Patients"],
                        marker_color=[
                            SURGERY_COLORS.get(str(category), COLOR_UNKNOWN)
                            for category in surg_sum["Category"]
                        ],
                        text=[
                            f"{int(n):,}<br>({p:.1f}%)"
                            for n, p in zip(
                                surg_sum["Unique Patients"],
                                surg_sum["Share of Cohort (%)"],
                            )
                        ],
                        textposition="outside",
                        textfont={"size": 11.5, "color": COLOR_TEXT},
                        customdata=surg_sum["Share of Cohort (%)"],
                        hovertemplate=(
                            "<b>%{x}</b><br>Unique patients: %{y:,}"
                            "<br>Share of selected cohort: %{customdata:.1f}%"
                            f"<br>Selected cohort n={surgery_n:,}<extra></extra>"
                        ),
                    )
                )
                fig_s.update_yaxes(
                    range=[
                        0,
                        max(int(surg_sum["Unique Patients"].max()), 1) * 1.24,
                    ]
                )
                style_plotly_figure(
                    fig_s,
                    title="Breast Surgery Type",
                    xaxis_title="Recorded surgery category",
                    yaxis_title="Unique patients (n)",
                    height=360,
                    show_legend=False,
                )
                st.plotly_chart(fig_s, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    f"Percentages use all {surgery_n:,} unique patients in the selected "
                    "cohort; missing and unrecognized source categories are retained."
                )
            else:
                st.info(
                    "Surgery chart unavailable: breast-surgery source/label columns "
                    "are not present."
                )

    with c2:
        with st.container(border=True):
            tx_specs = [
                ("Chemotherapy status", "Chemotherapy"),
                ("Hormonal therapy status", "Hormone therapy"),
                ("Radiotherapy status", "Radiotherapy"),
            ]
            tx_patients = unique_patient_rows(df)
            tot = len(tx_patients)
            tx_rows = []
            tx_missing_summary = []
            unsupported_therapies = []
            for filter_name, therapy_label in tx_specs:
                source_col = COHORT_FILTER_SPECS[filter_name][0]
                display_col = COHORT_FILTER_SPECS[filter_name][1]
                if (
                    source_col not in tx_patients.columns
                    or display_col not in tx_patients.columns
                ):
                    unsupported_therapies.append(therapy_label)
                    continue
                statuses = _filter_category_series(tx_patients, filter_name)
                known_mask = statuses.isin(("Yes", "No"))
                known_n = int(known_mask.sum())
                missing_n = int(statuses.eq(FILTER_MISSING_LABEL).sum())
                unrecognized_n = int(statuses.str.startswith("Unrecognized:").sum())
                tx_missing_summary.append(
                    f"{therapy_label}: known n={known_n:,}, "
                    f"missing n={missing_n:,}, unrecognized n={unrecognized_n:,}"
                )
                if known_n == 0:
                    continue
                for status in ("Yes", "No"):
                    count = int(statuses.eq(status).sum())
                    tx_rows.append(
                        {
                            "Therapy": therapy_label,
                            "Status": status,
                            "Patients": count,
                            "Known denominator": known_n,
                            "Pct": 100.0 * count / known_n,
                        }
                    )
            tdf = pd.DataFrame(tx_rows)
            if not tdf.empty:
                fig_tx = go.Figure()
                for status in ("Yes", "No"):
                    sub_t = tdf[tdf["Status"] == status]
                    fig_tx.add_trace(
                        go.Bar(
                            name=status,
                            y=sub_t["Therapy"],
                            x=sub_t["Pct"],
                            orientation="h",
                            marker_color=BINARY_YES_NO_COLORS.get(
                                status, COLOR_UNKNOWN
                            ),
                            text=[
                                f"{p:.1f}%" if p >= 7 else ""
                                for p in sub_t["Pct"]
                            ],
                            textposition="inside",
                            textfont={
                                "color": (
                                    COLOR_TEXT
                                    if status == FILTER_MISSING_LABEL
                                    else COLOR_CARD_BG
                                ),
                                "size": 11,
                            },
                            customdata=np.column_stack(
                                [
                                    sub_t["Patients"],
                                    sub_t["Known denominator"],
                                ]
                            ),
                            hovertemplate=(
                                f"<b>%{{y}} — {status}</b>"
                                "<br>Unique patients: %{customdata[0]:,}"
                                "<br>Known-status denominator: %{customdata[1]:,}"
                                "<br>Share among known status: %{x:.1f}%<extra></extra>"
                            ),
                        )
                    )
                fig_tx.update_xaxes(range=[0, 102], ticksuffix="%")
                style_plotly_figure(
                    fig_tx,
                    title="Treatment Use Among Patients with Known Status (%)",
                    xaxis_title="Share among known treatment status (%)",
                    yaxis_title="Treatment type",
                    height=360,
                    barmode="stack",
                )
                st.plotly_chart(fig_tx, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    "Bars use the known Yes/No denominator for each therapy. "
                    + "; ".join(tx_missing_summary)
                    + f". Of {tot:,} selected patients, therapies may overlap; do not "
                    "sum the 'Yes' percentages across treatment types."
                    + (
                        " Unsupported because source columns are absent: "
                        + ", ".join(unsupported_therapies)
                        + "."
                        if unsupported_therapies
                        else ""
                    )
                )
            else:
                if unsupported_therapies and len(unsupported_therapies) == len(tx_specs):
                    st.info(
                        "Therapy charts unavailable: the therapy source/label columns "
                        "are not present."
                    )
                else:
                    st.info(
                        "No selected patients have a recognized Yes/No therapy status."
                    )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    c3, c4 = st.columns([1.05, 1.0])
    with c3:
        with st.container(border=True):
            # Treatment combinations among patients with all 3 therapies documented
            tx_complete = df.dropna(
                subset=["CHEMOTHERAPY_LABEL", "HORMONE_THERAPY_LABEL", "RADIO_THERAPY_LABEL"]
            ).copy()
            if not tx_complete.empty:
                def _combo_label(row: pd.Series) -> str:
                    parts = []
                    if row["CHEMOTHERAPY_LABEL"] == "Yes":
                        parts.append("Chemo")
                    if row["HORMONE_THERAPY_LABEL"] == "Yes":
                        parts.append("Hormone")
                    if row["RADIO_THERAPY_LABEL"] == "Yes":
                        parts.append("Radio")
                    return " + ".join(parts) if parts else "None of the 3 recorded"

                tx_complete["_COMBO"] = tx_complete.apply(_combo_label, axis=1)
                combo_counts = (
                    tx_complete.groupby("_COMBO")["PATIENT_ID"]
                    .nunique()
                    .sort_values(ascending=True)
                    .reset_index(name="Patients")
                )
                n_comp = count_unique_patients(tx_complete)
                combo_counts["Pct"] = 100.0 * combo_counts["Patients"] / n_comp
                fig_cb = go.Figure(
                    go.Bar(
                        y=combo_counts["_COMBO"],
                        x=combo_counts["Patients"],
                        orientation="h",
                        marker_color=COLOR_SECONDARY,
                        text=[f"{int(n):,} ({p:.1f}%)" for n, p in zip(combo_counts["Patients"], combo_counts["Pct"])],
                        textposition="outside",
                        textfont={"size": 10.8, "color": COLOR_TEXT},
                        customdata=np.column_stack(
                            [
                                combo_counts["Pct"],
                                np.full(len(combo_counts), n_comp),
                            ]
                        ),
                        hovertemplate=(
                            "<b>%{y}</b><br>Unique patients: %{x:,}"
                            "<br>Share of complete-case cohort: %{customdata[0]:.1f}%"
                            "<br>Complete-case denominator: %{customdata[1]:,}<extra></extra>"
                        ),
                    )
                )
                fig_cb.update_xaxes(range=[0, max(int(combo_counts["Patients"].max()), 1) * 1.32])
                style_plotly_figure(
                    fig_cb,
                    title=f"Adjuvant Therapy Combinations (n={n_comp:,} complete)",
                    xaxis_title="Unique patients (n)",
                    yaxis_title="Recorded therapy combination",
                    height=380,
                    show_legend=False,
                )
                st.plotly_chart(fig_cb, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    f"Excludes {count_unique_patients(df) - n_comp:,} patients with at least one missing therapy record."
                )
            else:
                st.info("No patients with all three adjuvant therapies recorded in current selection.")

    with c4:
        with st.container(border=True):
            cmp_choice = st.selectbox(
                "Compare baseline tumour stage across:",
                ["Breast Surgery Type", "Chemotherapy Receipt"],
                key="confounding_select",
            )
            cmp_col = "BREAST_SURGERY_LABEL" if cmp_choice == "Breast Surgery Type" else "CHEMOTHERAPY_LABEL"
            valid_cmp = df.dropna(subset=[cmp_col, "TUMOR_STAGE_LABEL"])
            if not valid_cmp.empty:
                cf_counts = pd.crosstab(
                    valid_cmp[cmp_col],
                    valid_cmp["TUMOR_STAGE_LABEL"].astype("object"),
                )
                cf_group_n = cf_counts.sum(axis=1)
                ct_cf = cf_counts.div(cf_group_n.replace(0, np.nan), axis=0).multiply(100.0)
                stage_cols = [s for s in [STAGE_LABELS[k] for k in sorted(STAGE_LABELS)] if s in ct_cf.columns]
                ct_cf = ct_cf.reindex(columns=stage_cols, fill_value=0.0)
                cf_counts = cf_counts.reindex(columns=stage_cols, fill_value=0)
                fig_cf = go.Figure()
                for sc in stage_cols:
                    customdata = np.column_stack(
                        [
                            cf_counts[sc].to_numpy(),
                            cf_group_n.reindex(ct_cf.index).to_numpy(),
                        ]
                    )
                    fig_cf.add_trace(
                        go.Bar(
                            name=sc,
                            x=ct_cf.index,
                            y=ct_cf[sc],
                            marker_color=STAGE_COLORS.get(sc, COLOR_UNKNOWN),
                            text=[f"{v:.1f}%" if v >= 8 else "" for v in ct_cf[sc]],
                            textposition="inside",
                            textfont={"size": 11, "color": COLOR_CARD_BG if sc != "Stage 0" else COLOR_TEXT},
                            customdata=customdata,
                            hovertemplate=(
                                f"<b>{sc}</b><br>%{{x}}"
                                "<br>Unique patients: %{customdata[0]:,}"
                                "<br>Documented group denominator: %{customdata[1]:,}"
                                "<br>Share within group: %{y:.1f}%<extra></extra>"
                            ),
                        )
                    )
                fig_cf.update_yaxes(range=[0, 102], ticksuffix="%")
                style_plotly_figure(
                    fig_cf,
                    title=f"Tumour Stage by {cmp_choice} (Confounding Check)",
                    xaxis_title=cmp_choice,
                    yaxis_title="Share within group (%)",
                    height=315,
                    barmode="stack",
                )
                st.plotly_chart(fig_cf, width="stretch", config=PLOTLY_CONFIG)
                st.caption(f"n={count_unique_patients(valid_cmp):,} patients with both {cmp_choice.lower()} and stage recorded.")
            else:
                st.info("Insufficient records with both treatment and stage documented.")

    render_caveat_box(
        "Confounding by indication: Clinicians assign mastectomy, chemotherapy, and other "
        "therapies based on tumour stage, grade, size, nodal status, and receptor biology. "
        "No postoperative complication or surgical-safety variables exist in METABRIC."
    )


def render_outcomes_tab(df: pd.DataFrame) -> None:
    """Tab 5: Vital status, broad cause of death, follow-up & subgroup outcomes."""
    render_section_header(
        "Follow-Up, Mortality & Subgroup Outcomes",
        "Recorded vital status separates alive at last follow-up, death attributed to disease, "
        "death attributed to other causes, and unknown/unavailable outcomes.",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            if "AGE_GROUP" in df.columns and "OS_STATUS" in df.columns:
                status_measure = st.radio(
                    "Comparison measure",
                    ["Proportion (%)", "Patient count"],
                    horizontal=True,
                    key="age_status_measure",
                )
                patients = unique_patient_rows(df)
                age_group_values = patients["AGE_GROUP"].astype("object").fillna(
                    FILTER_MISSING_LABEL
                )
                os_status_values = _mapped_source_category_series(
                    patients, "OS_STATUS", OS_STATUS_DISPLAY_LABELS
                )
                age_group_order = AGE_LABELS + [FILTER_MISSING_LABEL]
                status_counts = compute_grouped_status_counts(
                    patients,
                    age_group_values,
                    os_status_values,
                    group_order=age_group_order,
                )
                group_sizes = status_counts.sum(axis=1)
                status_order = [
                    OS_STATUS_DISPLAY_LABELS["0:LIVING"],
                    OS_STATUS_DISPLAY_LABELS["1:DECEASED"],
                    FILTER_MISSING_LABEL,
                ]
                status_order.extend(
                    status for status in status_counts.columns
                    if status not in status_order
                )
                status_order = [s for s in status_order if s in status_counts.columns]
                status_pct = status_counts.div(group_sizes.replace(0, np.nan), axis=0) * 100.0
                fig_va = go.Figure()
                for status in status_order:
                    customdata = np.column_stack(
                        [status_counts[status].to_numpy(), group_sizes.to_numpy()]
                    )
                    y_values = (
                        status_pct[status].fillna(0.0)
                        if status_measure == "Proportion (%)"
                        else status_counts[status]
                    )
                    fig_va.add_trace(
                        go.Bar(
                            name=status,
                            x=[
                                f"{group} (n={int(group_sizes[group]):,})"
                                for group in status_counts.index
                            ],
                            y=y_values,
                            marker_color={
                                "Alive at last follow-up": COLOR_ALIVE,
                                "Recorded deceased": COLOR_DARK_ACCENT,
                                FILTER_MISSING_LABEL: COLOR_UNKNOWN,
                            }.get(status, COLOR_UNKNOWN),
                            customdata=customdata,
                            hovertemplate=(
                                f"<b>{status}</b><br>%{{x}}"
                                "<br>Unique patients: %{customdata[0]:,}"
                                "<br>Age-group denominator: %{customdata[1]:,}"
                                + (
                                    "<br>Share within age group: %{y:.1f}%"
                                    if status_measure == "Proportion (%)"
                                    else ""
                                )
                                + "<extra></extra>"
                            ),
                        )
                    )
                if status_measure == "Proportion (%)":
                    fig_va.update_yaxes(range=[0, 102], ticksuffix="%")
                style_plotly_figure(
                    fig_va,
                    title=f"Recorded OS Status by Age Group ({status_measure})",
                    xaxis_title="Age at diagnosis (including missing age)",
                    yaxis_title=(
                        "Share within age group (%)"
                        if status_measure == "Proportion (%)"
                        else "Unique patients (n)"
                    ),
                    height=380,
                    barmode="stack",
                )
                st.plotly_chart(fig_va, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    "OS_STATUS distinguishes living and deceased; missing and "
                    "unrecognized values remain visible. Percentages use each age "
                    "group's full unique-patient denominator, including unknown status."
                )
            else:
                st.info(
                    "Age-group survival chart unavailable: AGE_GROUP or OS_STATUS "
                    "is not present."
                )

    with c2:
        with st.container(border=True):
            fu_df = df.loc[df["OS_MONTHS_NUM"].notna() & (df["OS_MONTHS_NUM"] > 0)].copy()
            if not fu_df.empty:
                fig_fu = go.Figure()
                for vo in (
                    "Alive at last follow-up",
                    "Death attributed to disease",
                    "Death attributed to other causes",
                ):
                    vals = fu_df.loc[fu_df["VITAL_STATUS_LABEL"] == vo, "OS_MONTHS_NUM"]
                    if len(vals) < SMALL_CELL_SUPPRESS:
                        continue
                    q1, med, q3 = float(vals.quantile(0.25)), float(vals.median()), float(vals.quantile(0.75))
                    lo, hi = float(vals.min()), float(vals.max())
                    # Use pre-aggregated box summary statistics (zero patient points exposed!)
                    fig_fu.add_trace(
                        go.Box(
                            name=f"{vo} (n={len(vals):,})",
                            q1=[q1],
                            median=[med],
                            q3=[q3],
                            lowerfence=[lo],
                            upperfence=[hi],
                            marker_color=VITAL_STATUS_COLORS[vo],
                            line={"color": VITAL_STATUS_COLORS[vo], "width": 2},
                            fillcolor=hex_to_rgba(VITAL_STATUS_COLORS[vo], 0.22),
                            boxpoints=False,
                            hovertemplate=(
                                f"<b>{vo}</b><br>"
                                f"n = {len(vals):,}<br>"
                                f"Min–Max: {lo:.1f}–{hi:.1f} mo<br>"
                                f"IQR: {q1:.1f}–{q3:.1f} mo<br>"
                                f"Median: {med:.1f} mo<extra></extra>"
                            ),
                        )
                    )
                if len(fig_fu.data) > 0:
                    style_plotly_figure(
                        fig_fu,
                        title="Recorded Follow-Up Duration by Vital Status",
                        xaxis_title="Recorded vital-status category",
                        yaxis_title="Overall survival duration (months)",
                        height=380,
                        show_legend=True,
                        legend_bottom=True,
                    )
                    st.plotly_chart(fig_fu, width="stretch", config=PLOTLY_CONFIG)
                    st.caption(
                        "Summary-only box plot (min, Q1, median, Q3, max). Individual patient "
                        "points are omitted. Categories with n < 5 are suppressed."
                    )
                else:
                    st.info("No vital-status groups meet minimum size (n ≥ 5) for distribution plot.")
            else:
                st.info("No positive OS follow-up durations in current selection.")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    if {"BREAST_SURGERY", "BREAST_SURGERY_LABEL", "VITAL_STATUS"}.issubset(df.columns):
        with st.container(border=True):
            patients = unique_patient_rows(df)
            surgery_values = _filter_category_series(
                patients, "Breast surgery type"
            )
            vital_status_values = _mapped_source_category_series(
                patients, "VITAL_STATUS", VITAL_STATUS_LABELS
            )
            surgery_order = [
                "Mastectomy",
                "Breast Conserving",
                FILTER_MISSING_LABEL,
            ]
            vital_counts = compute_grouped_status_counts(
                patients,
                surgery_values,
                vital_status_values,
                group_order=surgery_order,
            )
            surgery_group_sizes = vital_counts.sum(axis=1)
            vital_order = [
                VITAL_STATUS_LABELS["Living"],
                VITAL_STATUS_LABELS["Died of Disease"],
                VITAL_STATUS_LABELS["Died of Other Causes"],
                FILTER_MISSING_LABEL,
            ]
            vital_order.extend(
                status for status in vital_counts.columns
                if status not in vital_order
            )
            vital_order = [s for s in vital_order if s in vital_counts.columns]
            vital_percentages = vital_counts.div(
                surgery_group_sizes.replace(0, np.nan), axis=0
            ).multiply(100.0)
            fig_vital_surgery = go.Figure()
            for status in vital_order:
                cell_counts = vital_counts[status].to_numpy()
                customdata = np.column_stack(
                    [cell_counts, surgery_group_sizes.to_numpy()]
                )
                fig_vital_surgery.add_trace(
                    go.Bar(
                        name=status,
                        x=[
                            f"{surgery} (n={int(surgery_group_sizes[surgery]):,})"
                            for surgery in vital_counts.index
                        ],
                        y=vital_percentages[status].fillna(0.0),
                        marker_color=VITAL_STATUS_COLORS.get(status, COLOR_UNKNOWN),
                        customdata=customdata,
                        hovertemplate=(
                            f"<b>{status}</b><br>%{{x}}"
                            "<br>Unique patients: %{customdata[0]:,}"
                            "<br>Surgery-group denominator: %{customdata[1]:,}"
                            "<br>Share within surgery group: %{y:.1f}%<extra></extra>"
                        ),
                    )
                )
            fig_vital_surgery.update_yaxes(range=[0, 102], ticksuffix="%")
            style_plotly_figure(
                fig_vital_surgery,
                title="Recorded Vital Status by Breast Surgery Type (%)",
                xaxis_title="Recorded surgery type (group n shown)",
                yaxis_title="Share within surgery group (%)",
                height=390,
                barmode="stack",
            )
            st.plotly_chart(
                fig_vital_surgery, width="stretch", config=PLOTLY_CONFIG
            )
            st.caption(
                "Percentages use each surgery group's full unique-patient denominator, "
                "including missing/unrecognized vital status. This is not a postoperative "
                "complication rate and does not establish that one operation is safer."
            )
    else:
        st.info(
            "Vital-status-by-surgery chart unavailable: surgery or VITAL_STATUS "
            "source columns are not present."
        )

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    # Aggregate Subgroup Outcomes Table
    render_section_header(
        "Aggregate Subgroup Outcome Comparison",
        "Descriptive summaries only—no adjustment for confounders or competing risks.",
    )
    sg_map = {
        "Age Group": "AGE_GROUP",
        "Tumour Stage": "TUMOR_STAGE_LABEL",
        "Histologic Grade": "GRADE_LABEL",
        "Breast Surgery Type": "BREAST_SURGERY_LABEL",
        "Chemotherapy": "CHEMOTHERAPY_LABEL",
        "Hormone Therapy": "HORMONE_THERAPY_LABEL",
        "Radiotherapy": "RADIO_THERAPY_LABEL",
        "ER Status (sample)": "ER_STATUS",
        "PAM50 + Claudin-low Subtype": "CLAUDIN_SUBTYPE",
    }
    sg_map = {k: v for k, v in sg_map.items() if v in df.columns}
    sg_choice = st.selectbox("Group outcomes by:", list(sg_map.keys()), index=min(1, len(sg_map) - 1), key="sg_select")
    sg_df = compute_subgroup_outcomes_table(df, sg_map[sg_choice])
    st.dataframe(sg_df, width="stretch", hide_index=True)
    st.caption(
        f"\\* Caution: subgroup has n < {SMALL_CELL_CAUTION}. Rates/medians suppressed where n < {SMALL_CELL_SUPPRESS}. "
        "Note: 'Recorded Deceased (%)' uses OS-evaluable patients as its denominator, while "
        "'Disease-Attributed Death (%)' uses patients with non-missing VITAL_STATUS, so the two columns "
        "describe different populations; neither adjusts for competing non-cancer mortality."
    )


def render_data_quality_tab(result: PipelineResult, df_filtered: pd.DataFrame) -> None:
    """Tab 6: Complete Phase 3 data-quality audits, missingness charts & limitations."""
    render_section_header(
        "Data Quality, Source Verification & Methodology",
        "Live validation telemetry from the cBioPortal DataHub ingestion pipeline. "
        "All tables below remain strictly aggregate-only.",
    )
    render_phase8_reporting(result, df_filtered)

    sha_ok = (
        result.patient_report.matches_phase2_sha256
        and result.sample_report.matches_phase2_sha256
    )
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        render_kpi_card(
            "Source Patients",
            f"{result.join_report['unique_patients_after_merge']:,}",
            f"Filtered view: {count_unique_patients(df_filtered):,} patients",
            accent="primary",
        )
    with q2:
        render_kpi_card(
            "Duplicate IDs Post-Merge",
            f"{result.join_report['duplicated_patient_ids_after_merge']}",
            "Strict 1:1 left join verified",
            accent="teal",
        )
    with q3:
        warn_err = sum(
            i["Count"] for i in result.validation_issues if i["Severity"] in ("Warning", "Error")
        )
        render_kpi_card(
            "Warning / Error Flags",
            f"{warn_err}",
            f"{len(result.validation_issues)} audit entries logged",
            accent="secondary",
        )
    with q4:
        render_kpi_card(
            "SHA-256 Verification",
            "Matched" if sha_ok else "Updated",
            "Matches Phase 2 snapshot" if sha_ok else "Upstream file changed",
            accent="teal" if sha_ok else "dark",
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Missingness bar chart (source variables) & Cohort Missingness heatmap
    core_cols = [
        "AGE_AT_DIAGNOSIS",
        "OS_MONTHS",
        "OS_STATUS",
        "VITAL_STATUS",
        "RFS_MONTHS",
        "RFS_STATUS",
        "BREAST_SURGERY",
        "CHEMOTHERAPY",
        "HORMONE_THERAPY",
        "RADIO_THERAPY",
        "TUMOR_STAGE",
        "GRADE",
        "TUMOR_SIZE",
        "LYMPH_NODES_EXAMINED_POSITIVE",
        "ER_STATUS",
        "PR_STATUS",
        "HER2_STATUS",
    ]
    core_cols = [c for c in core_cols if c in result.df.columns]
    miss_core = compute_missingness_summary(
        result.df, columns=core_cols, source_map=result.column_source_map
    ).sort_values("Missing (%)", ascending=True)

    c1, c2 = st.columns([1.0, 1.15])
    with c1:
        with st.container(border=True):
            fig_m = go.Figure(
                go.Bar(
                    y=miss_core["Column"],
                    x=miss_core["Missing (%)"],
                    orientation="h",
                    marker_color=[
                        COLOR_PRIMARY if p >= 20 else (COLOR_SECONDARY if p >= 5 else COLOR_ALIVE)
                        for p in miss_core["Missing (%)"]
                    ],
                    text=[f"{p:.1f}% ({int(n):,})" for p, n in zip(miss_core["Missing (%)"], miss_core["Missing"])],
                    textposition="outside",
                    textfont={"size": 10.2, "color": COLOR_TEXT},
                    hovertemplate="<b>%{y}</b><br>Missing: %{x:.2f}%<extra></extra>",
                )
            )
            fig_m.update_xaxes(range=[0, max(float(miss_core["Missing (%)"].max()), 10.0) * 1.38], ticksuffix="%")
            style_plotly_figure(
                fig_m,
                title="Missing Values by Core Source Variable (Full Cohort)",
                xaxis_title="Missing (%)",
                yaxis_title="Clinical variable",
                height=440,
                show_legend=False,
            )
            st.plotly_chart(fig_m, width="stretch", config=PLOTLY_CONFIG)

    with c2:
        with st.container(border=True):
            cohort_miss_df = compute_cohort_missingness(result.df)
            if not cohort_miss_df.empty:
                miss_cols = [c for c in cohort_miss_df.columns if c not in ("Cohort", "Unique Patients")]
                pct_matrix = (
                    cohort_miss_df[miss_cols]
                    .div(cohort_miss_df["Unique Patients"].replace(0, np.nan), axis=0)
                    .multiply(100.0)
                    .round(1)
                )
                y_labels = [
                    f"Cohort {c} (n={int(n):,})"
                    for c, n in zip(cohort_miss_df["Cohort"], cohort_miss_df["Unique Patients"])
                ]
                short_x = [mc.replace(" Missing", "") for mc in miss_cols]
                fig_hm = go.Figure(
                    go.Heatmap(
                        z=pct_matrix.to_numpy(),
                        x=short_x,
                        y=y_labels,
                        colorscale=[[0.0, "#F3F1F5"], [0.5, "#C589A0"], [1.0, COLOR_DARK_ACCENT]],
                        zmin=0,
                        zmax=100,
                        text=[
                            ["" if np.isnan(v) else f"{v:.0f}%" for v in row]
                            for row in pct_matrix.to_numpy()
                        ],
                        texttemplate="%{text}",
                        textfont={"size": 10},
                        hovertemplate="<b>%{y}</b><br>%{x} missing: %{z:.1f}%<extra></extra>",
                        colorbar={"title": "% Miss", "thickness": 12},
                    )
                )
                style_plotly_figure(
                    fig_hm,
                    title="Structured Missingness by METABRIC Sub-Cohort",
                    xaxis_title="Clinical field",
                    yaxis_title="METABRIC cohort",
                    height=440,
                    show_legend=False,
                )
                st.plotly_chart(fig_hm, width="stretch", config=PLOTLY_CONFIG)
            else:
                st.info("Sub-cohort column unavailable.")

    # Analytical Limitations Grid (counts computed live from validated data)
    n_os_missing = int(
        (result.df["OS_MONTHS"].isna() & result.df["OS_STATUS"].isna()).sum()
    )
    n_stage_missing = (
        int(result.df["TUMOR_STAGE"].isna().sum())
        if "TUMOR_STAGE" in result.df.columns
        else 0
    )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    render_section_header("Documented Analytical Limitations")
    lim_items = [
        (
            "Observational, Not Causal",
            "Treatment and surgery comparisons reflect confounding by indication (more severe tumours "
            "receive more intensive therapy). Associations do not prove causation.",
        ),
        (
            "No Postoperative Complications",
            "METABRIC records no surgical morbidity, infection, bleeding, or readmission data. "
            "Survival status must never be equated with surgical safety.",
        ),
        (
            "Not Population Incidence Rates",
            "This is a hospital-based, female-only research cohort with no general-population denominator. "
            "Do not interpret age distributions as national incidence rates.",
        ),
        (
            "No Diagnosis Dates or Calendar Years",
            "No calendar-year fields exist in the source files; longitudinal trends over diagnosis eras "
            "cannot be assessed.",
        ),
        (
            "Non-Random Missingness",
            f"{n_os_missing:,} patients lack both OS_MONTHS and OS_STATUS (see the sub-cohort heatmap "
            f"for clustering), and {n_stage_missing:,} lack TUMOR_STAGE. Missing values are preserved "
            "as missing—never zero-filled or imputed.",
        ),
        (
            "All-Cause OS & Censoring",
            "OS_STATUS=1:DECEASED is an event regardless of cause; OS_STATUS=0:LIVING is censored at "
            "last follow-up. Censoring is not guaranteed long-term survival. No breast cancer-specific "
            "survival is estimated, and tail estimates become imprecise as numbers at risk fall.",
        ),
    ]
    row1 = st.columns(3)
    for col_el, (t, body) in zip(row1, lim_items[:3]):
        with col_el:
            st.markdown(
                f'<div class="btd-limitation-card"><h4>{html.escape(t)}</h4><p>{html.escape(body)}</p></div>',
                unsafe_allow_html=True,
            )
    row2 = st.columns(3)
    for col_el, (t, body) in zip(row2, lim_items[3:]):
        with col_el:
            st.markdown(
                f'<div class="btd-limitation-card"><h4>{html.escape(t)}</h4><p>{html.escape(body)}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Preserved Phase 3 audit tables inside tidy expanders
    with st.expander("Analysis-Specific Eligibility & Exclusions", expanded=True):
        st.dataframe(compute_analysis_eligibility(result.df), width="stretch", hide_index=True)

    with st.expander("Source Verification, SHA-256 & Join Integrity", expanded=False):
        src_df = pd.DataFrame(
            [
                {
                    "File": r.name,
                    "HTTP": r.status_code,
                    "Bytes": r.byte_size,
                    "Metadata Lines (#)": r.metadata_line_count,
                    "Rows": r.raw_row_count,
                    "Columns": r.raw_column_count,
                    "Missing PATIENT_ID": r.missing_patient_ids,
                    "Duplicate PATIENT_ID": r.duplicate_patient_ids,
                    "SHA-256 Matches Phase 2": r.matches_phase2_sha256,
                }
                for r in (result.patient_report, result.sample_report)
            ]
        )
        st.dataframe(src_df, width="stretch", hide_index=True)
        join_df = pd.DataFrame(
            [{"Metric": k.replace("_", " ").title(), "Value": str(v)} for k, v in result.join_report.items()]
        )
        st.dataframe(join_df, width="stretch", hide_index=True)
        for note in result.notes:
            st.caption(note)

    with st.expander("Validation Audit Log & ER Cross-File Concordance", expanded=False):
        if result.validation_issues:
            st.dataframe(pd.DataFrame(result.validation_issues), width="stretch", hide_index=True)
        else:
            st.caption("No validation issues were logged.")
        if result.er_discordance:
            st.caption(
                f"ER cross-file check (ER_IHC_CLEAN vs ER_STATUS): "
                f"{result.er_discordance['concordant']:,} concordant, "
                f"{result.er_discordance['discordant']:,} discordant out of "
                f"{result.er_discordance['both_recorded']:,} patients with both recorded."
            )

    with st.expander("Full Column Schema & Missingness Catalog (Raw + Derived)", expanded=False):
        st.dataframe(compute_column_catalog(result), width="stretch", hide_index=True)


def render_phase8_reporting(result: PipelineResult, df_filtered: pd.DataFrame) -> None:
    """Render compact aggregate quality, methodology, and downloadable summaries."""
    with st.expander("Data Quality & Validation", expanded=False):
        st.caption(
            "Counts are unique-patient counts unless explicitly identified as raw "
            "source input rows. Full/source and selected-cohort values use separate "
            "denominators; no patient-level rows or identifiers are shown."
        )
        st.dataframe(
            compute_data_quality_summary(result, df_filtered),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Methodology & Definitions", expanded=False):
        st.markdown(
            f"""
**1. Dataset source**  
METABRIC Breast Cancer Study, study identifier `brca_metabric`, from
[cBioPortal for Cancer Genomics]({SOURCE_STUDY_URL}) and its
[cBioPortal DataHub study directory]({SOURCE_REPO_URL}).
The patient and sample clinical files are retrieved from
[patient data]({PATIENT_DATA_URL}) and [sample data]({SAMPLE_DATA_URL}).

**2. Study population**  
The cBioPortal study metadata describes targeted sequencing of 2,509 primary
breast tumours and 548 matched normal samples. Dashboard calculations use the
verified, merged patient-level clinical cohort; the active sidebar filters
define the selected cohort.

**3–4. Unit of analysis and patient counts**  
One unique, non-missing `PATIENT_ID` is one patient. The sample clinical table
is joined to the patient table using a one-to-one patient-anchored left join.
Counts are unique patients, not sample rows. Patient identifiers and
patient-level records are not displayed or included in downloads.

**5–6. Cleaning and missing values**  
Documented null markers are normalized to missing values. Numeric fields are
converted without zero-filling; age is accepted only when `0 < age ≤ 120`,
tumour stage only as an integer from 0–4, and grade only as an integer from
1–3. Invalid numeric/category values are flagged and excluded from analyses
requiring those values. Missing values are never imputed and are not treated
as “No”; records are excluded only from analyses that require the missing
field.

**7. Age groups**  
The validated mutually exclusive bins are Below 40 (`0 ≤ age < 40`),
40–49, 50–59, 60–69, 70–79, and 80 and above. Valid ages must also meet the
cleaning rule above. Age distributions describe this study cohort, not
population incidence.

**8. Survival-status definitions**  
`OS_STATUS=1:DECEASED` is a recorded all-cause death event;
`OS_STATUS=0:LIVING` is censored at last follow-up. Missing or unrecognized
OS status is not treated as living. `VITAL_STATUS` is a separate field that
distinguishes living, disease-attributed death, and other-cause death when
recorded; it does not define the overall-survival event.

**9. Analytical denominators**  
Age-group shares use patients with valid age data. Treatment percentages use
patients with recognized status for that treatment. Recorded-death
percentages state whether their denominator is all patients in a group or
only patients with known `OS_STATUS`. The aggregate table reports both group
size and known-status denominator. Missing counts remain visible.

**10. Survival-analysis method**  
Overall survival is estimated using the Kaplan–Meier estimator from
`OS_MONTHS` (months since diagnosis) and the event mapping above. Durations
must be finite and non-negative; zero months are valid unless the optional
zero-month exclusion is selected. Median survival is reported only if the
estimated survival curve reaches 0.5; otherwise it is “Not reached.”

**11. Interpretation limits**  
These are aggregate observational data. Associations do not establish
causation or treatment effectiveness. Censoring does not guarantee future
survival; no breast-cancer-specific survival or individual prediction is
provided. The cohort has no general-population denominator and cannot
represent population-wide incidence.

**Original-study references**  
Curtis C, Shah SP, Chin SF, et al. “The genomic and transcriptomic
architecture of 2,000 breast tumours reveals novel subgroups.” *Nature*
486, 346–352 (2012). [doi:10.1038/nature10983](https://doi.org/10.1038/nature10983)  
Pereira B, Chin SF, Rueda OM, et al. “The somatic mutation profiles of
2,433 breast cancers refine their genomic and transcriptomic landscapes.”
*Nature Communications* 7, 11479 (2016).
[doi:10.1038/ncomms11479](https://doi.org/10.1038/ncomms11479)  
Rueda OM, Sammut SJ, Seoane JA, et al. “Dynamics of breast-cancer relapse
reveal late-recurring ER-positive genomic subgroups.” *Nature* 567, 399–404
(2019). [doi:10.1038/s41586-019-1007-8](https://doi.org/10.1038/s41586-019-1007-8)
"""
        )
        st.info(
            "This dashboard presents aggregate observational research data for "
            "educational analysis. It does not provide personalised medical advice, "
            "establish causation, or represent population-wide breast cancer incidence."
        )

    with st.expander("Aggregated Data Table & CSV Download", expanded=False):
        group_options = {
            label: column
            for label, column in AGGREGATE_GROUP_SPECS.items()
            if column in df_filtered.columns
        }
        if not group_options:
            st.info("No supported grouping variables are available in this dataset.")
            return

        group_label = st.selectbox(
            "Group summary by",
            options=list(group_options),
            key="aggregate_summary_groupby",
            help="The summary is recalculated from the currently filtered unique-patient cohort.",
        )
        aggregate = compute_aggregate_group_summary(
            df_filtered, group_options[group_label]
        )
        st.dataframe(aggregate, width="stretch", hide_index=True)
        st.caption(
            "The all-patient death percentage matches the stage-outcome chart "
            "denominator; the known-status percentage excludes missing OS_STATUS. "
            "Rates with fewer than five known outcomes are suppressed. Missing "
            "status, age, and grouping-field counts are shown separately."
        )
        st.download_button(
            "Download aggregate summary as CSV",
            data=aggregate.to_csv(index=False).encode("utf-8"),
            file_name="metabric_aggregate_summary.csv",
            mime="text/csv",
            key="download_aggregate_summary",
        )


# ---------------------------------------------------------------------------
# Main Application Shell
# ---------------------------------------------------------------------------


def render_header(
    n_filtered: int,
    n_total: int,
    active_labels: List[str],
    sha_ok: bool,
) -> None:
    """Render the branded header block and methodology status strip."""
    st.markdown(
        """
        <div class="btd-header">
            <div class="btd-eyebrow">Healthcare Data Analytics · Exploratory Research</div>
            <h1 class="btd-title">BEYOND THE DIAGNOSIS</h1>
            <div class="btd-subtitle">Breast Cancer Survival &amp; Treatment Analytics</div>
            <p class="btd-desc">
                An evidence-based clinical analytics dashboard examining aggregate relationships
                between patient age, tumour characteristics, treatment patterns, recorded follow-up,
                and survival outcomes in the publicly available, de-identified METABRIC research cohort.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filter_badge = (
        f"Filtered: {n_filtered:,} / {n_total:,} patients ({len(active_labels)} active filter"
        f"{'s' if len(active_labels) != 1 else ''})"
        if active_labels
        else f"Full Cohort: {n_total:,} unique patients"
    )
    sha_badge = "Source Checksum Verified" if sha_ok else "Live Source Validated"
    st.markdown(
        f"""
        <div class="btd-strip">
            <span class="btd-pill btd-pill-accent">{html.escape(filter_badge)}</span>
            <span class="btd-pill">Source: cBioPortal DataHub (METABRIC)</span>
            <span class="btd-pill">{html.escape(sha_badge)}</span>
            <span class="btd-pill btd-pill-muted">Aggregate-Only Display</span>
            <span class="btd-pill btd-pill-muted">Observational · Non-Causal</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render source attribution and educational disclaimer."""
    st.markdown(
        f"""
        <div class="btd-footer">
            <strong>Source Attribution:</strong> METABRIC Breast Cancer Study;
            <a href="{SOURCE_STUDY_URL}" target="_blank" rel="noopener noreferrer">cBioPortal for Cancer Genomics</a>
            and <a href="{SOURCE_REPO_URL}" target="_blank" rel="noopener noreferrer">cBioPortal DataHub (brca_metabric)</a>.
            Original-study references and DOI links are listed under Methodology &amp; Definitions.
            <br>
            <strong>Disclaimer:</strong> This dashboard presents aggregate observational research data for educational
            analysis. It does not provide personalised medical advice, establish causation, or represent population-wide
            breast cancer incidence.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Beyond the Diagnosis | Breast Cancer Survival & Treatment Analytics",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        with st.spinner("Retrieving and validating public METABRIC clinical data..."):
            result = load_pipeline()
    except DataLoadError as exc:
        st.markdown(
            """
            <div class="btd-header">
                <div class="btd-eyebrow">Healthcare Data Analytics</div>
                <h1 class="btd-title">BEYOND THE DIAGNOSIS</h1>
                <div class="btd-subtitle">Breast Cancer Survival &amp; Treatment Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(f"**Data Retrieval Error:** {exc}")
        st.info(
            "No artificial or fallback dataset was substituted. Verify internet connectivity "
            "and click below to retry."
        )
        if st.button("Retry Data Load"):
            st.cache_data.clear()
            st.rerun()
        st.stop()
    except DataValidationError as exc:
        st.error(f"**Data Validation Error:** {exc}")
        st.info(
            "The downloaded source failed schema or patient-level integrity checks. "
            "No artificial or fallback dataset was substituted."
        )
        st.stop()

    total_cohort = count_unique_patients(result.df)
    sha_ok = (
        result.patient_report.matches_phase2_sha256
        and result.sample_report.matches_phase2_sha256
    )

    df_filtered, active_labels = apply_sidebar_filters(result.df)
    n_filtered = count_unique_patients(df_filtered)

    render_header(n_filtered, total_cohort, active_labels, sha_ok)

    if active_labels:
        st.caption("Active filters: " + "  ·  ".join(active_labels))

    if n_filtered == 0:
        st.warning(
            "No unique patients match the selected filter combination. "
            "Broaden or clear one or more sidebar filters to view analytics."
        )
        render_kpi_section(df_filtered)
        render_insights_box("Key Findings", compute_key_findings(df_filtered))
        render_section_header("Data Quality & Methodology")
        render_phase8_reporting(result, df_filtered)
        render_footer()
        return

    if n_filtered < SMALL_CELL_CAUTION:
        st.warning(
            f"Small filtered cohort (n = {n_filtered}). Statistics are highly unstable; "
            f"rates and subgroup medians below n = {SMALL_CELL_SUPPRESS} are suppressed."
        )

    tab_cohort, tab_outcomes, tab_treatment, tab_quality = st.tabs(
        [
            "Who is represented?",
            "How do recorded outcomes vary?",
            "What treatment patterns appear?",
            "Data Quality & Methodology",
        ]
    )

    with tab_cohort:
        render_section_header(
            "Who is represented in the METABRIC study?",
            "Explore the selected cohort's age, tumour characteristics, and recorded status.",
        )
        render_overview_tab(df_filtered)
        render_severity_tab(df_filtered)

    with tab_outcomes:
        render_section_header(
            "How do recorded survival outcomes vary across patient groups?",
            "Compare Kaplan–Meier estimates and recorded outcomes descriptively; "
            "these observational comparisons do not establish causation.",
        )
        render_survival_tab(df_filtered)
        render_outcomes_tab(df_filtered)

    with tab_treatment:
        render_section_header(
            "What patterns appear in treatment and surgery data?",
            "Treatment categories may overlap; distributions are descriptive and "
            "do not establish treatment effectiveness.",
        )
        render_treatment_tab(df_filtered)

    with tab_quality:
        render_data_quality_tab(result, df_filtered)

    render_footer()


if __name__ == "__main__":
    main()
