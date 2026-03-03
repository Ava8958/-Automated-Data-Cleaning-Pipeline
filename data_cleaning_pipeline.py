"""
Automated Data Cleaning Pipeline
=================================
A comprehensive, modular data cleaning pipeline for employee/sales records.
Each cleaning function can be used independently or chained via the `run()` method.

Usage:
    python data_cleaning_pipeline.py
"""

import os
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from dateutil import parser as date_parser
from scipy import stats

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# City / state normalisation mappings
# ---------------------------------------------------------------------------

CITY_MAPPING: Dict[str, str] = {
    "new york": "New York",
    "n.y.": "New York",
    "ny": "New York",
    "los angeles": "Los Angeles",
    "l.a.": "Los Angeles",
    "chicago": "Chicago",
    "houston": "Houston",
    "san francisco": "San Francisco",
    "sf": "San Francisco",
    "s.f.": "San Francisco",
}

STATE_MAPPING: Dict[str, str] = {
    "ny": "NY",
    "ca": "CA",
    "il": "IL",
    "tx": "TX",
}

PLACEHOLDER_VALUES: List[str] = [
    "N/A", "n/a", "NA", "na",
    "none", "None", "NONE",
    "NULL", "null", "Null",
    "-", "--", "---",
    "?", "??",
    "999", "9999", "99999",
    "",
]


class DataCleaningPipeline:
    """End-to-end data cleaning pipeline with logging and quality reporting."""

    def __init__(self, verbose: bool = True) -> None:
        """
        Initialise the pipeline.

        Args:
            verbose: If True, print progress messages during cleaning.
        """
        self.verbose = verbose
        self._log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log_action(self, step: str, description: str, count: int = 0,
                    details: Optional[Dict[str, Any]] = None) -> None:
        """Record an action in the internal cleaning log.

        Args:
            step: Name of the cleaning step.
            description: Human-readable description of what was done.
            count: Number of values / rows affected.
            details: Optional extra information.
        """
        entry: Dict[str, Any] = {
            "step": step,
            "description": description,
            "affected_count": count,
        }
        if details:
            entry["details"] = details
        self._log.append(entry)
        if self.verbose:
            print(f"  [{step}] {description} (affected: {count})")

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load a CSV file and print initial diagnostics.

        Args:
            filepath: Path to the CSV file.

        Returns:
            A pandas DataFrame with the raw data.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        df: pd.DataFrame = pd.read_csv(filepath, dtype=str)

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"  Loaded dataset: {filepath}")
            print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")
            print(f"  Columns: {list(df.columns)}")
            print(f"{'='*60}\n")

        self._log_action("load_data", f"Loaded {filepath}", count=df.shape[0],
                         details={"rows": df.shape[0], "columns": df.shape[1]})
        return df

    # ------------------------------------------------------------------
    # Quality report
    # ------------------------------------------------------------------

    def generate_quality_report(self, df: pd.DataFrame,
                                stage: str = "before") -> Dict[str, Any]:
        """Generate a snapshot of data quality metrics.

        Args:
            df: DataFrame to assess.
            stage: Label for the snapshot ('before' or 'after').

        Returns:
            Dictionary with quality metrics.
        """
        total_cells: int = df.shape[0] * df.shape[1]
        missing_total: int = int(df.isna().sum().sum())
        missing_pct: float = round(missing_total / total_cells * 100, 2) if total_cells else 0.0
        duplicate_rows: int = int(df.duplicated().sum())

        # Per-column missing counts
        missing_per_col: Dict[str, int] = df.isna().sum().to_dict()

        # Data-type info
        dtype_info: Dict[str, str] = {col: str(dt) for col, dt in df.dtypes.items()}

        # Outlier counts (only for numeric columns)
        outlier_counts: Dict[str, int] = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_counts[col] = int(((df[col] < lower) | (df[col] > upper)).sum())

        report: Dict[str, Any] = {
            "stage": stage,
            "rows": df.shape[0],
            "columns": df.shape[1],
            "total_cells": total_cells,
            "missing_total": missing_total,
            "missing_pct": missing_pct,
            "missing_per_column": missing_per_col,
            "duplicate_rows": duplicate_rows,
            "dtypes": dtype_info,
            "outlier_counts": outlier_counts,
        }

        if self.verbose:
            print(f"\n--- Quality Report ({stage.upper()}) ---")
            print(f"  Rows: {report['rows']}  |  Columns: {report['columns']}")
            print(f"  Missing values: {missing_total} ({missing_pct}%)")
            print(f"  Duplicate rows: {duplicate_rows}")
            if outlier_counts:
                print(f"  Outliers: {outlier_counts}")
            print()

        return report

    # ------------------------------------------------------------------
    # 1. Detect and replace placeholder values
    # ------------------------------------------------------------------

    def detect_placeholders(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace common placeholder strings with np.nan.

        Handles values like 'N/A', 'none', 'NULL', '-', '?', '999', empty strings, etc.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with placeholders replaced by NaN.
        """
        df = df.copy()
        count = 0

        for col in df.columns:
            mask = df[col].apply(
                lambda x: (isinstance(x, str) and x.strip() in PLACEHOLDER_VALUES)
            )
            n = int(mask.sum())
            if n > 0:
                df.loc[mask, col] = np.nan
                count += n

        self._log_action("detect_placeholders",
                         "Replaced placeholder values with NaN", count)
        return df

    # ------------------------------------------------------------------
    # 2. Impute missing values
    # ------------------------------------------------------------------

    def impute_missing_values(self, df: pd.DataFrame,
                              numeric_cols: Optional[List[str]] = None,
                              categorical_cols: Optional[List[str]] = None,
                              date_cols: Optional[List[str]] = None) -> pd.DataFrame:
        """Impute missing values using strategy appropriate to column type.

        - Numeric columns → median imputation
        - Categorical columns → mode imputation
        - Date columns → forward fill

        Args:
            df: Input DataFrame.
            numeric_cols: Explicit list of numeric columns (auto-detected if None).
            categorical_cols: Explicit list of categorical columns (auto-detected if None).
            date_cols: Explicit list of date/datetime columns (auto-detected if None).

        Returns:
            DataFrame with missing values imputed.
        """
        df = df.copy()
        total_imputed = 0

        # Auto-detect column types if not supplied
        if numeric_cols is None:
            numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        if date_cols is None:
            date_cols = list(df.select_dtypes(include=["datetime", "datetime64"]).columns)
        if categorical_cols is None:
            categorical_cols = [
                c for c in df.columns
                if c not in numeric_cols and c not in date_cols
            ]

        # Numeric → median
        for col in numeric_cols:
            n_missing = int(df[col].isna().sum())
            if n_missing > 0:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                total_imputed += n_missing
                self._log_action(
                    "impute_missing",
                    f"Imputed {col} with median ({median_val})",
                    count=n_missing,
                )

        # Categorical → mode
        for col in categorical_cols:
            n_missing = int(df[col].isna().sum())
            if n_missing > 0:
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    mode_val = mode_val.iloc[0]
                    df[col] = df[col].fillna(mode_val)
                    total_imputed += n_missing
                    self._log_action(
                        "impute_missing",
                        f"Imputed {col} with mode ('{mode_val}')",
                        count=n_missing,
                    )

        # Date → forward fill
        for col in date_cols:
            n_missing = int(df[col].isna().sum())
            if n_missing > 0:
                df[col] = df[col].ffill()
                df[col] = df[col].bfill()  # fallback for leading NaNs
                total_imputed += n_missing
                self._log_action(
                    "impute_missing",
                    f"Forward-filled date column {col}",
                    count=n_missing,
                )

        self._log_action(
            "impute_missing_values",
            f"Total values imputed across all columns",
            count=total_imputed,
        )
        return df

    # ------------------------------------------------------------------
    # 3. Normalise text
    # ------------------------------------------------------------------

    def normalize_text(self, df: pd.DataFrame,
                       name_cols: Optional[List[str]] = None,
                       category_cols: Optional[List[str]] = None,
                       city_col: str = "city",
                       state_col: str = "state") -> pd.DataFrame:
        """Normalise text fields: strip whitespace, fix capitalisation, standardise names.

        Args:
            df: Input DataFrame.
            name_cols: Columns to convert to title case (e.g. first/last name).
            category_cols: Columns to convert to title case for categories.
            city_col: Name of the city column.
            state_col: Name of the state column.

        Returns:
            DataFrame with normalised text.
        """
        df = df.copy()
        count = 0

        if name_cols is None:
            name_cols = [c for c in ["first_name", "last_name"] if c in df.columns]
        if category_cols is None:
            category_cols = [c for c in ["department", "gender"] if c in df.columns]

        # Strip all string columns
        str_cols = df.select_dtypes(include=["object"]).columns
        for col in str_cols:
            original = df[col].copy()
            df[col] = df[col].astype(str).str.strip()
            changed = (original != df[col]).sum()
            count += int(changed) if not pd.isna(changed) else 0

        # Title-case name columns
        for col in name_cols:
            df[col] = df[col].str.title()

        # Title-case category columns
        for col in category_cols:
            df[col] = df[col].str.title()

        # Standardise city names
        if city_col in df.columns:
            df[city_col] = df[city_col].str.strip().str.lower().map(
                lambda x: CITY_MAPPING.get(x, x) if isinstance(x, str) else x
            )
            # Title-case any unmapped cities
            df[city_col] = df[city_col].str.title()

        # Standardise state abbreviations
        if state_col in df.columns:
            df[state_col] = df[state_col].str.strip().str.lower().map(
                lambda x: STATE_MAPPING.get(x, x.upper()) if isinstance(x, str) else x
            )

        self._log_action("normalize_text",
                         "Stripped whitespace, standardised capitalisation & names",
                         count=count)
        return df

    # ------------------------------------------------------------------
    # 4. Standardise dates
    # ------------------------------------------------------------------

    def standardize_dates(self, df: pd.DataFrame,
                          date_cols: Optional[List[str]] = None) -> pd.DataFrame:
        """Parse multiple date formats and convert to ISO 8601 (YYYY-MM-DD).

        Uses dateutil.parser for flexible parsing.

        Args:
            df: Input DataFrame.
            date_cols: Columns containing dates. Auto-detected if None
                       (looks for columns with 'date' in the name).

        Returns:
            DataFrame with standardised date columns.
        """
        df = df.copy()
        if date_cols is None:
            date_cols = [c for c in df.columns if "date" in c.lower()]

        for col in date_cols:
            converted = 0
            failed = 0

            def _parse(val: Any) -> Any:
                nonlocal converted, failed
                if pd.isna(val) or str(val).strip() == "":
                    return pd.NaT
                try:
                    parsed = date_parser.parse(str(val), dayfirst=False)
                    converted += 1
                    return parsed.strftime("%Y-%m-%d")
                except (ValueError, TypeError):
                    failed += 1
                    return pd.NaT

            df[col] = df[col].apply(_parse)

            self._log_action(
                "standardize_dates",
                f"Parsed '{col}': {converted} converted, {failed} failed",
                count=converted,
            )

        return df

    # ------------------------------------------------------------------
    # 5. Detect and handle outliers (IQR + Winsorisation)
    # ------------------------------------------------------------------

    def detect_and_handle_outliers(self, df: pd.DataFrame,
                                   numeric_cols: Optional[List[str]] = None,
                                   ) -> pd.DataFrame:
        """Detect outliers via IQR, flag them, then cap (Winsorise) at bounds.

        For each numeric column:
        - Creates ``{col}_outlier_flag`` (True / False)
        - Caps values at Q1 - 1.5*IQR (lower) and Q3 + 1.5*IQR (upper)

        Args:
            df: Input DataFrame.
            numeric_cols: Columns to check. Auto-detected if None.

        Returns:
            DataFrame with outlier flags and capped values.
        """
        df = df.copy()
        if numeric_cols is None:
            numeric_cols = list(df.select_dtypes(include=[np.number]).columns)

        total_outliers = 0

        for col in numeric_cols:
            q1: float = df[col].quantile(0.25)
            q3: float = df[col].quantile(0.75)
            iqr: float = q3 - q1
            lower_bound: float = q1 - 1.5 * iqr
            upper_bound: float = q3 + 1.5 * iqr

            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            n_outliers = int(outlier_mask.sum())
            total_outliers += n_outliers

            # Flag column
            df[f"{col}_outlier_flag"] = outlier_mask

            # Winsorise
            capped_low = int((df[col] < lower_bound).sum())
            capped_high = int((df[col] > upper_bound).sum())
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

            if n_outliers > 0:
                self._log_action(
                    "detect_and_handle_outliers",
                    f"Column '{col}': {n_outliers} outliers "
                    f"(capped low={capped_low}, high={capped_high}). "
                    f"Bounds [{lower_bound:.2f}, {upper_bound:.2f}]",
                    count=n_outliers,
                )

        self._log_action("detect_and_handle_outliers",
                         "Total outliers detected & capped", count=total_outliers)
        return df

    # ------------------------------------------------------------------
    # 6. Fix data types
    # ------------------------------------------------------------------

    def fix_data_types(self, df: pd.DataFrame,
                       dtype_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """Enforce correct dtypes per column, coercing errors gracefully.

        Args:
            df: Input DataFrame.
            dtype_map: Mapping of column name → target dtype string.
                       If None, uses sensible defaults for example dataset.

        Returns:
            DataFrame with corrected dtypes.
        """
        df = df.copy()

        if dtype_map is None:
            dtype_map = {}
            for col in df.columns:
                if col.endswith("_outlier_flag"):
                    dtype_map[col] = "bool"
                elif col in ("employee_id",):
                    dtype_map[col] = "int"
                elif col in ("age", "salary", "years_experience"):
                    dtype_map[col] = "float"
                elif col in ("performance_score",):
                    dtype_map[col] = "float"
                elif "date" in col.lower():
                    dtype_map[col] = "datetime"

        converted = 0
        for col, target in dtype_map.items():
            if col not in df.columns:
                continue
            try:
                if target in ("int", "int64"):
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
                elif target in ("float", "float64"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                elif target == "datetime":
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                elif target == "bool":
                    df[col] = df[col].astype(bool)
                elif target == "str":
                    df[col] = df[col].astype(str)
                converted += 1
            except Exception as exc:
                if self.verbose:
                    print(f"  [fix_data_types] Warning: could not convert {col} → {target}: {exc}")

        self._log_action("fix_data_types",
                         f"Converted {converted} columns to target dtypes",
                         count=converted)
        return df

    # ------------------------------------------------------------------
    # 7. Remove duplicates
    # ------------------------------------------------------------------

    def remove_duplicates(self, df: pd.DataFrame,
                          subset: Optional[List[str]] = None) -> pd.DataFrame:
        """Drop duplicate rows and log how many were removed.

        Args:
            df: Input DataFrame.
            subset: Columns to consider for identifying duplicates.
                    If None, uses all columns except outlier flags.

        Returns:
            De-duplicated DataFrame.
        """
        df = df.copy()
        if subset is None:
            subset = [c for c in df.columns if not c.endswith("_outlier_flag")]

        before = len(df)
        df.drop_duplicates(subset=subset, keep="first", inplace=True)
        removed = before - len(df)

        self._log_action("remove_duplicates",
                         f"Removed {removed} duplicate rows", count=removed)
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # 8. Validate business-rule ranges
    # ------------------------------------------------------------------

    def validate_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check and enforce business rules (e.g., age 18-100, salary > 0).

        Values outside valid ranges are set to NaN so they can be re-imputed.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with invalid values set to NaN.
        """
        df = df.copy()
        total_invalid = 0

        # Age: 18 – 100
        if "age" in df.columns:
            invalid = (df["age"] < 18) | (df["age"] > 100)
            n = int(invalid.sum())
            if n:
                df.loc[invalid, "age"] = np.nan
                total_invalid += n
                self._log_action("validate_ranges",
                                 f"Age: {n} values outside [18, 100] set to NaN",
                                 count=n)

        # Salary: > 0
        if "salary" in df.columns:
            invalid = df["salary"] <= 0
            n = int(invalid.sum())
            if n:
                df.loc[invalid, "salary"] = np.nan
                total_invalid += n
                self._log_action("validate_ranges",
                                 f"Salary: {n} values ≤ 0 set to NaN",
                                 count=n)

        # Performance score: 0 – 5
        if "performance_score" in df.columns:
            invalid = (df["performance_score"] < 0) | (df["performance_score"] > 5)
            n = int(invalid.sum())
            if n:
                df.loc[invalid, "performance_score"] = np.nan
                total_invalid += n
                self._log_action("validate_ranges",
                                 f"Performance score: {n} values outside [0, 5] set to NaN",
                                 count=n)

        # Years experience: 0 – 50
        if "years_experience" in df.columns:
            invalid = (df["years_experience"] < 0) | (df["years_experience"] > 50)
            n = int(invalid.sum())
            if n:
                df.loc[invalid, "years_experience"] = np.nan
                total_invalid += n
                self._log_action("validate_ranges",
                                 f"Years experience: {n} values outside [0, 50] set to NaN",
                                 count=n)

        self._log_action("validate_ranges",
                         f"Total invalid values found", count=total_invalid)
        return df

    # ------------------------------------------------------------------
    # 9. Cleaning log
    # ------------------------------------------------------------------

    def generate_cleaning_log(self) -> List[Dict[str, Any]]:
        """Return the structured list of all actions taken during cleaning.

        Returns:
            List of dictionaries, each describing one cleaning action.
        """
        return self._log.copy()

    # ------------------------------------------------------------------
    # Master run method
    # ------------------------------------------------------------------

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Execute the full cleaning pipeline in the correct order.

        Steps:
        1. Detect and replace placeholder values
        2. Normalise text fields
        3. Standardise date formats
        4. Fix data types (coerce to numeric / datetime)
        5. Detect & handle outliers (IQR-based flagging + Winsorisation)
        6. Validate business-rule ranges
        7. Impute remaining missing values
        8. Remove duplicate rows

        Args:
            df: Raw input DataFrame.

        Returns:
            Cleaned DataFrame.
        """
        if self.verbose:
            print("\n" + "=" * 60)
            print("  STARTING DATA CLEANING PIPELINE")
            print("=" * 60)

        # Step 1
        if self.verbose:
            print("\n>> Step 1: Detecting placeholder values …")
        df = self.detect_placeholders(df)

        # Step 2
        if self.verbose:
            print("\n>> Step 2: Normalising text fields …")
        df = self.normalize_text(df)

        # Step 3
        if self.verbose:
            print("\n>> Step 3: Standardising date formats …")
        df = self.standardize_dates(df)

        # Step 4
        if self.verbose:
            print("\n>> Step 4: Fixing data types …")
        df = self.fix_data_types(df)

        # Step 5
        if self.verbose:
            print("\n>> Step 5: Detecting & handling outliers …")
        df = self.detect_and_handle_outliers(df)

        # Step 6
        if self.verbose:
            print("\n>> Step 6: Validating business-rule ranges …")
        df = self.validate_ranges(df)

        # Step 7
        if self.verbose:
            print("\n>> Step 7: Imputing missing values …")
        df = self.impute_missing_values(df)

        # Step 8
        if self.verbose:
            print("\n>> Step 8: Removing duplicates …")
        df = self.remove_duplicates(df)

        if self.verbose:
            print("\n" + "=" * 60)
            print("  PIPELINE COMPLETE")
            print("=" * 60 + "\n")

        return df


# -----------------------------------------------------------------------
# Standalone execution
# -----------------------------------------------------------------------

def main() -> None:
    """Run the full pipeline on raw_dataset.csv and print a summary."""
    pipeline = DataCleaningPipeline(verbose=True)

    # Load
    raw_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_dataset.csv")
    df_raw = pipeline.load_data(raw_path)

    # Before report
    report_before = pipeline.generate_quality_report(df_raw, stage="before")

    # Clean
    df_cleaned = pipeline.run(df_raw)

    # After report
    report_after = pipeline.generate_quality_report(df_cleaned, stage="after")

    # Comparison
    print("\n" + "=" * 60)
    print("  BEFORE vs AFTER COMPARISON")
    print("=" * 60)
    comparison = pd.DataFrame({
        "Metric": [
            "Rows", "Columns", "Missing Values",
            "Missing %", "Duplicate Rows",
        ],
        "Before": [
            report_before["rows"], report_before["columns"],
            report_before["missing_total"], report_before["missing_pct"],
            report_before["duplicate_rows"],
        ],
        "After": [
            report_after["rows"], report_after["columns"],
            report_after["missing_total"], report_after["missing_pct"],
            report_after["duplicate_rows"],
        ],
    })
    print(comparison.to_string(index=False))

    # Cleaning log summary
    log = pipeline.generate_cleaning_log()
    print(f"\n  Total cleaning actions logged: {len(log)}")
    for entry in log:
        print(f"    • [{entry['step']}] {entry['description']} — affected: {entry['affected_count']}")

    # Save cleaned data
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cleaned_dataset.csv")
    df_cleaned.to_csv(out_path, index=False)
    print(f"\n  Cleaned dataset saved to: {out_path}\n")


if __name__ == "__main__":
    main()
