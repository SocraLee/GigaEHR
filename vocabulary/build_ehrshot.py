"""Athena downloads -> the EHRSHOT concept tables ehr_code_names, ehr_code_titles and ehr_rollup (parquet)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import polars as pl

ANCESTOR_DOMAINS = ["Drug", "Condition", "Measurement", "Observation", "Procedure", "Device"]
MAX_ANCESTORS = 4           # per code, nearest first
ICD = ["ICD9CM", "ICD10PCS"]


def _read(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)


def _concepts(path: Path) -> pl.DataFrame:
    """Columns concept_id, vocabulary_id, domain_id, code (<vocabulary>/<concept code>), name."""
    return _read(path).select(
        "concept_id", "vocabulary_id", "domain_id",
        code=pl.col("vocabulary_id") + "/" + pl.col("concept_code"), name="concept_name")


def names(main: Path) -> pl.DataFrame:
    """code, name; CPT4 codes have no name."""
    return (pl.concat([_concepts(main / "CONCEPT.csv"), _concepts(main / "CONCEPT_CPT4.csv")])
            .select("code", "name").unique("code", keep="first", maintain_order=True))


def titles(code_names: pl.DataFrame, icd: Path) -> pl.DataFrame:
    """code, name; the named codes of `code_names` and the ICD codes of the second download."""
    extra = _concepts(icd / "CONCEPT.csv").filter(pl.col("vocabulary_id").is_in(ICD))
    return (pl.concat([code_names.drop_nulls("name"), extra.select("code", "name")])
            .unique("code", keep="first", maintain_order=True))


def rollup(main: Path) -> pl.DataFrame:
    """code, ancestor_name, level (1 or 2)."""
    c = _concepts(main / "CONCEPT.csv")
    ancestors = c.filter(pl.col("domain_id").is_in(ANCESTOR_DOMAINS)).select("concept_id", ancestor_name="name")
    return (_read(main / "CONCEPT_ANCESTOR.csv").with_row_index("row")
            .with_columns(level=pl.col("min_levels_of_separation").cast(pl.Int64))
            .filter(pl.col("level").is_in([1, 2]))
            .join(c.select("concept_id", "code"), left_on="descendant_concept_id", right_on="concept_id")
            .join(ancestors, left_on="ancestor_concept_id", right_on="concept_id")
            .sort("row")
            .sort("code", "level")
            .group_by("code", maintain_order=True).head(MAX_ANCESTORS)
            .select("code", "ancestor_name", "level"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main", type=Path, required=True, help="folder of the main Athena download")
    ap.add_argument("--icd", type=Path, required=True, help="folder of the Athena download with ICD9CM and ICD10PCS")
    ap.add_argument("--out", type=Path,
                    default=Path(os.path.expanduser(os.environ.get("GIGAEHR_EHRSHOT_DIR", "data/ehrshot"))))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    code_names = names(args.main)
    for stem, table in (("ehr_code_names", code_names), ("ehr_code_titles", titles(code_names, args.icd)),
                        ("ehr_rollup", rollup(args.main))):
        table.write_parquet(args.out / f"{stem}.parquet")
        print(f"{stem}.parquet  {table.height:,} rows")


if __name__ == "__main__":
    main()
