"""
Config-driven ERA5 downloader for the multiscale probabilistic weather graph project.

This module replaces resolution-specific download scripts with one reusable
implementation controlled by YAML files.

Expected repository paths
-------------------------
src/meteomesh/preprocessing/download_era5.py
scripts/data/download_era5.py
configs/data/*.yaml

Example
-------
python scripts/data/download_era5.py --config configs/data/era5_global_1deg.yaml

Optional overrides
------------------
python scripts/data/download_era5.py \
  --config configs/data/era5_region_025deg.yaml \
  --years 2020:2025 \
  --months 10,11,12,1,2,3
"""

from __future__ import annotations

import argparse
import calendar
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "PyYAML is required. Install it with: pip install pyyaml"
    ) from exc

try:
    import cdsapi
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "cdsapi is required. Install it with: pip install 'cdsapi>=0.7.7'"
    ) from exc


LOGGER = logging.getLogger("meteomesh.download_era5")


COMPONENT_ORDER = ("surface", "precipitation", "pressure_levels")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")

    return cfg


def parse_years(value: Any) -> list[int]:
    """
    Parse years from config.

    Supported formats:
    - {start: 1980, end: 2025}
    - [1980, 1981, 1982]
    - "1980:2025"
    - "1980,1981,1982"
    """
    if isinstance(value, dict):
        start = int(value["start"])
        end = int(value["end"])
        if end < start:
            raise ValueError(f"Invalid year range: start={start}, end={end}")
        return list(range(start, end + 1))

    if isinstance(value, (list, tuple)):
        return [int(y) for y in value]

    if isinstance(value, str):
        value = value.strip()
        if ":" in value:
            start_s, end_s = value.split(":", maxsplit=1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid year range: {value}")
            return list(range(start, end + 1))
        return [int(y.strip()) for y in value.split(",") if y.strip()]

    raise TypeError(f"Unsupported years format: {value!r}")


def parse_months(value: Any | None) -> list[int]:
    """
    Parse months from config or CLI.

    Supported formats:
    - null / omitted -> 1..12
    - [1, 2, 3]
    - "1,2,3"
    - "10:3" for seasonal wrap-around: Oct, Nov, Dec, Jan, Feb, Mar
    """
    if value is None:
        months = list(range(1, 13))
    elif isinstance(value, (list, tuple)):
        months = [int(m) for m in value]
    elif isinstance(value, str):
        value = value.strip()
        if ":" in value:
            start_s, end_s = value.split(":", maxsplit=1)
            start, end = int(start_s), int(end_s)
            if not (1 <= start <= 12 and 1 <= end <= 12):
                raise ValueError(f"Invalid wrapped month range: {value}")
            if start <= end:
                months = list(range(start, end + 1))
            else:
                months = list(range(start, 13)) + list(range(1, end + 1))
        else:
            months = [int(m.strip()) for m in value.split(",") if m.strip()]
    else:
        raise TypeError(f"Unsupported months format: {value!r}")

    bad = [m for m in months if m < 1 or m > 12]
    if bad:
        raise ValueError(f"Months must be in 1..12. Invalid values: {bad}")

    # Preserve order but remove duplicates.
    seen: set[int] = set()
    out: list[int] = []
    for m in months:
        if m not in seen:
            out.append(m)
            seen.add(m)
    return out


def days_for_month(year: int, month: int) -> list[str]:
    """Return all days for a given year/month as zero-padded strings."""
    n_days = calendar.monthrange(year, month)[1]
    return [f"{d:02d}" for d in range(1, n_days + 1)]


def as_cds_value(value: Any, *, list_temporal_fields: bool = True) -> Any:
    """
    Convert values to a CDS-friendly request value.

    The modern CDS examples commonly use lists. This helper keeps temporal
    fields as lists by default while allowing scalar values for selected keys.
    """
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return value
    if list_temporal_fields:
        return [str(value)]
    return value


def build_base_request(
    cfg: dict[str, Any],
    *,
    year: int,
    month: int,
    days: list[str],
) -> dict[str, Any]:
    """Build the common ERA5 request body shared by all components."""
    request_cfg = cfg.get("cds", {}).get("request", {})
    list_values = bool(request_cfg.get("list_values", True))

    month_s = f"{month:02d}"
    times = cfg["time"]
    area = cfg["area"]
    grid = cfg["grid"]

    req: dict[str, Any] = {
        "product_type": as_cds_value(
            request_cfg.get("product_type", "reanalysis"),
            list_temporal_fields=list_values,
        ),
        "year": as_cds_value(str(year), list_temporal_fields=list_values),
        "month": as_cds_value(month_s, list_temporal_fields=list_values),
        "day": days,
        "time": times,
        "area": area,
        "grid": grid,
    }

    # New CDS API style: data_format/download_format.
    # Legacy style remains available by setting format_key: format in YAML.
    format_key = request_cfg.get("format_key", "data_format")
    format_value = request_cfg.get("format_value", "netcdf_legacy")
    if format_key:
        req[str(format_key)] = format_value

    download_format = request_cfg.get("download_format", "unarchived")
    if download_format and format_key != "format":
        req["download_format"] = download_format

    extra = request_cfg.get("extra", {})
    if extra:
        if not isinstance(extra, dict):
            raise TypeError("cds.request.extra must be a mapping")
        req.update(extra)

    return req


def build_component_request(
    cfg: dict[str, Any],
    component_name: str,
    component_cfg: dict[str, Any],
    *,
    year: int,
    month: int,
    days: list[str],
) -> dict[str, Any]:
    """Build a complete CDS request body for one data component."""
    req = build_base_request(cfg, year=year, month=month, days=days)

    variables = component_cfg.get("variables")
    if not variables:
        raise ValueError(f"Component '{component_name}' has no variables configured.")

    req["variable"] = variables

    if component_name == "pressure_levels":
        levels = component_cfg.get("levels")
        if not levels:
            raise ValueError("pressure_levels component requires 'levels'.")
        req["pressure_level"] = [str(x) for x in levels]

    component_extra = component_cfg.get("request_extra", {})
    if component_extra:
        if not isinstance(component_extra, dict):
            raise TypeError(f"{component_name}.request_extra must be a mapping")
        req.update(component_extra)

    return req


def output_path_for_component(
    cfg: dict[str, Any],
    component_cfg: dict[str, Any],
    *,
    year: int,
    month: int,
) -> Path:
    """Return output path for a given component/year/month."""
    output_root = Path(cfg["output_dir"])
    subdir = component_cfg["subdir"]
    template = component_cfg["filename_template"]
    filename = template.format(year=year, month=f"{month:02d}")
    return output_root / subdir / filename


def retrieve_with_retries(
    client: Any,
    dataset: str,
    request: dict[str, Any],
    target: Path,
    *,
    max_retries: int,
    retry_sleep_seconds: int,
) -> None:
    """Run cdsapi retrieve with a simple retry loop."""
    last_exc: BaseException | None = None

    for attempt in range(1, max_retries + 1):
        try:
            LOGGER.info("Requesting %s -> %s", dataset, target)
            client.retrieve(dataset, request, str(target))
            return
        except BaseException as exc:  # pragma: no cover - depends on CDS service
            last_exc = exc
            if attempt >= max_retries:
                break
            LOGGER.warning(
                "CDS request failed for %s on attempt %s/%s: %s. Retrying in %ss.",
                target,
                attempt,
                max_retries,
                exc,
                retry_sleep_seconds,
            )
            time.sleep(retry_sleep_seconds)

    raise RuntimeError(f"CDS request failed after {max_retries} attempts: {target}") from last_exc


def download_era5_from_config(
    cfg: dict[str, Any],
    *,
    dry_run: bool = False,
    overwrite: bool | None = None,
    years_override: str | None = None,
    months_override: str | None = None,
) -> None:
    """
    Download ERA5 files according to a YAML config.

    Parameters
    ----------
    cfg:
        Parsed YAML configuration.
    dry_run:
        Print planned requests without contacting CDS.
    overwrite:
        Override config overwrite flag. If None, use config value.
    years_override:
        Optional CLI override, e.g. "2020:2025".
    months_override:
        Optional CLI override, e.g. "10,11,12,1,2,3" or "10:3".
    """
    years = parse_years(years_override if years_override else cfg["years"])
    months = parse_months(months_override if months_override else cfg.get("months"))

    if overwrite is None:
        overwrite = bool(cfg.get("overwrite", False))

    components = cfg.get("components", {})
    if not isinstance(components, dict):
        raise TypeError("Config field 'components' must be a mapping.")

    client_kwargs = cfg.get("cds", {}).get("client_kwargs", {})
    client = None if dry_run else cdsapi.Client(**client_kwargs)

    LOGGER.info("Config: %s", cfg.get("name", "<unnamed>"))
    LOGGER.info("Output dir: %s", cfg["output_dir"])
    LOGGER.info("Years: %s..%s (%s years)", years[0], years[-1], len(years))
    LOGGER.info("Months: %s", ",".join(f"{m:02d}" for m in months))
    LOGGER.info("Overwrite: %s", overwrite)
    LOGGER.info("Dry run: %s", dry_run)

    max_retries = int(cfg.get("max_retries", 3))
    retry_sleep_seconds = int(cfg.get("retry_sleep_seconds", 30))

    for component_name in COMPONENT_ORDER:
        component_cfg = components.get(component_name)
        if not component_cfg:
            continue

        if not bool(component_cfg.get("enabled", True)):
            LOGGER.info("Skipping disabled component: %s", component_name)
            continue

        dataset = component_cfg["cds_dataset"]

        for year in years:
            for month in months:
                days = days_for_month(year, month)
                target = output_path_for_component(
                    cfg,
                    component_cfg,
                    year=year,
                    month=month,
                )
                target.parent.mkdir(parents=True, exist_ok=True)

                if target.exists() and not overwrite:
                    LOGGER.info("Skipping existing file: %s", target)
                    continue

                request = build_component_request(
                    cfg,
                    component_name,
                    component_cfg,
                    year=year,
                    month=month,
                    days=days,
                )

                if dry_run:
                    LOGGER.info("[DRY RUN] %s -> %s", dataset, target)
                    LOGGER.debug("[DRY RUN REQUEST] %s", request)
                    continue

                assert client is not None
                retrieve_with_retries(
                    client,
                    dataset,
                    request,
                    target,
                    max_retries=max_retries,
                    retry_sleep_seconds=retry_sleep_seconds,
                )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download ERA5 data using a YAML config."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help="Path to YAML config, e.g. configs/data/era5_global_1deg.yaml",
    )
    parser.add_argument(
        "--years",
        type=str,
        default=None,
        help='Override years. Examples: "2020:2025" or "2020,2021,2022".',
    )
    parser.add_argument(
        "--months",
        type=str,
        default=None,
        help='Override months. Examples: "1,2,3" or "10:3" for Oct-Mar.',
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned requests without contacting CDS.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    cfg = load_config(args.config)
    download_era5_from_config(
        cfg,
        dry_run=args.dry_run,
        overwrite=True if args.overwrite else None,
        years_override=args.years,
        months_override=args.months,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
