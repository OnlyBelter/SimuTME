"""Run SimuTME datasets from YAML.

Relative paths inside the configuration resolve from the current working
directory.
"""

import argparse
import logging
import multiprocessing as mp
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


def _validate_email_settings(settings: Any) -> dict[str, Any]:
    """Validate and normalize SMTP settings from YAML or the environment."""
    if not isinstance(settings, dict):
        raise ValueError("Email configuration must contain a YAML mapping.")

    required = ("sender", "receiver", "password", "smtp_server")
    unknown = set(settings) - set(required) - {"smtp_port"}
    if unknown:
        raise ValueError("Email configuration contains unsupported fields.")
    for name in required:
        if not isinstance(settings.get(name), str) or not settings[name].strip():
            raise ValueError(
                f"Email configuration requires a nonempty '{name}' string."
            )

    port = settings.get("smtp_port", 465)
    if isinstance(port, bool) or not isinstance(port, (str, int)):
        raise ValueError(
            "Email configuration 'smtp_port' must be an integer from 1 to 65535."
        )
    try:
        port = int(port)
    except ValueError:
        raise ValueError(
            "Email configuration 'smtp_port' must be an integer from 1 to 65535."
        ) from None
    if not 1 <= port <= 65535:
        raise ValueError(
            "Email configuration 'smtp_port' must be an integer from 1 to 65535."
        )
    return {**settings, "smtp_port": port}


def load_email_settings(file_path: str | Path) -> dict[str, Any]:
    """Load and validate an explicit email configuration file."""
    import yaml

    path = Path(file_path).expanduser().resolve()
    try:
        with path.open(encoding="utf-8") as handle:
            settings = yaml.safe_load(handle)
    except OSError:
        raise ValueError(f"Cannot read email configuration file: {path}") from None
    except (UnicodeError, yaml.YAMLError):
        raise ValueError("Email configuration must be valid UTF-8 YAML.") from None
    return _validate_email_settings(settings)


def send_email_notification(
    *,
    subject: str,
    body: str,
    settings: dict[str, Any],
) -> None:
    """Send a completion email using SMTP over SSL."""
    message = MIMEMultipart()
    message["From"] = settings["sender"]
    message["To"] = settings["receiver"]
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain", "utf-8"))

    with smtplib.SMTP_SSL(settings["smtp_server"], settings["smtp_port"]) as server:
        server.login(settings["sender"], settings["password"])
        server.sendmail(
            settings["sender"],
            settings["receiver"],
            message.as_string(),
        )


def notify_completion(
    config_path: str | Path,
    email_settings: dict[str, Any] | None = None,
) -> None:
    """Send an optional completion email without changing simulation status."""
    if email_settings is None:
        environment_names = {
            "sender": "SIMUTME_EMAIL_SENDER",
            "receiver": "SIMUTME_EMAIL_RECEIVER",
            "password": "SIMUTME_EMAIL_PASSWORD",
            "smtp_server": "SIMUTME_SMTP_SERVER",
        }
        email_settings = {
            key: os.environ.get(name)
            for key, name in environment_names.items()
        }
        missing = [
            name for key, name in environment_names.items()
            if not email_settings[key]
        ]
        if missing:
            logger.warning(
                "Completion email skipped; missing environment variables: %s",
                ", ".join(missing),
            )
            return
        email_settings["smtp_port"] = os.environ.get(
            "SIMUTME_SMTP_PORT", "465"
        )

    try:
        settings = _validate_email_settings(email_settings)
        send_email_notification(
            subject="SimuTME simulation completed",
            body=(
                "Your SimuTME simulation completed successfully with "
                f"configuration file {config_path}."
            ),
            settings=settings,
        )
        logger.info("Completion email sent.")
    except Exception as exc:
        logger.warning(
            "SimuTME completed, but email notification failed (%s).",
            type(exc).__name__,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c", "--config", required=True, type=Path,
        help="YAML configuration file; all datasets run in their configured order.",
    )
    parser.add_argument(
        "--email-config",
        type=Path,
        help="Optional local email YAML file; overrides SIMUTME_* environment settings.",
    )
    args = parser.parse_args(argv)
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        parser.error(f"Configuration file does not exist or is not a file: {config_path}")

    email_settings = None
    if args.email_config is not None:
        try:
            email_settings = load_email_settings(args.email_config)
        except ValueError as exc:
            parser.error(str(exc))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler()],
    )

    # Parse CLI arguments before importing the scientific stack so --help
    # and invalid paths work even without the simulation dependencies.
    import yaml
    from simutme import SimuConfig, run_bulk_simulation
    from simutme.workflow import (
        _register_statistics_inputs,
        preflight_segment_cell_prop_priors,
    )

    with config_path.open(encoding="utf-8") as f:
        yaml_data = yaml.safe_load(f)
    if not isinstance(yaml_data, dict):
        parser.error("Configuration must contain a YAML mapping.")
    datasets_to_run = yaml_data.get("datasets", {})
    if not isinstance(datasets_to_run, dict) or not datasets_to_run:
        parser.error("Configuration must contain a nonempty 'datasets' mapping.")
    for dataset_name, params in datasets_to_run.items():
        if not isinstance(params, dict):
            parser.error(f"Dataset '{dataset_name}' must contain a parameter mapping.")

    config = SimuConfig.from_yaml(str(config_path))
    preflight_segment_cell_prop_priors(config, datasets_to_run)
    statistics_inputs = set()
    for name, params in datasets_to_run.items():
        if (str(params.get("dataset_type", "mixed")).lower() != "sct"
                and params.get("simu_mode", getattr(config, "simu_mode", "full_simulation"))
                == "simulation_for_stat"):
            _register_statistics_inputs(name, params, config)
            reference = params.get("sct_reference", {})
            if isinstance(reference, dict) and reference.get("source_type") == "generated_dataset":
                statistics_inputs.add(reference.get("dataset_name"))
            correlation = params.get(
                "gene_filtering_correlation_reference_dataset",
                getattr(config, "gene_filtering_correlation_reference_dataset", None),
            )
            if correlation:
                statistics_inputs.add(correlation)
    try:
        mp.set_start_method("spawn")
    except (RuntimeError, NotImplementedError):
        logger.warning("Could not set multiprocessing start method to spawn.")

    logger.info("Using configuration: %s", config_path)
    for dataset_name, params in datasets_to_run.items():
        if dataset_name in statistics_inputs:
            logger.info("Using existing input for statistics: %s", dataset_name)
            continue
        if (getattr(config, "simu_mode", "full_simulation") == "simulation_for_stat"
                and str(params.get("dataset_type", "mixed")).lower() == "sct"
                and "simu_mode" not in params):
            logger.info("Skipping SCT generation in statistics mode: %s", dataset_name)
            continue
        logger.info("Running dataset: %s", dataset_name)
        run_bulk_simulation(dataset_name, params, config)

    logger.info("All simulations completed.")
    notify_completion(config_path, email_settings=email_settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
