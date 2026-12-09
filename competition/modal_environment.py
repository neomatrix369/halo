"""Named resources for Halo competition launches on Modal."""

ENVIRONMENT = "white-circle-halo-hackathon"
VOLUME = "halo-runs"
HF_SECRET = "huggingface-secret"
TRACKING_SECRET = "halo-env"
HOPPER_IMAGE = (
    "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
)


def require_competition_environment(selected: str | None) -> None:
    """Keep the app, Volume, and Secrets in the same competition environment."""
    if selected != ENVIRONMENT:
        raise ValueError(f"Select the competition Modal environment with --env {ENVIRONMENT} (got {selected!r})")
