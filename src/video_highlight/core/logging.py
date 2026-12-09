import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure console logging without suppressing library errors."""
    logging.basicConfig(level=level, format="%(asctime)s %(name)s %(levelname)s %(message)s")
