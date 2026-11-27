import logging

_is_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    global _is_configured

    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%H:%M:%S',
        handlers=[logging.StreamHandler()],
        force=True,
    )

    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)

    _is_configured = True


def get_logger(name: str | None = None) -> logging.Logger:
    if not _is_configured:
        configure_logging()
    
    return logging.getLogger(name)
