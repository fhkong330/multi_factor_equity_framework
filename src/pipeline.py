"""Lightweight orchestration using completed, independently runnable modules."""
from .config import CONFIG, ResearchConfig
from .data.bundle import load_data_bundle as load_data_bundle


def run_research(config: ResearchConfig = CONFIG, *, inspect=False):
    """Validate/load saved research only; never train, acquire or rebuild stages."""
    if config != CONFIG or config.allow_network:
        raise ValueError('Unified cached integration requires the frozen research configuration; no implicit reconfiguration.')
    from .integration.runner import execute
    return execute(inspect_only=inspect)

