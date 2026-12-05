"""Analysis: replays, failure taxonomy, probes, counterfactuals, sparse autoencoder."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from carom.analysis.errors import LOSS_CAUSES, classify_losses, death_heatmap
from carom.analysis.render import record_episode, render_frame, save_video

__all__ = [
    "LOSS_CAUSES", "classify_losses", "death_heatmap", "record_episode", "render_frame",
    "save_video",
]
