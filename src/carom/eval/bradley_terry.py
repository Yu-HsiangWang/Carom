"""Bradley-Terry ratings on the Elo scale, with bootstrap confidence intervals.

The Bradley-Terry model gives each player a strength pi_i > 0 and says that player i beats
player j with probability pi_i / (pi_i + pi_j). On the Elo scale a rating is 400 * log10(pi),
so a 400-point gap means 10:1 odds. ``eval/tournament.py`` rates every tournament entry this way.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import numpy as np

_ELO = 400.0 / math.log(10.0)  # Elo points per unit of ln(pi): 400 * log10(pi) = _ELO * ln(pi)


def fit_bradley_terry(
    wins: np.ndarray,
    draws: np.ndarray,
    anchor: int,
    prior_games: float = 1.0,
    iters: int = 5000,
    tol: float = 1e-10,
) -> np.ndarray:
    """Maximum-likelihood Elo ratings [K] with ``anchor`` at 0 (MM algorithm, Hunter 2004).

    Args:
        wins: [K, K] matrix, ``wins[i, j]`` = games i won against j.
        draws: Symmetric [K, K] matrix of draws; a draw counts as half a win for each side.
        anchor: Index of the player rated 0.
        prior_games: Virtual draws of every player against a fixed 0-Elo player; they keep the
            ratings finite for undefeated or winless players.
        iters, tol: Stop after ``iters`` updates or once no log-strength moves by ``tol``.
    """
    w = np.asarray(wins, dtype=float) + 0.5 * np.asarray(draws, dtype=float)  # draw = 1/2 win
    np.fill_diagonal(w, 0.0)
    n = w + w.T  # n[i, j]: games between i and j
    k = len(w)
    pi = np.ones(k)  # strengths, all equal to start
    for _ in range(iters):
        # MM update: pi_i <- W_i / sum_j n_ij / (pi_i + pi_j), where W_i = i's total wins.
        # The prior adds prior_games draws against a player with pi = 1 (0 Elo): half a win
        # each in the numerator and a prior_games / (pi_i + 1) term in the denominator.
        denom = (n / (pi[:, None] + pi[None, :])).sum(1) + prior_games / (pi + 1.0)
        new = (w.sum(1) + 0.5 * prior_games) / denom
        converged = np.max(np.abs(np.log(new) - np.log(pi))) < tol
        pi = new
        if converged:
            break
    elo = _ELO * np.log(pi)
    return elo - elo[anchor]  # shift so that the anchor player is at 0


def bootstrap_elo(
    wins: np.ndarray,
    draws: np.ndarray,
    games: np.ndarray,
    anchor: int,
    n_boot: int = 200,
    seed: int = 0,
    prior_games: float = 1.0,
) -> np.ndarray:
    """95% bootstrap confidence intervals ``[K, 2]`` (lower, upper) for ``fit_bradley_terry``.

    Each bootstrap sample resamples every pair's games with replacement, that is a multinomial
    draw of (i wins, draws, j wins) with the observed frequencies. The ratings are refitted on
    each sample, and the 2.5th and 97.5th percentiles over the samples bound the interval.
    ``games`` [K, K] counts the games of each pair; pairs that never played are skipped.
    """
    rng = np.random.default_rng(seed)
    k = len(wins)
    samples = np.zeros((n_boot, k))
    # every pair (i, j) with i < j that played at least one game
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            if games[i, j] > 0:
                pairs.append((i, j))
    for b in range(n_boot):
        # 1. redraw each pair's g games from its observed (win, draw, loss) frequencies
        boot_wins = np.zeros((k, k))
        boot_draws = np.zeros((k, k))
        for i, j in pairs:
            g = int(games[i, j])
            p = np.array([wins[i, j], draws[i, j], wins[j, i]], dtype=float) / g
            wins_i, n_draws, wins_j = rng.multinomial(g, p / p.sum())
            boot_wins[i, j], boot_wins[j, i] = wins_i, wins_j
            boot_draws[i, j] = boot_draws[j, i] = n_draws
        # 2. refit the ratings on the resampled results
        samples[b] = fit_bradley_terry(boot_wins, boot_draws, anchor, prior_games)
    # 3. percentile interval over the bootstrap samples
    return np.stack([np.percentile(samples, 2.5, axis=0),
                     np.percentile(samples, 97.5, axis=0)], axis=1)
