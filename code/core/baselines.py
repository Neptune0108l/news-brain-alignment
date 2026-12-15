"""Scientific functions extracted unchanged from the archived study code."""
import numpy as np

def profile_cosine_scores(history_embeddings, candidate_embeddings):
    h = np.asarray(history_embeddings, dtype=np.float64)
    c = np.asarray(candidate_embeddings, dtype=np.float64)
    if h.ndim != 2 or c.ndim != 2 or h.shape[0] == 0 or h.shape[1] != c.shape[1]:
        raise ValueError("History and candidate matrices must have the same feature dimension")
    hn, cn = np.linalg.norm(h, axis=1), np.linalg.norm(c, axis=1)
    if not np.isfinite(h).all() or not np.isfinite(c).all() or np.any(hn <= 0) or np.any(cn <= 0):
        raise ValueError("Zero or non-finite article embedding")
    profile = np.mean(h / hn[:, None], axis=0)
    norm = np.linalg.norm(profile)
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("Zero history profile; do not silently exclude the user")
    return np.clip((c / cn[:, None]) @ (profile / norm), -1, 1)
