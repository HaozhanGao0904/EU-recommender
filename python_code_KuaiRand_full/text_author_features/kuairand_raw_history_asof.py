"""As-of computation of the raw-history features for (user, request time tau, candidate video) triples, for OPE contexts.

Same definitions as build_raw_history_predictor_inputs.py (training/validation inputs):
  only events (raw-log rows) whose request time is strictly earlier than tau; rates shrunk to the SAME global rates as training
  (inputs manifest); video/author statistics over all users; user statistics over the user's own events; missing keys = no history.
Events = rows of the raw standard logs 4/08-4/21 and 4/22-5/08 and of the random log 4/22-5/08.

Stores (all sorted by a composite int64 key, cumulative sums with a leading zero row; sums over a key and t < tau come from two
searchsorted calls):
  VideoStore : key = (candidate index << 42) | time_ms, columns [1, comp, short, long_view, like, follow, comment, forward, hate, profile]
  AuthorStore: key = (candidate-author index << 42) | time_ms, columns [1, comp, like, follow]
  UserStores : per key type, key = ((user * KMAX + key value) << 32) | (time_ms - T0)
               author index [1, comp, like, follow]; level-2 [1, comp, like]; level-3, music index, duration bucket [1, comp]
  Taste      : key = (user << 32) | (time_ms - T0); cumulative count of completed plays with text and cumulative sum of their
               text vectors (float64)
"""
from __future__ import annotations

import numpy as np

T0 = 1649289600000          # 2022-04-07 00:00:00 UTC, below every event time
KMAX = 65536          # (user * KMAX + key) << 32 stays below 2**63 for user < 27,500
OUTCOMES = ["comp", "short", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "is_profile_enter"]
DUR_EDGES = np.array([7_000, 15_000, 30_000, 60_000, 120_000])
KV, KU = 20.0, 5.0
PC = [f"text_pc_{k:02d}" for k in range(32)]
VID = [f"vid_{o}_rate" for o in OUTCOMES] + ["vid_n_log1p"]
AUTH = ["auth_comp_rate", "auth_is_like_rate", "auth_is_follow_rate", "auth_n_log1p"]
UA = ["ua_n_log1p", "ua_comp_rate", "ua_like_log1p", "ua_follow_any"]
UC2 = ["uc2_n_log1p", "uc2_comp_rate", "uc2_like_rate"]
UOTHER = [f"{g}_{s}" for g in ["uc3", "umus", "udur"] for s in ["n_log1p", "comp_rate"]]
HIST = ["taste_cos", "taste_n_log1p"] + VID + AUTH + UA + UC2 + UOTHER
NEW = PC + ["has_text"] + HIST


def _cum(cols) -> np.ndarray:
    """Return the cumulative sums of the given columns as an int64 array with a leading row of zeros."""
    m = np.column_stack([np.asarray(c, np.int64) for c in cols])
    out = np.zeros((len(m) + 1, m.shape[1]), np.int64); np.cumsum(m, axis=0, out=out[1:]); return out


class KeyStore:
    """Sorted composite keys + cumulative sums; sums(qkey_hi, qkey_lo) = rows with key in [lo, hi)."""

    def __init__(self, key: np.ndarray, cols: list):
        """Sort the rows by `key` (stably) and store cumulative sums of `cols` in that order."""
        o = np.argsort(key, kind="stable"); self.key = key[o]; self.cum = _cum([np.asarray(c)[o] for c in cols])

    def sums(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Return the column sums over keys in [lo, hi) for each pair of bounds (vectorized)."""
        a = np.searchsorted(self.key, lo, side="left"); b = np.searchsorted(self.key, hi, side="left")
        return self.cum[b] - self.cum[a]

    def to_npz(self, path, **extra):
        """Save the keys and cumulative sums (plus any extra arrays) to an .npz file."""
        np.savez(path, key=self.key, cum=self.cum, **extra)

    @classmethod
    def from_npz(cls, z):
        """Rebuild a KeyStore from arrays loaded from an .npz file."""
        s = cls.__new__(cls); s.key = z["key"]; s.cum = z["cum"]; return s


class Universe:
    """Candidate videos (sorted ids) and their keys; vectors from text table v3."""

    def __init__(self, video_id, author, cat2, cat3, music, dbin, has_text, pca):
        """Store the metadata of the candidate videos (sorted by video id) and index their distinct authors and music ids.
        """
        self.video_id = np.asarray(video_id, np.int64); assert np.all(np.diff(self.video_id) > 0)
        self.author, self.cat2, self.cat3, self.music, self.dbin = (np.asarray(x) for x in (author, cat2, cat3, music, dbin))
        self.has_text = np.asarray(has_text, np.int8); self.pca = np.asarray(pca, np.float32)
        self.authors = np.unique(self.author[self.author > 0]); self.musics = np.unique(self.music[self.music > 0])
        assert len(self.authors) < KMAX and len(self.musics) < KMAX
        self.aidx = np.where(self.author > 0, np.searchsorted(self.authors, self.author), -1)
        self.midx = np.where(self.music > 0, np.searchsorted(self.musics, self.music), -1)

    @classmethod
    def from_meta(cls, video_id, meta_dir, text_ids, text_has, text_pca):
        """Build the universe for `video_id` from the memory-mapped video metadata and the video-text table."""
        v = np.asarray(video_id, np.int64)
        def mm(name):
            """Load one metadata array for the candidate videos."""
            return np.asarray(np.load(meta_dir / f"{name}.npy", mmap_mode="r")[v])
        j = np.searchsorted(text_ids, v); assert np.array_equal(text_ids[j], v), "candidate missing from the text table"
        return cls(v, mm("author_id").astype(np.int64), mm("cat_level2_id").astype(np.int32), mm("cat_level3_id").astype(np.int32),
                   mm("music_id").astype(np.int64), np.searchsorted(DUR_EDGES, mm("video_duration_ms"), side="right").astype(np.int8),
                   text_has[j], text_pca[j].astype(np.float32))

    def save(self, path):
        """Save the universe's arrays to an .npz file."""
        np.savez(path, video_id=self.video_id, author=self.author, cat2=self.cat2, cat3=self.cat3, music=self.music, dbin=self.dbin,
                 has_text=self.has_text, pca=self.pca)

    @classmethod
    def load(cls, path):
        """Load a universe saved with save()."""
        z = np.load(path); return cls(z["video_id"], z["author"], z["cat2"], z["cat3"], z["music"], z["dbin"], z["has_text"], z["pca"])


def event_keys(uni: Universe, video, author, music):
    """Map event rows to candidate index / candidate-author index / candidate-music index (-1 when not in the universe)."""
    j = np.minimum(np.searchsorted(uni.video_id, video), len(uni.video_id) - 1); vidx = np.where(uni.video_id[j] == video, j, -1)
    a = np.minimum(np.searchsorted(uni.authors, author), max(len(uni.authors) - 1, 0)); aidx = np.where((author > 0) & (uni.authors[a] == author), a, -1)
    m = np.minimum(np.searchsorted(uni.musics, music), max(len(uni.musics) - 1, 0)); midx = np.where((music > 0) & (uni.musics[m] == music), m, -1)
    return vidx.astype(np.int32), aidx.astype(np.int32), midx.astype(np.int32)


def video_store(vidx, t, ev: dict) -> KeyStore:
    """Build a KeyStore over (candidate video, time) of exposure counts and outcome counts, for video-level history."""
    k = vidx >= 0
    return KeyStore((vidx[k].astype(np.int64) << 42) | t[k], [np.ones(k.sum(), np.int8)] + [ev[o][k] for o in OUTCOMES])


def author_store(aidx, t, ev: dict) -> KeyStore:
    """Build a KeyStore over (candidate author, time) of exposure, completion, like and follow counts."""
    k = aidx >= 0
    return KeyStore((aidx[k].astype(np.int64) << 42) | t[k], [np.ones(k.sum(), np.int8), ev["comp"][k], ev["is_like"][k], ev["is_follow"][k]])


class UserStores:
    """From the user events of a set of users: user, t, aidx, cat2, cat3, midx, dbin, comp, is_like, is_follow, has_text, pca rows."""

    def __init__(self, user, t, aidx, cat2, cat3, midx, dbin, comp, like, follow, has_text, E):
        """Build one KeyStore per entity type keyed by (user, entity, time), and cumulative sums of the text vectors of the
        user's completed videos keyed by (user, time).
        """
        u = np.asarray(user, np.int64); tr = np.asarray(t, np.int64) - T0; assert tr.min() >= 0 and tr.max() < 2 ** 32
        assert u.min() >= 0 and u.max() < 27500, "user id outside the composite-key range"
        one = np.ones(len(u), np.int8); self.s = {}
        for name, key, cols in [("author", aidx, [one, comp, like, follow]), ("cat2", cat2, [one, comp, like]), ("cat3", cat3, [one, comp]),
                                ("music", midx, [one, comp]), ("dbin", dbin, [one, comp])]:
            key = np.asarray(key, np.int64); k = key >= 0; assert key.max() < KMAX
            self.s[name] = KeyStore((((u[k] * KMAX) + key[k]) << 32) | tr[k], [np.asarray(c)[k] for c in cols])
        c = ((np.asarray(comp) == 1) & (np.asarray(has_text) == 1))
        o = np.argsort((u << 32) | tr, kind="stable"); self.tkey = ((u << 32) | tr)[o]; cc = c[o].astype(np.float64)
        self.tcnt = np.zeros(len(u) + 1); np.cumsum(cc, out=self.tcnt[1:])
        self.tsum = np.zeros((len(u) + 1, 32)); np.cumsum(np.asarray(E, np.float64)[o] * cc[:, None], axis=0, out=self.tsum[1:])

    def query(self, name, users, keys, taus):
        """users, keys, taus: same shape; keys < 0 = missing."""
        u = np.asarray(users, np.int64); key = np.maximum(np.asarray(keys, np.int64), 0); base = ((u * KMAX) + key) << 32
        return self.s[name].sums(base, base | (np.asarray(taus, np.int64) - T0))

    def taste(self, users, taus):
        """Return, for each (user, tau), the number of completed videos with text before tau and the sum of their text vectors.
        """
        u = np.asarray(users, np.int64); a = np.searchsorted(self.tkey, u << 32); b = np.searchsorted(self.tkey, (u << 32) | (np.asarray(taus, np.int64) - T0))
        return self.tcnt[b] - self.tcnt[a], self.tsum[b] - self.tsum[a]


def features(uni: Universe, vs: KeyStore, as_: KeyStore, us: UserStores, g: dict, users, taus, cand=None) -> dict:
    """Features for contexts (users[b], taus[b]) x candidates cand[b, :] (indices into the universe; default all, in universe order).
    Returns name -> float32 array of shape (B, C)."""
    users = np.asarray(users, np.int64); taus = np.asarray(taus, np.int64); B = len(users)
    cand = np.broadcast_to(np.arange(len(uni.video_id)), (B, len(uni.video_id))) if cand is None else np.asarray(cand)
    U = np.broadcast_to(users[:, None], cand.shape); TAU = np.broadcast_to(taus[:, None], cand.shape)
    def rate(s, n, k, gr):
        """Smoothed rate (s + k * gr) / (n + k): s events in n trials, shrunk toward the global rate gr with strength k.
        """
        return ((s + k * gr) / (n + k)).astype(np.float32)
    F = {}
    vlo = cand.astype(np.int64) << 42; S = vs.sums(vlo.ravel(), (vlo | TAU).ravel()).reshape(*cand.shape, -1).astype(np.float64)
    for i, o in enumerate(OUTCOMES):
        F[f"vid_{o}_rate"] = rate(S[..., i + 1], S[..., 0], KV, g[o])
    F["vid_n_log1p"] = np.log1p(S[..., 0]).astype(np.float32)
    ai = uni.aidx[cand]; okA = ai >= 0; alo = np.maximum(ai, 0).astype(np.int64) << 42
    S = as_.sums(alo.ravel(), (alo | TAU).ravel()).reshape(*cand.shape, -1).astype(np.float64)
    F["auth_comp_rate"] = np.where(okA, rate(S[..., 1], S[..., 0], KV, g["comp"]), g["comp"]).astype(np.float32)
    F["auth_is_like_rate"] = np.where(okA, rate(S[..., 2], S[..., 0], KV, g["is_like"]), g["is_like"]).astype(np.float32)
    F["auth_is_follow_rate"] = np.where(okA, rate(S[..., 3], S[..., 0], KV, g["is_follow"]), g["is_follow"]).astype(np.float32)
    F["auth_n_log1p"] = np.where(okA, np.log1p(S[..., 0]), 0).astype(np.float32)
    S = us.query("author", U.ravel(), ai.ravel(), TAU.ravel()).reshape(*cand.shape, -1).astype(np.float64)
    F["ua_n_log1p"] = np.where(okA, np.log1p(S[..., 0]), 0).astype(np.float32)
    F["ua_comp_rate"] = np.where(okA, rate(S[..., 1], S[..., 0], KU, g["comp"]), g["comp"]).astype(np.float32)
    F["ua_like_log1p"] = np.where(okA, np.log1p(S[..., 2]), 0).astype(np.float32)
    F["ua_follow_any"] = np.where(okA, S[..., 3] > 0, 0).astype(np.float32)
    c2 = uni.cat2[cand]; ok2 = c2 >= 0
    S = us.query("cat2", U.ravel(), c2.ravel(), TAU.ravel()).reshape(*cand.shape, -1).astype(np.float64)
    F["uc2_n_log1p"] = np.where(ok2, np.log1p(S[..., 0]), 0).astype(np.float32)
    F["uc2_comp_rate"] = np.where(ok2, rate(S[..., 1], S[..., 0], KU, g["comp"]), g["comp"]).astype(np.float32)
    F["uc2_like_rate"] = np.where(ok2, rate(S[..., 2], S[..., 0], KU, g["is_like"]), g["is_like"]).astype(np.float32)
    for name, store, key in [("uc3", "cat3", uni.cat3[cand]), ("umus", "music", uni.midx[cand]), ("udur", "dbin", uni.dbin[cand].astype(np.int64))]:
        ok = key >= 0
        S = us.query(store, U.ravel(), key.ravel(), TAU.ravel()).reshape(*cand.shape, -1).astype(np.float64)
        F[f"{name}_n_log1p"] = np.where(ok, np.log1p(S[..., 0]), 0).astype(np.float32)
        F[f"{name}_comp_rate"] = np.where(ok, rate(S[..., 1], S[..., 0], KU, g["comp"]), g["comp"]).astype(np.float32)
    cnt, tsum = us.taste(users, taus)                      # (B,), (B, 32)
    E = uni.pca[cand].astype(np.float64)                   # (B, C, 32)
    den = np.linalg.norm(tsum, axis=1)[:, None] * np.linalg.norm(E, axis=2)
    good = (cnt[:, None] > 0) & (uni.has_text[cand] == 1) & (den > 0)
    F["taste_cos"] = np.where(good, np.einsum("bk,bck->bc", tsum, E) / np.maximum(den, 1e-300), 0).astype(np.float32)
    F["taste_n_log1p"] = np.broadcast_to(np.log1p(cnt)[:, None], cand.shape).astype(np.float32)
    for k in range(32):
        F[PC[k]] = uni.pca[cand, k].astype(np.float32)
    F["has_text"] = uni.has_text[cand].astype(np.float32)
    return F
