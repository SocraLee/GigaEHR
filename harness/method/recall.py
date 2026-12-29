"""Candidate-pool recall: rank raw event streams on train and keep the union of each strategy's top N."""
from __future__ import annotations

from harness.dataset.data_capabilities import render_capability_profile
from harness.utils.run_spec import task_brief

# universe: {case_key: {candidate_name: [(hours_before_t0, value), ...]}}  (time-ascending)
# candidate: a lab, a diagnosis, a drug class or any other named stream
Universe = dict


def _universe_names(universe) -> list:
    names = set()
    for per in universe.values():
        names.update(per.keys())
    return sorted(names)


def describe_candidates(universe, names, reference_keys):
    """{name: {type, coverage, n_development_with, median, p10, p90}} over the reference cases.

    type: "numeric" or "presence"; coverage: fraction of reference cases with the stream;
    median / p10 / p90 of the value closest to t0 per case, numeric streams only.
    """
    import numpy as np
    keys = list(reference_keys)
    n_ref = len(keys) or 1
    out = {}
    for nm in names:
        lasts, present = [], 0
        for kkey in keys:
            pts = universe.get(kkey, {}).get(nm)
            if not pts:
                continue
            present += 1
            lasts.append(pts[-1][1])                        # points are time-ascending
        vals = [float(v) for v in lasts if v is not None]
        is_presence = (not vals) or all(v == 1.0 for v in vals)
        meta = {"type": "presence" if is_presence else "numeric",
                "coverage": round(present / n_ref, 3), "n_development_with": present}
        if not is_presence and vals:
            a = np.asarray(vals, dtype=float)
            meta.update(median=round(float(np.median(a)), 3),
                        p10=round(float(np.percentile(a, 10)), 3),
                        p90=round(float(np.percentile(a, 90)), 3))
        out[nm] = meta
    return out


class FeatureBroker:
    """Resolves a clinical request to universe streams and turns chosen streams into features.

    Candidate names and statistics come from train + val; sealed cases only receive the values of
    chosen features. budget: maximum number of active created features, <= 0 for no cap.
    """

    def __init__(self, cfg, universe, splits, development_keys, registry, budget=6, blocklist=()):
        self.cfg, self.universe, self.splits = cfg, universe, splits
        self.development_keys, self.registry = list(development_keys), registry
        self.described: set[str] = set()   # candidate names shown to an expert
        # train + val only; self.universe also holds the sealed cases
        self.development_universe = {}
        for key in self.development_keys:
            per = universe.get(key)
            if per is None:
                try:
                    per = universe.get(int(key))
                except (TypeError, ValueError):
                    per = None
            if per is None:
                per = universe.get(str(key))
            if per is not None:
                self.development_universe[key] = per
        self.budget, self.blocklist = budget, tuple(blocklist)
        self.pulled: dict = {}                             # name -> meta of every materialized stream
        self.semantic_types: dict[str, str] = {}
        self.titles: dict[str, str] = {}                   # feature_name -> concept name when the name is a code
        try:
            from pathlib import Path
            import polars as pl
            path = Path(getattr(cfg.cohort, "dataset_dir", "")) / "feature_catalog.parquet"
            if path.is_file():
                catalog = pl.read_parquet(path)
                if "semantic_type" in catalog.columns:
                    self.semantic_types = {
                        str(name): str(kind)
                        for name, kind in catalog.select("feature_name", "semantic_type").iter_rows()
                    }
                if "title" in catalog.columns:
                    # title kept only when it differs from the name
                    for name, title in catalog.select("feature_name", "title").iter_rows():
                        name, title = str(name), str(title or "")
                        text = name.split(": ", 1)[-1]
                        if title and title != text and title != name:
                            self.titles[name] = title
        except Exception:
            self.semantic_types = {}

    def budget_left(self) -> float:
        if self.budget <= 0:
            return float("inf")
        return max(0, self.budget - len(self.registry.specs))

    def recall(self, requests, current_features=(), k=8):
        """{request: [{name, sim, available, title, type, coverage, ...}]}, up to k candidates per request."""
        cands = embed_recall(self.cfg, self.development_universe, requests, k=k, blocklist=self.blocklist)
        names = sorted({n for cs in cands.values() for n, _ in cs})
        meta = describe_candidates(self.development_universe, names, self.development_keys)
        active = (self.registry.names() if hasattr(self.registry, "names")
                  else list(getattr(self.registry, "specs", {})))
        have = set(current_features) | set(active)
        self.described.update(names)
        return {q: [dict(name=n, sim=s, available=(n in have), title=self.titles.get(n), **meta[n])
                    for n, s in cs]
                for q, cs in cands.items()}

    def _lookup(self, cid, name):
        per = self.universe.get(cid)
        if per is None:
            try:
                per = self.universe.get(int(cid))
            except (ValueError, TypeError):
                per = None
        return per.get(name) if per else None

    def restore_streams(self, names):
        """Attach the named streams to Case.history on all splits; does not count against the budget."""
        lists = (self.splits.train, self.splits.val, self.splits._sealed)
        for name in dict.fromkeys(names):
            for cases in lists:
                for case in cases:
                    sequence = self._lookup(case.id, name)
                    if sequence:
                        case.history[name] = list(sequence)

    def materialize(self, names):
        """Attach each stream to Case.history on all splits and register it as a feature.

        The feature is a presence flag or the value closest to t0. Stops when the budget is used up; returns the
        active names. Not thread-safe.
        """
        from harness.method.features import FeatureSpec
        lists = (self.splits.train, self.splits.val, self.splits._sealed)   # _sealed bypasses the unlock check
        out = []
        for nm in names:
            if nm in self.registry.specs:
                out.append(nm)
                continue
            if self.budget_left() <= 0:
                break
            for cs in lists:
                for c in cs:
                    seq = self._lookup(c.id, nm)
                    if seq:
                        c.history[nm] = list(seq)
            op = "exists" if self.semantic_types.get(nm) == "binary_presence" else "last"
            spec = FeatureSpec(name=nm, kind="agg", op=op, stream=nm, source="reactive")
            self.registry.add(spec)
            self.registry.inject_one(spec, *lists)
            if nm not in self.pulled:
                self.pulled[nm] = describe_candidates(
                    self.development_universe, [nm], self.development_keys
                ).get(nm, {})
            out.append(nm)
        return out


def _candidate_documents(cfg, names):
    """{feature_name: "name | title | description | aliases"} from feature_catalog.parquet, else the bare name."""
    docs = {name: name for name in names}
    try:
        from pathlib import Path
        import polars as pl
        dataset_dir = getattr(getattr(cfg, "cohort", None), "dataset_dir", "")
        path = Path(dataset_dir) / "feature_catalog.parquet"
        if not path.is_file():
            return docs
        catalog = pl.read_parquet(path)
        for row in catalog.iter_rows(named=True):
            name = str(row.get("feature_name") or "")
            if name not in docs:
                continue
            parts = [name, row.get("title"), row.get("description")]
            aliases = row.get("aliases") or []
            # aliases: a list, or one string with "|" separators
            parts.extend(aliases.split("|") if isinstance(aliases, str) else aliases)
            docs[name] = " | ".join(str(x).strip() for x in parts if str(x or "").strip())
    except Exception as exc:
        print(f"[recall] feature_catalog unreadable ({exc}); recall sees bare feature names")
    return docs


def embed_recall(cfg, universe, requests, k=8, blocklist=()):
    """{request: [(candidate name, cosine)]}, up to k per request, by character n-gram TF-IDF.

    blocklist: substrings that exclude a candidate name.
    """
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    reqs = [str(r) for r in (requests or []) if str(r).strip()]
    if not reqs:
        return {}
    names = _universe_names(universe)
    if not names:
        return {req: [] for req in reqs}
    block = [str(b).lower() for b in (blocklist or ())]
    documents = _candidate_documents(cfg, names)
    corpus = [documents[name] for name in names]
    mat = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True).fit_transform(corpus + reqs)
    M, Q = mat[:len(names)], mat[len(names):]
    out = {}
    for i, req in enumerate(reqs):
        sims = (M @ Q[i].T).toarray().ravel()
        order = np.argsort(-sims)
        picks = []
        for j in order:
            nm = names[j]
            if block and any(b in nm.lower() for b in block):
                continue
            picks.append((nm, round(float(sims[j]), 4)))
            if len(picks) >= k:
                break
        out[req] = picks
    return out


def _last_value(pts):
    """Value closest to t0, or None for an empty stream."""
    if not pts:
        return None
    return min(pts, key=lambda p: abs(p[0]))[1]


class StatRecall:
    """Mutual information between each candidate and the label (sklearn k-NN estimator, nats).

    Any number of classes. Numeric candidates use the value closest to t0, with the train median for missing;
    0/1 candidates are treated as discrete.
    """
    name = "stat"

    def __init__(self, min_support: int = 0, seed: int = 0):
        self.min_support, self.seed = min_support, seed

    def rank(self, universe, train_keys, train_labels):
        import numpy as np
        from sklearn.feature_selection import mutual_info_classif
        if min(map(list(train_labels).count, set(train_labels))) < 2:
            print("[recall] stat skipped: it needs at least 2 train cases per class")
            return []
        seen, lastval, values = {}, {}, {}
        for k in train_keys:
            for cand, pts in universe.get(k, {}).items():
                seen.setdefault(cand, set()).add(k)
                lastval.setdefault(cand, {})[k] = _last_value(pts)
                lv = lastval[cand][k]
                if lv is not None:
                    values.setdefault(cand, set()).add(float(lv))
        cands = [c for c, ks in seen.items() if len(ks) >= self.min_support] or list(seen)
        if not cands:
            return []
        y = np.array(train_labels)
        X = np.zeros((len(train_keys), len(cands)))
        disc = np.zeros(len(cands), dtype=bool)
        for j, c in enumerate(cands):
            is_binary = values.get(c, set()) <= {0.0, 1.0}
            if not is_binary:                               # numeric: closest to t0, median-imputed
                col = np.array([lastval[c].get(k, np.nan) for k in train_keys], dtype=float)
                med = np.nanmedian(col)
                X[:, j] = np.where(np.isnan(col), med if med == med else 0.0, col)
            else:                                           # 0/1 stream, absent = 0
                X[:, j] = [lastval[c].get(k, 0.0) for k in train_keys]
                disc[j] = True
        mi = mutual_info_classif(X, y, discrete_features=disc, random_state=self.seed)
        return sorted(zip(cands, [float(m) for m in mi]), key=lambda t: -t[1])


def _fit_matrix(universe, train_keys, train_labels, min_support=0):
    """(candidates, X, y) with the value closest to t0 per candidate.

    Missing is 0 for 0/1 streams and the train median for numeric ones.
    """
    import numpy as np

    seen, lastval, values = {}, {}, {}
    for key in train_keys:
        for candidate, points in universe.get(key, {}).items():
            seen.setdefault(candidate, set()).add(key)
            value = _last_value(points)
            lastval.setdefault(candidate, {})[key] = value
            if value is not None:
                values.setdefault(candidate, set()).add(float(value))
    candidates = sorted(c for c, keys in seen.items() if len(keys) >= min_support)
    if not candidates:
        candidates = sorted(seen)
    X = np.zeros((len(train_keys), len(candidates)), dtype=float)
    for j, candidate in enumerate(candidates):
        if not values.get(candidate, set()) <= {0.0, 1.0}:
            column = np.asarray([lastval[candidate].get(k, np.nan) for k in train_keys], dtype=float)
            median = np.nanmedian(column)
            X[:, j] = np.where(np.isnan(column), median if median == median else 0.0, column)
        else:
            X[:, j] = [lastval[candidate].get(k, 0.0) for k in train_keys]
    labels = sorted(set(train_labels))
    label_index = {label: i for i, label in enumerate(labels)}
    y = np.asarray([label_index[label] for label in train_labels], dtype=int)
    return candidates, X, y


def _cv_splits(y, seed=0):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    counts = np.bincount(y)
    n_splits = min(3, int(counts.min())) if len(counts) else 0
    if n_splits < 2:
        return []
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y))


class L1Recall:
    """Absolute coefficient of an L1 logistic regression; C chosen by train CV balanced accuracy (up to 3 folds)."""
    name = "l1"

    def __init__(self, min_support=0, seed=0):
        self.min_support, self.seed = min_support, seed
        self.provenance_name = self.name

    def rank(self, universe, train_keys, train_labels):
        import warnings
        import numpy as np
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.preprocessing import StandardScaler

        names, X, y = _fit_matrix(universe, train_keys, train_labels, self.min_support)
        if not names or len(set(y)) < 2:
            return []
        splits = _cv_splits(y, self.seed)
        choices = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
        best = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for C in choices:
                scores = []
                for fit_idx, hold_idx in splits:
                    scaler = StandardScaler().fit(X[fit_idx])
                    model = LogisticRegression(
                        C=C, solver="saga", l1_ratio=1.0, class_weight="balanced",
                        max_iter=3000, tol=1e-3, random_state=self.seed,
                    ).fit(scaler.transform(X[fit_idx]), y[fit_idx])
                    scores.append(balanced_accuracy_score(
                        y[hold_idx], model.predict(scaler.transform(X[hold_idx]))
                    ))
                score = float(np.mean(scores)) if scores else float("-inf")
                if best is None or score > best[0]:
                    best = (score, C)
            best_C = best[1] if best else 0.1
            scaler = StandardScaler().fit(X)
            model = LogisticRegression(
                C=best_C, solver="saga", l1_ratio=1.0, class_weight="balanced",
                max_iter=5000, tol=1e-3, random_state=self.seed,
            ).fit(scaler.transform(X), y)
        importance = np.abs(model.coef_).sum(axis=0)
        self.provenance_name = f"l1[C={best_C:g}]"
        order = np.argsort(-importance, kind="stable")
        return [(names[i], float(importance[i])) for i in order]


class XGBoostRecall:
    """XGBoost gain importance; hyperparameters chosen by train CV balanced accuracy (up to 3 folds)."""
    name = "xgboost"

    def __init__(self, min_support=0, seed=0):
        self.min_support, self.seed = min_support, seed
        self.provenance_name = self.name

    def rank(self, universe, train_keys, train_labels):
        import numpy as np
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.utils.class_weight import compute_sample_weight
        from xgboost import XGBClassifier

        names, X, y = _fit_matrix(universe, train_keys, train_labels, self.min_support)
        if not names or len(set(y)) < 2:
            return []
        grids = (
            dict(n_estimators=100, max_depth=2, learning_rate=0.03, min_child_weight=1),
            dict(n_estimators=200, max_depth=2, learning_rate=0.05, min_child_weight=1),
            dict(n_estimators=200, max_depth=3, learning_rate=0.05, min_child_weight=1),
            dict(n_estimators=200, max_depth=3, learning_rate=0.10, min_child_weight=1),
            dict(n_estimators=300, max_depth=3, learning_rate=0.03, min_child_weight=3),
            dict(n_estimators=200, max_depth=4, learning_rate=0.05, min_child_weight=3),
        )
        splits = _cv_splits(y, self.seed)
        best = None
        for params in grids:
            scores = []
            for fit_idx, hold_idx in splits:
                model = XGBClassifier(
                    **params, subsample=0.9, colsample_bytree=0.8,
                    eval_metric="mlogloss", random_state=self.seed, n_jobs=4,
                ).fit(X[fit_idx], y[fit_idx],
                      sample_weight=compute_sample_weight("balanced", y[fit_idx]))
                scores.append(balanced_accuracy_score(y[hold_idx], model.predict(X[hold_idx])))
            score = float(np.mean(scores)) if scores else float("-inf")
            if best is None or score > best[0]:
                best = (score, params)
        params = best[1] if best else grids[0]
        model = XGBClassifier(
            **params, subsample=0.9, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=self.seed, n_jobs=4,
        ).fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        importance = model.feature_importances_
        self.provenance_name = (
            f"xgboost[depth={params['max_depth']},n={params['n_estimators']},"
            f"lr={params['learning_rate']:g}]"
        )
        order = np.argsort(-importance, kind="stable")
        return [(names[i], float(importance[i])) for i in order]


class LLMRecall:
    """One LLM call names clinical concepts, text matching finds candidates, a second call orders them."""
    name = "llm"
    MAX_CONCEPTS = 20        # distinct signals, synonyms not counted
    PER_CONCEPT = 10         # matches per concept shown to the second call
    MIN_SIM = 0.2            # cosine floor of the tfidf matcher, tuned on a MIMIC-IV AMI cohort

    def __init__(self, cfg):
        self.cfg = cfg

    def _concepts(self, universe=None, train_keys=None):
        """[(concept, [search terms])] named by the LLM; a failed call or a reply without JSON raises."""
        import json as _json
        from harness.utils.llm import chat, resolve_model
        sysm = ("You are a clinician. For the given prediction task, list the patient signals whose "
                "value or presence is clinically relevant — labs, comorbidities, chronic conditions, "
                "chronic drug classes, prior procedures. Do NOT list the outcome itself or anything that "
                f"only occurs AFTER/BECAUSE the diagnosis is made. Name at most {self.MAX_CONCEPTS} "
                "signals, most decision-relevant first. Synonyms and codes of one signal belong in its "
                "own `terms` and do NOT count toward the limit. Reply ONLY JSON "
                '{"concepts":[{"name":"cardiac troponin","terms":["troponin","troponin I","hs-cTnT"]},'
                '{"name":"chronic kidney disease","terms":["CKD","renal insufficiency"]},...]}.')
        user = (f"Decision/classes: {self.cfg.cohort.decisions}\n{_setting(self.cfg)}")
        addendum = str(getattr(self.cfg.cohort, "recall_prompt_addendum", "") or "").strip()
        if addendum:
            names = sorted({c for k in (train_keys or []) for c in (universe or {}).get(k, ())})
            capability = render_capability_profile(
                getattr(self.cfg.cohort, "data_capabilities", {}), names
            )
            sysm += "\n\nDATABASE-SPECIFIC SEARCH GUIDANCE:\n" + addendum
            user += "\n\n" + capability
        raw = chat(None, sysm, user, resolve_model(self.cfg.model))
        got = (_json.loads(raw[raw.find("{"):raw.rfind("}") + 1]) or {}).get("concepts", [])
        # concept = (name, [search terms]); a bare string is its own search term
        out = []
        for c in got[:self.MAX_CONCEPTS]:
            if isinstance(c, dict):
                name = str(c.get("name") or "").strip()
                terms = [str(t) for t in (c.get("terms") or []) if str(t).strip()]
            else:
                name, terms = str(c).strip(), []
            if name:
                out.append((name, [name, *terms]))
        return out

    @staticmethod
    def _hits(term: str, documents: dict) -> list[tuple[str, float]]:
        """[(candidate, share of the term's words found)] with share >= 0.6; words of 3 letters or fewer are ignored."""
        import re
        toks = [t for t in re.sub(r"[^a-z0-9 ]", " ", term.lower()).split() if len(t) > 3]
        if not toks:
            return []
        out = []
        for cand, text in documents.items():
            share = sum(t in text.lower() for t in toks) / len(toks)
            if share >= 0.6:
                out.append((cand, share))
        return out

    def _match_mode(self) -> str:
        mode = str(getattr(self.cfg.cohort, "llm_recall_match", "tfidf") or "tfidf").lower()
        if mode not in ("tfidf", "legacy"):
            raise ValueError(f"cohort.llm_recall_match must be 'tfidf' or 'legacy', got {mode!r}")
        return mode

    def _tfidf_hits(self, concepts, documents) -> dict[str, dict[str, float]]:
        """{concept: {candidate: best cosine over the concept's terms}}, only values >= MIN_SIM."""
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        names = list(documents)
        queries = [(name, str(term)) for name, terms in concepts for term in terms if str(term).strip()]
        if not names or not queries:
            return {}
        corpus = [documents[n] for n in names]
        mat = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True).fit_transform(
            corpus + [t for _n, t in queries])
        M, Q = mat[:len(names)], mat[len(names):]
        sims = (M @ Q.T).toarray()                       # (n_candidates, n_terms)
        out: dict = {}
        for j, (name, _term) in enumerate(queries):
            col = sims[:, j]
            best = out.setdefault(name, {})
            for i in np.nonzero(col >= self.MIN_SIM)[0]:
                best[names[i]] = max(float(col[i]), best.get(names[i], 0.0))
        return out

    def _shortlist(self, concepts, documents) -> list[tuple[str, str]]:
        """[(candidate, concept)]: up to PER_CONCEPT best matches per concept.

        A candidate matched by several concepts goes to the first one. cohort.llm_recall_match selects
        the matcher: "tfidf" (default) or "legacy" (word overlap, _hits).
        """
        mode = self._match_mode()
        tfidf = self._tfidf_hits(concepts, documents) if mode == "tfidf" else None
        print(f"[recall] llm matcher={mode} concepts={len(concepts)} candidates={len(documents)}")
        taken, out = set(), []
        for name, terms in concepts:
            hits: dict = {}
            if tfidf is not None:
                hits = dict(tfidf.get(name, {}))
            else:
                for term in terms:
                    for cand, share in self._hits(term, documents):
                        hits[cand] = max(share, hits.get(cand, 0.0))
            for cand, _share in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0])):
                if cand in taken:
                    continue
                taken.add(cand)
                out.append((cand, name))
                if sum(1 for _c, w in out if w == name) >= self.PER_CONCEPT:
                    break
        return out

    def _claim(self, concepts, shortlist) -> list[str]:
        """Candidate names the LLM keeps, most relevant first; [] if the reply does not parse."""
        import json as _json
        from harness.utils.llm import chat, resolve_model
        listing = "\n".join(f"  {c}   <- matched by: {why}" for c, why in shortlist)
        sysm = ("You are a clinician mapping requested clinical signals onto the variable names a "
                "database actually exposes. Keep a variable ONLY if it measures one of the requested "
                "signals; drop lookalikes that merely share a word, and drop anything that states the "
                "outcome being predicted rather than a factor preceding it. Order what you keep by how "
                "directly it informs the decision. Reply ONLY JSON {\"variables\":[...]} with EXACT "
                "names copied from the list.")
        user = ("Requested signals, most relevant first:\n"
                + "\n".join(f"  {n}" for n, _t in concepts)
                + f"\n\n{_setting(self.cfg)}"
                + f"\nDecision/classes: {self.cfg.cohort.decisions}"
                + f"\n\nCandidate variables ({len(shortlist)}):\n{listing}")
        raw = chat(None, sysm, user, resolve_model(self.cfg.model), label="recall-claim")
        try:
            picks = (_json.loads(raw[raw.find("{"):raw.rfind("}") + 1]) or {}).get("variables", [])
        except Exception:
            return []
        allowed = {c for c, _w in shortlist}
        seen, out = set(), []
        for p in picks:
            p = str(p)
            if p in allowed and p not in seen:
                seen.add(p)
                out.append(p)
        return out

    def rank(self, universe, train_keys, train_labels):
        cands = sorted({c for k in train_keys for c in universe.get(k, ())})
        documents = _candidate_documents(self.cfg, cands)
        concepts = self._concepts(universe, train_keys)
        if not concepts:
            return []
        shortlist = self._shortlist(concepts, documents)
        if not shortlist:
            return []
        claimed = self._claim(concepts, shortlist) or [c for c, _w in shortlist]
        # round-robin over concepts
        by_concept = dict(shortlist)
        groups: dict = {}
        for c in claimed:
            groups.setdefault(by_concept.get(c, ""), []).append(c)
        order = [n for n, _t in concepts if n in groups] + [g for g in groups if g not in
                 {n for n, _t in concepts}]
        woven = []
        for depth in range(max((len(v) for v in groups.values()), default=0)):
            for g in order:
                if depth < len(groups[g]):
                    woven.append(groups[g][depth])
        # the score encodes the rank only
        n = len(woven)
        return [(c, round(1.0 - i / (n + 1), 4)) for i, c in enumerate(woven)]


def select_core_features(cfg, kept, guideline_text=None, max_features: int = 12):
    """Names of at most max_features pool candidates that the LLM picks as scalar features.

    guideline_text is optional, and only its first 4000 characters are used. If the reply does not parse or
    picks nothing, the first max_features of `kept` are returned.
    """
    if not kept:
        return []
    import json as _json
    from harness.utils.llm import chat, resolve_model
    gl = f"\n\nGUIDELINE (excerpt):\n{guideline_text[:4000]}" if guideline_text else ""
    sysm = ("You are a clinician choosing the SMALL set of signals a decision rule for this task should "
            "read directly. From the CANDIDATE pool pick only those whose value/presence is ALMOST "
            "CERTAINLY relevant to the decision" + (" per the guideline" if guideline_text else "") +
            " (specific labs/vitals, key comorbidities). Return ONLY JSON {\"features\":[...]} — at "
            f"most {max_features} EXACT candidate names, copied verbatim from the pool.")
    profile = getattr(cfg.cohort, "data_capabilities", {})
    capability = ("\n\n" + render_capability_profile(profile, kept)) if profile else ""
    user = (f"Task/classes: {cfg.cohort.decisions}\n{_setting(cfg)}"
            f"{gl}{capability}\n\nCANDIDATES:\n" + "\n".join(kept))
    raw = chat(None, sysm, user, resolve_model(cfg.model))
    try:
        picks = (_json.loads(raw[raw.find("{"):raw.rfind("}") + 1]) or {}).get("features", [])
        keptset = set(kept)
        core = [p for p in picks if p in keptset][:max_features]
        return core or kept[:max_features]
    except Exception:
        return kept[:max_features]


def _setting(cfg) -> str:
    """Task line for the prompts; falls back to the disease name."""
    b = task_brief(getattr(cfg.cohort, "label_def", ""))
    return b.strip() or f"TASK: {cfg.cohort.disease}"


def build_strategy(name: str, cfg):
    support = getattr(cfg.cohort, "context_min_support", 0) or 0
    if name == "stat":
        return StatRecall(min_support=support)
    if name == "xgboost":
        return XGBoostRecall(min_support=support)
    if name == "l1":
        return L1Recall(min_support=support)
    if name == "llm":
        return LLMRecall(cfg)
    raise ValueError(f"unknown recall strategy: {name!r} (have: stat, xgboost, l1, llm)")


def recall_pool(cfg, universe, train_keys, train_labels, strategies, top_n, blocklist=(),
                dev_keys=None, min_support=0):
    """(kept names, ["name (strategy:score/...)"]): union of each strategy's top_n candidates.

    blocklist: substrings that exclude a candidate. min_support: drop candidates present in fewer than
    this many dev_keys cases (labels are not used); no effect if none would remain.
    """
    block = [str(b).lower() for b in (blocklist or ())]      # substring patterns
    def _blocked(c):
        cl = c.lower()
        return any(p in cl for p in block)
    uni = {k: {c: pts for c, pts in per.items() if not _blocked(c)} for k, per in universe.items()}
    if min_support > 0:
        seen: dict = {}
        for k in (dev_keys if dev_keys is not None else train_keys):
            for c in uni.get(k, {}):
                seen[c] = seen.get(c, 0) + 1
        keep = {c for c, n in seen.items() if n >= min_support}
        if keep:
            uni = {k: {c: pts for c, pts in per.items() if c in keep} for k, per in uni.items()}
    kept, prov = [], {}
    for s in strategies:
        strat = build_strategy(s, cfg) if isinstance(s, str) else s
        for cand, score in strat.rank(uni, train_keys, train_labels)[:top_n]:
            if cand not in prov:
                kept.append(cand)
            source = getattr(strat, "provenance_name", strat.name)
            prov.setdefault(cand, []).append(f"{source}:{score:.3f}")
    summary = [f"{c} ({'/'.join(prov[c])})" for c in kept]
    return kept, summary
