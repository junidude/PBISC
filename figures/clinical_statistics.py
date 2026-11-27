"""Recalculate ESKD discovery associations and external random-effects estimates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from figure_inputs import Tables
from scipy import stats

DAY = "days_from_first_positive_swab"
GRADE = "temp_severity_ord"
BOOTSTRAPS = 2000
BOOT_SEED = 20261120
P_THRESHOLD = 0.05
ANALYSES = {
    "severity": ("draw_grade", "native_grade_sd_sensitivity", "peak_grade_sensitivity"),
    "death": ("last_draw", "known_outcome_last_draw", "severe_subgroup_last_draw"),
}


def rank_normal_source(values, sources):
    # Ten decimal places are the published Figure 7 convention for treating
    # mathematically equal percentages as ties before taking average ranks.
    rounded = values.round(10)
    ranks = rounded.groupby(sources).rank(method="average")
    sizes = sources.map(sources.value_counts())
    return pd.DataFrame(
        stats.norm.ppf((ranks - 0.5).div(sizes, axis=0)), index=values.index, columns=values.columns
    )


def point_frame(visits, features):
    metadata = [
        "patient_id",
        "sample_id",
        "source",
        DAY,
        "WHO_temp_severity",
        GRADE,
        "WHO_severity",
        "severity_ord",
        "fatal",
        "n_cells",
    ]
    frame = visits[metadata].copy()
    frame["n_patient_draws"] = frame.groupby("patient_id").sample_id.transform("size")
    frame["patient_weight"] = 1.0 / frame.n_patient_draws
    assert np.allclose(frame.groupby("patient_id").patient_weight.sum(), 1)
    scores = rank_normal_source(visits[features], visits.source)
    raw = frame.join(visits[features]).melt(
        id_vars=frame.columns, value_vars=features, var_name="feature", value_name="raw_pct"
    )
    normalized = scores.melt(value_vars=features, var_name="feature", value_name="normal_score")
    np.testing.assert_array_equal(normalized.feature, raw.feature)
    raw["normal_score"] = normalized.normal_score
    return raw


def grade_slope(points, ycol):
    grade = points[GRADE]
    source = points.source.eq("PBISC").astype(float)
    design = pd.DataFrame({"intercept": 1.0, "grade": grade, "source_PBISC": source})
    response = points[ycol].to_numpy()
    patient = points.patient_id
    weights = points.patient_weight.to_numpy()
    model = sm.WLS(response, design, weights=weights).fit(
        cov_type="cluster",
        cov_kwds={"groups": patient, "use_correction": True, "df_correction": True},
        use_t=True,
    )
    beta, p = float(model.params["grade"]), float(model.pvalues["grade"])
    low, high = model.conf_int().loc["grade"]
    # Independently reconstruct the patient-cluster sandwich, including the
    # finite-sample corrections and t(G-1) interval, from the weighted scores.
    x = design.to_numpy()
    n, k = x.shape
    index, ids = pd.factorize(patient)
    g = len(ids)
    hessian = x.T @ (weights[:, None] * x)
    b = np.linalg.solve(hessian, x.T @ (weights * response))
    per_patient = np.zeros((g, k))
    np.add.at(per_patient, index, x * (weights * (response - x @ b))[:, None])
    scores = np.linalg.solve(hessian, per_patient.T)
    se = np.sqrt((scores[1] @ scores[1]) * g / (g - 1) * (n - 1) / (n - k))
    assert model.df_resid_inference == g - 1 == 65
    delta = stats.t.ppf(0.975, g - 1) * se
    np.testing.assert_allclose(
        [beta, p, low, high],
        [b[1], 2 * stats.t.sf(abs(b[1] / se), g - 1), b[1] - delta, b[1] + delta],
        rtol=1e-10,
        atol=1e-12,
    )
    return beta, p, low, high


def mortality(points, ycol):
    values = points[ycol].to_numpy()
    event = points.fatal.to_numpy(bool)
    test = stats.mannwhitneyu(
        values[event],
        values[~event],
        alternative="two-sided",
        method="asymptotic",
        use_continuity=True,
    )
    comparison = values[event, None] - values[None, ~event]
    auc = np.mean((comparison > 0) + 0.5 * (comparison == 0))
    np.testing.assert_allclose(auc, test.statistic / (event.sum() * (~event).sum()), atol=1e-14)
    # Use the same patient resamples for all fractions. Skip samples with only
    # one outcome and compute the percentile limits using the available AUCs.
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
    n_event = event[idx].sum(axis=1)
    ok = (n_event > 0) & (n_event < len(values))
    ranks = stats.rankdata(values[idx[ok]], axis=1)
    counts = n_event[ok]
    u = (ranks * event[idx[ok]]).sum(axis=1) - counts * (counts + 1) / 2
    lo, hi = np.percentile(u / (counts * (len(values) - counts)), [2.5, 97.5])
    return auc, test.pvalue, lo, hi


def run_screen(points, endpoint, method, ycol):
    rows = []
    is_death = endpoint == "death"
    reference = 0.5 if is_death else 0.0
    for feature, data in points.groupby("feature", sort=False):
        data = data.sort_values(["patient_id", DAY], kind="stable")
        effect, p, lo, hi = mortality(data, ycol) if is_death else grade_slope(data, ycol)
        rows.append(
            {
                "endpoint": endpoint,
                "method": method,
                "feature": feature,
                "effect": effect,
                "ci_low": lo,
                "ci_high": hi,
                "p": p,
                "direction": "higher"
                if effect > reference
                else "lower"
                if effect < reference
                else "equal",
                "n_patients": data.patient_id.nunique(),
                "n_draws": len(data),
                "n_deaths": data.loc[data.fatal.eq(1), "patient_id"].nunique(),
            }
        )
    frame = pd.DataFrame(rows)
    assert len(frame) == frame.feature.nunique() == 43 and frame.p.notna().all()
    frame["q43"] = stats.false_discovery_control(frame.p)
    # Monotone step-up computation in sorted order validates the fixed family.
    ranked = frame.sort_values("p")
    bh = np.minimum.accumulate((43 * ranked.p.to_numpy() / np.arange(1, 44))[::-1])[::-1]
    np.testing.assert_allclose(ranked.q43, np.minimum(1, bh), atol=1e-14)
    frame["selected"] = frame.q43 < 0.05
    return frame


def visits_with_scores(tables, local_path=None):
    data = tables.companion(local_path)
    features = list(data.loc[:, "ASDC":"pDC"])
    metadata = [
        "patient_id",
        "sample_id",
        "source",
        DAY,
        "WHO_temp_severity",
        "temp_severity_ord",
        "WHO_severity",
        "severity_ord",
        "fatal_pub11",
        "n_cells",
    ]
    visits = data[metadata + features].rename(columns={"fatal_pub11": "fatal"})
    assert len(features) == 43 and len(visits) == 276 and visits.patient_id.nunique() == 66
    assert not visits.duplicated(["patient_id", DAY]).any()
    v = visits.copy()
    v[features] = v[features].div(v[features].sum(axis=1), axis=0) * 100
    last = v.loc[v.groupby("patient_id")[DAY].idxmax()].copy()
    assert len(last) == 66 and last.fatal.sum() == 11
    return v, last, {"severity": point_frame(v, features), "death": point_frame(last, features)}


def fixed_family_q(pvalues, size):
    valid = pvalues.notna()
    p = np.ones(size)
    if valid.sum() == 0:
        return pd.Series(np.nan, index=pvalues.index)
    p[: valid.sum()] = pvalues.loc[valid].values
    q = pd.Series(np.nan, index=pvalues.index)
    q.loc[valid] = stats.false_discovery_control(p)[: valid.sum()]
    return q


def pool_estimable(group, analysis):
    """DL random effects. Transformation scale is explicit for peak-grade rank correlations."""
    k = len(group)
    effect, se = group.effect.to_numpy(), group.se.to_numpy()
    is_peak = analysis == "peak_grade_sensitivity"
    is_death = analysis in ANALYSES["death"]
    centered = (
        np.arctanh(np.clip(effect, -0.999999, 0.999999))
        if is_peak
        else effect - (0.5 if is_death else 0)
    )
    w = 1 / se**2
    q = np.sum(w * (centered - np.average(centered, weights=w)) ** 2)
    denominator = w.sum() - (w * w).sum() / w.sum()
    tau2 = max(0, (q - (k - 1)) / denominator)
    re = 1 / (se**2 + tau2)
    mean = np.average(centered, weights=re)
    meta_se = 1 / np.sqrt(re.sum())
    limits = np.array([mean, mean - 1.96 * meta_se, mean + 1.96 * meta_se])
    if is_peak:
        limits = np.tanh(limits)
    if is_death:
        limits = np.clip(limits + 0.5, 0, 1)
    i2 = max(0, (q - (k - 1)) / q) if q > 0 else 0.0
    return {
        "effect": limits[0],
        "ci_low": limits[1],
        "ci_high": limits[2],
        "se_meta_scale": meta_se,
        "p": 2 * stats.norm.sf(abs(mean / meta_se)),
        "tau2": tau2,
        "i2": i2,
        "i2_percent": 100 * i2,
    }


def summarize(effects, targets, legacy=False):
    rows = []
    for hit in targets.itertuples():
        for analysis in ANALYSES[hit.endpoint]:
            for tier in ["documented broad"] if legacy else ["direct", "proxy"]:
                all_studies = effects.loc[
                    effects.analysis.eq(analysis) & effects.feature.eq(hit.feature)
                ]
                group = all_studies.loc[
                    all_studies.family_tier.eq(tier) & all_studies.status.eq("estimated")
                ]
                k = len(group)
                row = {
                    "endpoint": hit.endpoint,
                    "analysis": analysis,
                    "feature": hit.feature,
                    "tier": tier,
                    "discovery_direction": hit.direction,
                    "discovery_effect": hit.effect,
                    "discovery_q43": hit.q43,
                    "k": k,
                    "cohorts": "|".join(group.cohort),
                    "n_patients": group.n_patients.sum(),
                    "n_visits": group.n_visits.sum(),
                    "n_deaths": group.n_deaths.sum(),
                    "n_direction_match": group.direction_match.eq(True).sum(),
                    "k_direct_labels": int(group.mapping_status.eq("direct").sum()),
                    "k_proxy_labels": int(group.mapping_status.eq("proxy").sum()),
                    "scale": group.scale.iloc[0] if k else "",
                    "null": 0.5 if hit.endpoint == "death" else 0,
                    "study_coverage": "|".join(
                        f"{s.cohort}: {s.mapping_status}, {s.status}"
                        for s in all_studies.itertuples()
                    ),
                }
                if k >= 2 and (tier == "direct" or legacy):
                    row.update(pool_estimable(group, analysis))
                    row["synthesis"] = (
                        "historical broad-mapping random effects"
                        if legacy
                        else "direct random effects"
                    )
                elif k == 1:
                    s = group.iloc[0]
                    row.update(
                        single_effect=s.effect,
                        single_ci_low=s.ci_low,
                        single_ci_high=s.ci_high,
                        single_p=s.p,
                        single_q=s.q_cohort,
                        synthesis="single study",
                    )
                elif k:
                    row["synthesis"] = "proxy estimates separate by cohort"
                else:
                    row["synthesis"] = "no eligible study"
                rows.append(row)
    pools = pd.DataFrame(rows)
    for c in ("effect", "ci_low", "ci_high", "p", "single_effect", "single_p", "single_q"):
        if c not in pools:
            pools[c] = np.nan
    pools["q"] = np.nan
    sizes = targets.groupby("endpoint").size().to_dict()
    for (endpoint, _, _), ids in pools.groupby(["endpoint", "analysis", "tier"]).groups.items():
        pools.loc[ids, "q"] = fixed_family_q(pools.loc[ids, "p"], sizes[endpoint])
    score = pools.effect.fillna(pools.single_effect)
    pools["direction_match"] = (
        (score - pools.null)
        .mul(pools.discovery_direction.map({"higher": 1, "lower": -1}))
        .gt(0)
        .where(score.notna())
    )
    pools["multicohort_supported"] = (
        pools.tier.eq("direct")
        & pools.k.ge(2)
        & pools.q.lt(P_THRESHOLD)
        & pools.direction_match.eq(True)
    )
    pools["single_cohort_supported"] = (
        pools.tier.eq("direct")
        & pools.k.eq(1)
        & pools.single_q.lt(P_THRESHOLD)
        & pools.direction_match.eq(True)
    )
    pools["legacy_broad_concordant"] = (
        pools.tier.eq("documented broad")
        & pools.k.ge(2)
        & pools.q.lt(P_THRESHOLD)
        & pools.direction_match.eq(True)
    )
    pools["primary_endpoint"] = pools.analysis.isin(["draw_grade", "last_draw"])
    return pools


def verify(observed, expected, keys, cols):
    left = observed.sort_values(keys).reset_index(drop=True)
    right = expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        left[keys + cols], right[keys + cols], check_dtype=False, atol=1e-11, rtol=1e-10
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["discovery", "external", "both"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--visits",
        type=Path,
        help="Local copy of the pinned companion CSV for the discovery analysis",
    )
    args = parser.parse_args()
    if args.analysis == "external" and args.visits:
        parser.error("--visits applies to discovery or both")
    t = Tables(args.cache_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    screen = t.read("clinical/discovery_screen.csv")
    if args.analysis in ["discovery", "both"]:
        _, _, points = visits_with_scores(t, args.visits)
        fits = [
            run_screen(points[end], end, mode, "normal_score")
            for end, mode in [
                ("severity", "all_276_visit_normal"),
                ("death", "last_any_source_normal"),
            ]
        ]
        observed = pd.concat(fits, ignore_index=True)
        verify(
            observed,
            screen,
            ["endpoint", "feature"],
            [
                "n_patients",
                "n_draws",
                "n_deaths",
                "effect",
                "ci_low",
                "ci_high",
                "p",
                "q43",
                "selected",
            ],
        )
        observed.to_csv(args.output_dir / "discovery_screen.csv", index=False)
        screen = observed
    if args.analysis in ["external", "both"]:
        effects = t.read("clinical/cohort_effects.csv")
        expected = t.read("clinical/pools.csv")
        observed = summarize(effects, screen.loc[screen.selected])
        assert len(effects) == 252 and len(observed) == 126
        verify(
            observed,
            expected,
            ["endpoint", "analysis", "feature", "tier"],
            ["k", "effect", "ci_low", "ci_high", "p", "q", "multicohort_supported"],
        )
        observed.to_csv(args.output_dir / "external_pools.csv", index=False)


if __name__ == "__main__":
    main()
