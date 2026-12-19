from itertools import combinations
import os

from statsmodels.genmod.generalized_estimating_equations import GEEResultsWrapper
from statsmodels.stats.multitest import multipletests
from patsy import build_design_matrices  # noqa
from coma import command
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from ...datasets import DatasetName, SliceName
from ...io import ConditionalPrinter, PathConfig, ensure_path
from ...llms import Nickname
from ...manipulations import (
    MidCutpLexicalUnit,
    TailPruningLexicalUnit,
    TokenSkipLexicalUnit,
)

from .base import GeneralConfig
from .postprocess import Cols, WINDOW, SCALER
from .plot import OutcomeType, SeriesType


def compute_gee(
    slice_df: pd.DataFrame, outcome_type: OutcomeType, treats: list[str]
) -> tuple[pd.DataFrame, GEEResultsWrapper]:
    # First element of treats becomes the baseline for the remaining treatments.
    df, gee = compute_base_gee(slice_df, outcome_type, treats)
    return df, maybe_update_gee(df, gee, outcome_type)


def compute_base_gee(
    slice_df: pd.DataFrame, outcome_type: OutcomeType, treats: list[str]
) -> tuple[pd.DataFrame, GEEResultsWrapper]:
    # Grab the data rows that matter. Then, transform keep_p into compression.
    group_col = Cols.ATTR_NAME.value
    df = slice_df[slice_df[group_col].isin(treats)].copy()
    df["compression"] = 1.0 - df[Cols.KEEP_P.value] / 100

    # Set the baseline explicitly. Affects coefficient names, not fitted values.
    df[group_col] = df[group_col].astype(
        pd.CategoricalDtype(categories=treats, ordered=True)
    )

    outcome = outcome_type.to_col_name()
    if outcome_type == OutcomeType.ACCURACY:
        family = sm.families.Binomial()
    elif outcome_type in [OutcomeType.GEN_LENGTH, OutcomeType.TOT_LENGTH]:
        family = sm.families.Poisson()
        df[outcome] -= 1  # Poisson expects support to start at 0, not 1.
    else:
        raise ValueError(f"Unsupported: {outcome_type}")

    gee = smf.gee(
        f"{outcome} ~ C({group_col}) * bs(compression, df=4, degree=3)",
        groups=Cols.INSTANCE_ID.value,
        data=df,
        family=family,
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    return df, gee


def maybe_update_gee(
    df: pd.DataFrame, gee: GEEResultsWrapper, outcome_type: OutcomeType
) -> GEEResultsWrapper:
    # Only process GEN/TOT lengths.
    if outcome_type not in [OutcomeType.GEN_LENGTH, OutcomeType.TOT_LENGTH]:
        return gee

    outcome, group_col = outcome_type.to_col_name(), Cols.ATTR_NAME.value

    # Estimate Negative Binomial's alpha from Poisson model. NOTE: This assumes
    # the input GEE has Poisson family.
    y = np.asarray(df[outcome], dtype=float)
    mu = np.asarray(gee.predict(), dtype=float)
    alpha_hat = np.sum((y - mu) ** 2 - mu) / np.sum(mu**2)
    alpha_hat = max(0.0, alpha_hat)

    # Fit a Negative Binomial from the estimated alpha.
    gee = smf.gee(
        f"{outcome} ~ C({group_col}) * bs(compression, df=4, degree=3)",
        groups=Cols.INSTANCE_ID.value,
        data=df,
        family=sm.families.NegativeBinomial(
            alpha=alpha_hat,
            link=sm.families.links.Log(),
        ),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    return gee


def overall_test(gee: GEEResultsWrapper, bonferroni: int) -> tuple[float, float]:
    # To test the broader null that all groups have the same accuracy curve,
    # jointly test both the treatment main-effect coefficients and the
    # treatment-by-spline coefficients. This is a robust Wald test from the
    # full GEE model.

    # This records which fitted columns belong to each formula term.
    term_slices = gee.model.data.design_info.term_name_slices

    # This grabs treatment main and treatment-by-spline names.
    treatment_terms = [
        name for name in term_slices if name.startswith(f"C({Cols.ATTR_NAME.value})")
    ]

    # This grabs the actual column indices of the above treatment terms.
    columns = [
        i
        for name in treatment_terms
        for i in range(term_slices[name].start, term_slices[name].stop)
    ]

    # This creates a Wald test contrast matrix: r = those rows of an I-matrix
    # corresponding in index-order to the effects from GEE we want to jointly test.
    r = np.eye(len(gee.params))[columns, :]
    p_raw = gee.wald_test(r, scalar=True).pvalue
    return p_raw, min(1.0, p_raw * bonferroni)


def pairwise_test(
    df: pd.DataFrame, gee: GEEResultsWrapper, outcome_type: OutcomeType, bonferroni: int
) -> pd.DataFrame:
    # Pairwise group comparisons at specific compression levels.
    # Computes pairwise group contrasts on the model's log-odds scale. It uses
    # the GEE’s cluster-robust covariance matrix, then applies Holm adjustment
    # across all comparisons returned by the function.
    design_info = gee.model.data.design_info
    group_levels = list(df[Cols.ATTR_NAME.value].cat.categories)
    results = {}

    # For each compression level to compare, build a tiny dataframe ('new')
    # containing each treatment main effect at that level. Then, use the existing
    # GEE fitted model to build design matrices: a table of numeric columns
    # representing the intercept, treatment indicators, spline basis functions,
    # and their interactions at the desired compression level. The model estimates
    # one coefficient for each such column.
    for compression_ratio in sorted(df["compression"].unique()):
        new = pd.DataFrame(
            {
                Cols.ATTR_NAME.value: pd.Categorical(
                    group_levels, categories=group_levels
                ),
                "compression": compression_ratio,
            }
        )
        x = np.asarray(build_design_matrices([design_info], new)[0])

        for i, j in combinations(range(len(group_levels)), 2):
            # Difference in fitted linear predictors: group i minus group j.
            c = x[i] - x[j]
            test = gee.t_test(c, use_t=True)
            results.setdefault("outcome_type", []).append(outcome_type.value)
            results.setdefault("compression_ratio", []).append(compression_ratio)
            results.setdefault("treatment_1", []).append(group_levels[i])
            results.setdefault("treatment_2", []).append(group_levels[j])
            results.setdefault("p_raw", []).append(float(test.pvalue))

    out = pd.DataFrame(results)
    out["p_bonferroni"] = (out["p_raw"] * bonferroni).clip(upper=1.0)
    return out


class CompareManipulations:
    def __init__(
        self, slice_df: pd.DataFrame, dataset: DatasetName, global_bonferroni: int
    ):
        self.slice_df = slice_df
        self.dataset = dataset
        self.bonferroni = global_bonferroni
        self.tail_pruning: str | None = None
        self.token_skip: str | None = None
        self.random: str | None = None
        self.mid_cut: str | None = None
        self.stats_overall = {}
        self.stats_pairwise = []

    def include_tail_pruning(
        self, unit: TailPruningLexicalUnit, window: WINDOW = 10, scaler: SCALER = 1.0
    ) -> "CompareManipulations":
        self.tail_pruning = Cols.get_tail_pruning_attr_name(unit, window, scaler)
        return self

    def include_token_skip(self, unit: TokenSkipLexicalUnit) -> "CompareManipulations":
        self.token_skip = Cols.get_token_skip_attr_name(unit)
        return self

    def include_random(self, unit: TokenSkipLexicalUnit) -> "CompareManipulations":
        self.random = Cols.get_random_attr_name(unit)
        return self

    def include_mid_cut(self, unit: MidCutpLexicalUnit) -> "CompareManipulations":
        self.mid_cut = Cols.get_mid_cut_attr_name(unit)
        return self

    def compare_on(self, outcome_type: OutcomeType) -> None:
        groups = [self.random, self.tail_pruning, self.token_skip, self.mid_cut]
        groups = [a for a in groups if a is not None]
        if len(groups) < 2:
            raise ValueError(
                "Include at least two: [random, token skip, mid cut, or tail pruning]"
            )

        df, gee = compute_base_gee(self.slice_df, outcome_type, groups)
        # self._check_nb2_alpha_sensitivity(df, gee, outcome_type)
        gee = maybe_update_gee(df, gee, outcome_type)

        p_raw, p_bonferroni = overall_test(gee, self.bonferroni)
        out_df = pairwise_test(df, gee, outcome_type, self.bonferroni)

        self.stats_overall.setdefault("outcome_type", []).append(outcome_type.value)
        self.stats_overall.setdefault("treatments", []).append(" AND ".join(groups))
        self.stats_overall.setdefault("p_raw", []).append(p_raw)
        self.stats_overall.setdefault("p_bonferroni", []).append(p_bonferroni)
        self.stats_pairwise.append(out_df)

    @staticmethod
    def _check_nb2_alpha_sensitivity(df, poisson_gee, outcome_type: OutcomeType):
        outcome, group_col = outcome_type.to_col_name(), Cols.ATTR_NAME.value

        # Estimate NB2's alpha from Poisson model.
        y = np.asarray(df[outcome], dtype=float)
        mu = np.asarray(poisson_gee.predict(), dtype=float)
        alpha_hat = np.sum((y - mu) ** 2 - mu) / np.sum(mu**2)
        alpha_hat = max(0.0, alpha_hat)

        # Sensitivity analysis on half, estimate, and double the alpha.
        results = {}
        for alpha in sorted({alpha_hat / 2, alpha_hat, alpha_hat * 2}):
            gee_model = smf.gee(
                f"{outcome} ~ C({group_col}) * bs(compression, df=4, degree=3)",
                groups=Cols.INSTANCE_ID.value,
                data=df,
                family=sm.families.NegativeBinomial(
                    alpha=alpha,
                    link=sm.families.links.Log(),
                ),
                cov_struct=sm.cov_struct.Exchangeable(),
            )
            results[alpha] = gee_model.fit()

        group_levels = list(df[Cols.ATTR_NAME.value].cat.categories)
        compression_levels = sorted(df["compression"].unique())
        contrast_rows = []
        for alpha, result in results.items():
            design_info = result.model.data.design_info
            for compression in compression_levels:
                new = pd.DataFrame(
                    {
                        group_col: pd.Categorical(
                            group_levels,
                            categories=group_levels,
                        ),
                        "compression": compression,
                    }
                )

                x = np.asarray(build_design_matrices([design_info], new)[0])

                for i, j in combinations(range(len(group_levels)), 2):
                    c = x[i] - x[j]
                    test = result.t_test(c, use_t=True)

                    estimate = float(test.effect)
                    contrast_rows.append(
                        {
                            "alpha": alpha,
                            "compression": compression,
                            "group_1": group_levels[i],
                            "group_2": group_levels[j],
                            "log_excess_mean_ratio": estimate,
                            "excess_mean_ratio": np.exp(estimate),
                            "se": float(test.sd),
                            "p_raw": float(test.pvalue),
                        }
                    )

        contrasts = pd.DataFrame(contrast_rows)
        contrasts["p_holm"] = contrasts.groupby("alpha")["p_raw"].transform(
            lambda p: multipletests(p, method="holm")[1]
        )

        threshold = 0.10  # 10% change
        reference_alpha = alpha_hat  # central alpha for this dataset
        key_cols = [
            col
            for col in ["compression", "group_1", "group_2"]
            if col in contrasts.columns
        ]

        # Find the row at the alpha closest to alpha_hat for each contrast.
        reference = (
            contrasts.assign(
                _alpha_distance=(contrasts["alpha"] - reference_alpha).abs()
            )
            .sort_values("_alpha_distance")
            .drop_duplicates(key_cols)[key_cols + ["excess_mean_ratio", "se"]]
            .rename(
                columns={
                    "excess_mean_ratio": "reference_ratio",
                    "se": "reference_se",
                }
            )
        )

        # Summarize how much the ratio, SE, and adjusted p-value vary over alpha.
        summary = (
            contrasts.groupby(key_cols, as_index=False)
            .agg(
                min_ratio=("excess_mean_ratio", "min"),
                max_ratio=("excess_mean_ratio", "max"),
                min_se=("se", "min"),
                max_se=("se", "max"),
                min_p_holm=("p_holm", "min"),
                max_p_holm=("p_holm", "max"),
                any_significant=("p_holm", lambda p: (p < 0.05).any()),
                any_not_significant=("p_holm", lambda p: (p >= 0.05).any()),
            )
            .merge(reference, on=key_cols)
        )

        # Largest relative change from the central-alpha result.
        summary["max_ratio_change_pct"] = 100 * np.maximum(
            np.abs(summary["min_ratio"] / summary["reference_ratio"] - 1),
            np.abs(summary["max_ratio"] / summary["reference_ratio"] - 1),
        )

        summary["max_se_change_pct"] = 100 * np.maximum(
            np.abs(summary["min_se"] / summary["reference_se"] - 1),
            np.abs(summary["max_se"] / summary["reference_se"] - 1),
        )

        summary["significance_flips"] = (
            summary["any_significant"] & summary["any_not_significant"]
        )

        sensitive = summary.loc[
            (summary["max_ratio_change_pct"] > 100 * threshold)
            | (summary["max_se_change_pct"] > 100 * threshold)
            | summary["significance_flips"]
        ].copy()

        sensitive = sensitive.sort_values(
            ["max_ratio_change_pct", "max_se_change_pct"],
            ascending=False,
        )

        if sensitive.empty:
            print(f"Not sensitive anywhere: {group_levels}: {outcome_type}")
        else:
            print(sensitive.to_string(index=False))

    def save_overall(self, file_path: str) -> None:
        pd.DataFrame(self.stats_overall).to_csv(ensure_path(file_path), index=False)

    def save_pairwise(self, file_path: str) -> None:
        pd.concat(self.stats_pairwise).to_csv(ensure_path(file_path), index=False)


class CompareLexicalUnits:
    def __init__(
        self, slice_df: pd.DataFrame, dataset: DatasetName, global_bonferroni: int
    ):
        self.slice_df = slice_df
        self.dataset = dataset
        self.bonferroni = global_bonferroni
        self.stats_overall = {}
        self.stats_pairwise = []

    def compare_on(
        self,
        outcome_type: OutcomeType,
        series_type: SeriesType,
        units: list[TailPruningLexicalUnit | TokenSkipLexicalUnit | MidCutpLexicalUnit],
        window: WINDOW = 10,  # Which window hp to use for tail pruning, if applicable.
        scaler: SCALER = 1.0,  # Which scaler hp to use for tail pruning, if applicable.
    ) -> None:
        groups = []
        for unit in units:
            if series_type == SeriesType.TAIL_PRUNING:
                name = Cols.get_tail_pruning_attr_name(unit, window, scaler)
            elif series_type == SeriesType.TOKEN_SKIP:
                name = Cols.get_token_skip_attr_name(unit)
            elif series_type == SeriesType.RANDOM:
                name = Cols.get_random_attr_name(unit)
            elif series_type == SeriesType.MID_CUT:
                name = Cols.get_mid_cut_attr_name(unit)
            else:
                raise ValueError(f"Unsupported: {series_type}")
            groups.append(name)
        if len(groups) < 2:
            raise ValueError(f"Include at least two units: {units}")

        df, gee = compute_gee(self.slice_df, outcome_type, groups)

        p_raw, p_bonferroni = overall_test(gee, self.bonferroni)
        out_df = pairwise_test(df, gee, outcome_type, self.bonferroni)

        self.stats_overall.setdefault("outcome_type", []).append(outcome_type.value)
        self.stats_overall.setdefault("treatments", []).append(" AND ".join(groups))
        self.stats_overall.setdefault("p_raw", []).append(p_raw)
        self.stats_overall.setdefault("p_bonferroni", []).append(p_bonferroni)
        self.stats_pairwise.append(out_df)

    def save_overall(self, file_path: str) -> None:
        pd.DataFrame(self.stats_overall).to_csv(ensure_path(file_path), index=False)

    def save_pairwise(self, file_path: str) -> None:
        pd.concat(self.stats_pairwise).to_csv(ensure_path(file_path), index=False)


@command(name="analyze")
class Analyze:
    def __init__(self, general: GeneralConfig, path: PathConfig):
        self.general = general
        self.path = path
        self.print = ConditionalPrinter(general.verbose)
        if general.active_dataset == DatasetName.MISSING:
            raise ValueError(f"Missing runtime dataset: {general.active_dataset}")
        self.dataset = self.general.active_dataset

    def run(self):
        for llm in self.general.llms:
            self.print(f"Processing {llm}...")
            for eq_type in ["all", "intersection"]:
                self._process_equalization_type(llm, eq_type)

    def _process_equalization_type(self, llm: Nickname, eq_type: str):
        self.print(f"    Processing equalization_type='{eq_type}'...")
        for name in self.general.data_slices.get_slice_names(self.dataset):
            f = self.general.postprocess_file(self.path, eq_type, llm, f"{name}.csv")
            if not os.path.exists(f):
                self.print(f"        Skipping slice='{name}': file not found: {f}")
                continue
            try:
                df = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                self.print(f"        Skipping slice='{name}': empty data frame: {f}")
                continue
            self._do_process_slice(name, df, eq_type, llm)
        self.print("    Done.")

    def _do_process_slice(self, name: SliceName, slice_df: pd.DataFrame, *dirs: str):
        self._compare_manipulations(name, slice_df, *dirs)
        self._compare_lexical_units(name, slice_df, *dirs)

    def _compare_manipulations(
        self, name: SliceName, slice_df: pd.DataFrame, *dirs: str
    ):
        self.print(f"        Comparing {name} manipulations...")
        comparator = CompareManipulations(
            slice_df=slice_df,
            dataset=self.dataset,
            global_bonferroni=self.general.global_bonferroni,
        )
        for kwargs in self._generate_all_compare_manipulations():
            comparator.include_tail_pruning(
                unit=kwargs["tail"], window=10, scaler=1.0
            ).include_token_skip(unit=kwargs["token"]).include_random(
                unit=kwargs["random"]
            ).include_mid_cut(
                unit=kwargs["mid"]
            ).compare_on(
                outcome_type=kwargs["outcome_type"]
            )
        out_file = self.general.stats_file_for_llm(
            self.path, *dirs, f"manipulations/{name}_overall.csv"
        )
        comparator.save_overall(out_file)
        out_file = self.general.stats_file_for_llm(
            self.path, *dirs, f"manipulations/{name}_pairwise.csv"
        )
        comparator.save_pairwise(out_file)

    def _compare_lexical_units(
        self, name: SliceName, slice_df: pd.DataFrame, *dirs: str
    ):
        self.print(f"        Comparing {name} lexical units...")
        comparator = CompareLexicalUnits(
            slice_df=slice_df,
            dataset=self.dataset,
            global_bonferroni=self.general.global_bonferroni,
        )
        for kwargs in self._generate_all_compare_lexical_units():
            comparator.compare_on(**kwargs, window=10, scaler=1.0)
        out_file = self.general.stats_file_for_llm(
            self.path, *dirs, f"lexical_units/{name}_overall.csv"
        )
        comparator.save_overall(out_file)
        out_file = self.general.stats_file_for_llm(
            self.path, *dirs, f"lexical_units/{name}_pairwise.csv"
        )
        comparator.save_pairwise(out_file)

    @staticmethod
    def _generate_all_compare_manipulations():
        token_to_mid_map = {
            TokenSkipLexicalUnit.NEWLINE: MidCutpLexicalUnit.NEWLINE,
            TokenSkipLexicalUnit.SENTENCE: MidCutpLexicalUnit.SENTENCE,
            TokenSkipLexicalUnit.TOKEN: MidCutpLexicalUnit.TOKEN,
        }
        for outcome_type in OutcomeType:
            if outcome_type == OutcomeType.SAMPLES:
                continue
            for tail in [TailPruningLexicalUnit.NEWLINE, TailPruningLexicalUnit.PEAK]:
                for token in [TokenSkipLexicalUnit.NEWLINE, TokenSkipLexicalUnit.TOKEN]:
                    yield dict(
                        outcome_type=outcome_type,
                        tail=tail,
                        token=token,
                        random=token,
                        mid=token_to_mid_map[token],
                    )

    @staticmethod
    def _generate_all_compare_lexical_units():
        for outcome_type in OutcomeType:
            if outcome_type == OutcomeType.SAMPLES:
                continue
            yield dict(
                outcome_type=outcome_type,
                series_type=SeriesType.TAIL_PRUNING,
                units=[TailPruningLexicalUnit.NEWLINE, TailPruningLexicalUnit.PEAK],
            )
            yield dict(
                outcome_type=outcome_type,
                series_type=SeriesType.TOKEN_SKIP,
                units=[TokenSkipLexicalUnit.NEWLINE, TokenSkipLexicalUnit.TOKEN],
            )
            yield dict(
                outcome_type=outcome_type,
                series_type=SeriesType.RANDOM,
                units=[TokenSkipLexicalUnit.NEWLINE, TokenSkipLexicalUnit.TOKEN],
            )
            yield dict(
                outcome_type=outcome_type,
                series_type=SeriesType.MID_CUT,
                units=[MidCutpLexicalUnit.NEWLINE, MidCutpLexicalUnit.TOKEN],
            )
