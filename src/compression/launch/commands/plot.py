from enum import Enum
import os

from coma import command
from dacite import Config
from tqdm import tqdm
import plotly.graph_objects as go

from ...datasets import DatasetName
from ...io import ConditionalPrinter, PathConfig, ensure_path, load_dataclass_jsonl
from ...llms import Nickname
from ...manipulations import (
    ManipulationName,
    MidCutpLexicalUnit,
    TailPruningLexicalUnit,
    TokenSkipLexicalUnit,
)

from .base import GeneralConfig
from .postprocess import KEEP_P, WINDOW, SCALER, Cols, Outcome, StructuredOutcomes


class PlotSaver:
    def __init__(
        self,
        general: GeneralConfig,
        path: PathConfig,
        eq_type: str,
        llm: Nickname | None,
    ):
        self.general = general
        self.path = path
        self.eq_type = eq_type
        self.llm = llm
        self.dirs = ()

    def set_grouping_dirs(self, *dirs: str) -> None:
        self.dirs = dirs

    def save(
        self,
        fig: go.Figure,
        *file_ids: str,
        **kwargs,
    ) -> None:
        from kaleido._kaleido_tab import KaleidoError  # noqa

        file_ids = file_ids or ("plot",)
        base_path = os.path.join(*self.dirs, "-".join(file_ids) + ".pdf")
        if self.llm is None:
            file_path = self.general.plot_file_llm_aggregate(
                self.path, self.eq_type, base_path
            )
        else:
            file_path = self.general.plot_file_for_llm(
                self.path, self.eq_type, self.llm, base_path
            )
        try:
            fig.write_image(ensure_path(file_path), **kwargs)
        except KaleidoError:
            pass


class SeriesType(Enum):
    TAIL_PRUNING = "TAIL_PRUNING"
    TOKEN_SKIP = "TOKEN_SKIP"
    RANDOM = "RANDOM"
    MID_CUT = "MID_CUT"


class OutcomeType(Enum):
    ACCURACY = "ACCURACY"
    GEN_LENGTH = "GEN_LENGTH"
    TOT_LENGTH = "TOT_LENGTH"
    SAMPLES = "SAMPLES"

    def to_col_name(self) -> str:
        if self == OutcomeType.ACCURACY:
            return Cols.SCORE.value
        elif self == OutcomeType.GEN_LENGTH:
            return Cols.GEN_LEN.value
        elif self == OutcomeType.TOT_LENGTH:
            return Cols.TOT_LEN.value
        else:
            raise ValueError(f"Unsupported: {self}")

    def get_metric(self, outcome: Outcome) -> float | None:
        if self == OutcomeType.ACCURACY:
            return outcome.accuracy
        elif self == OutcomeType.GEN_LENGTH:
            return outcome.gen_length_mean
        elif self == OutcomeType.TOT_LENGTH:
            return outcome.tot_length_mean
        elif self == OutcomeType.SAMPLES:
            return outcome.n
        else:
            raise ValueError(f"Unsupported: {self}")

    def has_ci(self) -> bool:
        if self in [
            OutcomeType.ACCURACY,
            OutcomeType.GEN_LENGTH,
            OutcomeType.TOT_LENGTH,
        ]:
            return True
        elif self == OutcomeType.SAMPLES:
            return False
        else:
            raise ValueError(f"Unsupported: {self}")

    def get_ci(self, outcome: Outcome) -> tuple[float, float] | None:
        if self == OutcomeType.ACCURACY:
            return outcome.acc_ci
        elif self == OutcomeType.GEN_LENGTH:
            return outcome.gen_length_ci
        elif self == OutcomeType.TOT_LENGTH:
            return outcome.tot_length_ci
        elif self == OutcomeType.SAMPLES:
            return None
        else:
            raise ValueError(f"Unsupported: {self}")

    def get_title_component(self) -> str:
        if self == OutcomeType.ACCURACY:
            return "MCQ Accuracy"
        elif self == OutcomeType.GEN_LENGTH:
            return "Length of Text Generated After Prefill"
        elif self == OutcomeType.TOT_LENGTH:
            return "Total Length of Last Assistant Message"
        elif self == OutcomeType.SAMPLES:
            return "Number of Samples Where MCQ Answer Was Given"
        else:
            raise ValueError(f"Unsupported: {self}")

    def get_y_axis_title(self) -> str:
        if self == OutcomeType.ACCURACY:
            return "Accuracy (%)"
        elif self in [OutcomeType.GEN_LENGTH, OutcomeType.TOT_LENGTH]:
            return "Length (characters)"
        elif self == OutcomeType.SAMPLES:
            return "Sample Size (count)"
        else:
            raise ValueError(f"Unsupported: {self}")

    def get_y_axis_range(self) -> tuple[float | None, float | None]:
        if self == OutcomeType.ACCURACY:
            return 0, 100
        elif self in [OutcomeType.GEN_LENGTH, OutcomeType.TOT_LENGTH]:
            return None, None
        elif self == OutcomeType.SAMPLES:
            return 0, None
        else:
            raise ValueError(f"Unsupported: {self}")


def maybe_init_fig(
    outcome_type: OutcomeType,
    fig: go.Figure | None = None,
    title: str = "Title Goes Here",
    re_init: bool = False,
) -> go.Figure:
    if fig is None or re_init:
        fig = go.Figure()
        fig.update_layout(
            title=title,
            xaxis_title="Compression Rate (%)",
            yaxis_title=outcome_type.get_y_axis_title(),
            template="simple_white",
            width=1000,
        )
        fig.update_yaxes(range=outcome_type.get_y_axis_range())
    return fig


def add_horizontal_baselines(
    fig, outcome: Outcome, outcome_type: OutcomeType, name: str, dash: str
) -> None:
    if outcome.n is None:
        return None
    x, y = [0.0, 100.0], outcome_type.get_metric(outcome)
    if outcome_type.has_ci():
        low_ci, high_ci = outcome_type.get_ci(outcome)
        fig.add_trace(
            go.Scatter(
                x=x + x[::-1],  # Forward, then reverse.
                y=[high_ci, high_ci] + [low_ci, low_ci],  # High, then low.
                fill="toself",  # Connect together.
                fillcolor="rgba(0, 0, 0, 0.10)",  # Low opacity fill colour.
                line=dict(color="rgba(255, 255, 255, 0)"),  # 0 opacity border.
                showlegend=False,  # Don't show the fill in the legend.
                name=name,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=[y, y],
            mode="lines",
            line=dict(
                color="rgba(0, 0, 0, 0.25)",  # Same colour but more opacity.
                width=2,
                dash=dash,
            ),
            name=name,
        )
    )


def add_data_by_keep_p(
    fig,
    outcomes_by_keep_p: list[tuple[KEEP_P, dict]],
    outcome_type: OutcomeType,
    name: str,
    color: str | None,
    dash: str | None,
    symbol: str | None,
) -> bool:
    if len(outcomes_by_keep_p) == 0:
        return False
    x_axis, y_axis, low_cis, high_cis = [], [], [], []
    for keep_p, outcome in outcomes_by_keep_p:
        outcome = Outcome(**outcome)
        if outcome.is_blank():
            continue
        x_axis.append(100 - keep_p)  # Convert keep into reject.
        y_axis.append(outcome_type.get_metric(outcome))
        if outcome.n is not None and outcome_type.has_ci():
            low_ci, high_ci = outcome_type.get_ci(outcome)
            low_cis.append(outcome_type.get_metric(outcome) - low_ci)
            high_cis.append(high_ci - outcome_type.get_metric(outcome))
    if not x_axis:
        return False  # No data (meaning every Outcome was blank).

    line = dict(width=2)
    if color is not None:
        line["color"] = color
    if dash is not None:
        line["dash"] = dash
    kwargs = dict(name=name, line=line)
    if outcome_type.has_ci():
        kwargs.update(
            dict(
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=high_cis,
                    arrayminus=low_cis,
                ),
            )
        )
    if symbol is not None:
        kwargs.update(dict(mode="lines+markers", marker=dict(symbol=symbol)))
    fig.add_trace(go.Scatter(x=x_axis, y=y_axis, **kwargs))
    return True


def get_tail_pruning_outcome_by_keep_p(
    outcomes: StructuredOutcomes,
    unit: TailPruningLexicalUnit,
    select_window: WINDOW,
    select_scaler: SCALER,
) -> tuple[str, list[tuple[KEEP_P, dict]]]:
    tail_pruning_attr = ManipulationName.TAIL_PRUNING.value.lower()
    unit_attr = unit.value.lower()
    attr = f"{tail_pruning_attr}_{unit_attr}"
    outcome_list = getattr(outcomes, attr)
    if unit != TailPruningLexicalUnit.PEAK:
        return attr, outcome_list
    outcome_by_keep_p = []
    for keep_p, window, scaler, outcome in outcome_list:
        if window == select_window and scaler == select_scaler:
            outcome_by_keep_p.append((keep_p, outcome))
    return attr, outcome_by_keep_p


class CompareManipulations:
    def __init__(
        self,
        outcomes: StructuredOutcomes,
        dataset: DatasetName,
        plot_saver: PlotSaver | None = None,
    ):
        self.outcomes = outcomes
        self.dataset = dataset
        self.plot_saver = plot_saver
        self.tail_pruning = {}
        self.token_skip = {}
        self.random = {}
        self.mid_cut = {}
        self.fig = None

    def include_tail_pruning(
        self,
        unit: TailPruningLexicalUnit,
        window: WINDOW = 10,
        scaler: SCALER = 1.0,
        dash: str | None = None,
        symbol: str | None = "circle",
        color: str | None = None,  # "#1F77B4"
    ) -> "CompareManipulations":
        self.tail_pruning = dict(
            name=f"{ManipulationName.TAIL_PRUNING.value.title()}/{unit.value.title()}",
            unit=unit,
            dash=dash,
            symbol=symbol,
            color=color,
            window=window,
            scaler=scaler,
            file_id=f"{ManipulationName.TAIL_PRUNING.value.lower()}-{unit.value.lower()}-{window}-{scaler}",
        )
        return self

    def include_token_skip(
        self,
        unit: TokenSkipLexicalUnit,
        dash: str | None = "dash",
        symbol: str | None = "square",
        color: str | None = None,  # "#FF7F0E"
    ) -> "CompareManipulations":
        self.token_skip = dict(
            name=f"{ManipulationName.TOKEN_SKIP.value.title()}/{unit.value.title()}",
            unit=unit,
            dash=dash,
            symbol=symbol,
            color=color,
            file_id=f"{ManipulationName.TOKEN_SKIP.value.lower()}-{unit.value.lower()}",
        )
        return self

    def include_random(
        self,
        unit: TokenSkipLexicalUnit,
        dash: str | None = "dot",
        symbol: str | None = "diamond",
        color: str | None = None,  # "#4D9900"
    ) -> "CompareManipulations":
        self.random = dict(
            name=f"Random/{unit.value.title()}",
            unit=unit,
            dash=dash,
            symbol=symbol,
            color=color,
            file_id=f"random-{unit.value.lower()}",
        )
        return self

    def include_mid_cut(
        self,
        unit: MidCutpLexicalUnit,
        dash: str | None = "dashdot",
        symbol: str | None = "cross",
        color: str | None = None,
    ) -> "CompareManipulations":
        self.mid_cut = dict(
            name=f"{ManipulationName.MID_CUT.value.title()}/{unit.value.title()}",
            unit=unit,
            dash=dash,
            symbol=symbol,
            color=color,
            file_id=f"{ManipulationName.MID_CUT.value.lower()}-{unit.value.lower()}",
        )
        return self

    def compare_on(self, outcome_type: OutcomeType):
        file_ids = []
        self._validate_and_reset(outcome_type)
        if self._maybe_add_manipulation(outcome_type, SeriesType.TAIL_PRUNING):
            file_ids.append(self.tail_pruning["file_id"])
        if self._maybe_add_manipulation(outcome_type, SeriesType.TOKEN_SKIP):
            file_ids.append(self.token_skip["file_id"])
        if self._maybe_add_manipulation(outcome_type, SeriesType.RANDOM):
            file_ids.append(self.random["file_id"])
        if self._maybe_add_manipulation(outcome_type, SeriesType.MID_CUT):
            file_ids.append(self.mid_cut["file_id"])

        if not file_ids:
            return

        add_horizontal_baselines(
            self.fig, self.outcomes.zero_cot, outcome_type, name="Zero CoT", dash="dash"
        )
        add_horizontal_baselines(
            self.fig, self.outcomes.plain, outcome_type, name="No CoT", dash="dot"
        )

        if self.plot_saver is None:
            self.fig.show()
        else:
            self.plot_saver.save(self.fig, *file_ids)

    def _validate_and_reset(self, outcome_type: OutcomeType) -> None:
        if (
            not self.tail_pruning
            and not self.token_skip
            and not self.random
            and not self.mid_cut
        ):
            raise ValueError(
                "Include at least one: [random, token skip, mid cut, or tail pruning]"
            )

        if self.plot_saver is not None:
            self.plot_saver.set_grouping_dirs(
                self.outcomes.slice_name, outcome_type.value.title()
            )
        title = outcome_type.get_title_component()
        title += f"  ({self.dataset.value.title()}/{self.outcomes.slice_name})"
        self.fig = maybe_init_fig(outcome_type, fig=self.fig, title=title, re_init=True)

    def _maybe_add_manipulation(
        self, outcome_type: OutcomeType, which: SeriesType
    ) -> bool:
        data_dict, outcome_by_keep_p = self._get_data_dict_and_outcome_by_keep_p(which)
        if data_dict is None or outcome_by_keep_p is None:
            return False
        return add_data_by_keep_p(
            self.fig,
            outcome_by_keep_p,
            outcome_type,
            name=data_dict["name"],
            dash=data_dict["dash"],
            color=data_dict["color"],
            symbol=data_dict["symbol"],
        )

    def _get_data_dict_and_outcome_by_keep_p(
        self, which: SeriesType
    ) -> tuple[dict | None, list | None]:
        if which == SeriesType.TAIL_PRUNING:
            if not self.tail_pruning:
                return None, None
            _, outcome_by_keep_p = get_tail_pruning_outcome_by_keep_p(
                outcomes=self.outcomes,
                unit=self.tail_pruning["unit"],
                select_window=self.tail_pruning["window"],
                select_scaler=self.tail_pruning["scaler"],
            )
            return self.tail_pruning, outcome_by_keep_p
        elif which == SeriesType.TOKEN_SKIP:
            if not self.token_skip:
                return None, None
            unit_attr = self.token_skip["unit"].value.lower()
            attr_name = f"{ManipulationName.TOKEN_SKIP.value.lower()}_{unit_attr}"
            return self.token_skip, getattr(self.outcomes, attr_name)
        elif which == SeriesType.RANDOM:
            if not self.random:
                return None, None
            attr_name = f"random_{self.random['unit'].value.lower()}"
            return self.random, getattr(self.outcomes, attr_name)
        elif which == SeriesType.MID_CUT:
            if not self.mid_cut:
                return None, None
            unit_attr = self.mid_cut["unit"].value.lower()
            attr_name = f"{ManipulationName.MID_CUT.value.lower()}_{unit_attr}"
            return self.mid_cut, getattr(self.outcomes, attr_name)
        else:
            raise ValueError(f"Unsupported: {which}")


class CompareLexicalUnits:
    def __init__(
        self,
        outcomes: StructuredOutcomes,
        dataset: DatasetName,
        series_type: SeriesType,
        units: list[TailPruningLexicalUnit | TokenSkipLexicalUnit | MidCutpLexicalUnit],
        plot_saver: PlotSaver | None = None,
        window: WINDOW = 10,  # Which window hp to use for tail pruning, if applicable.
        scaler: SCALER = 1.0,  # Which scaler hp to use for tail pruning, if applicable.
    ):
        self.outcomes = outcomes
        self.dataset = dataset
        self.series_type = series_type
        self.plot_saver = plot_saver
        self.fig = None

        # Hardcode first few values. Else None (default).
        dashes = [None, "dash", "dot", "dashdot"]
        symbols = ["circle", "square", "diamond", "cross"]
        colors = [
            None,  # "#1F77B4"
            None,  # "#FF7F0E"
            None,  # "#4D9900"
            None,
        ]

        self.units = {}
        for i, unit in enumerate(units):
            self.units[unit] = dict(
                name=f"{series_type.value.title()}/{unit.value.title()}",
                dash=dashes[i] if i < len(dashes) else None,
                symbol=symbols[i] if i < len(symbols) else None,
                color=colors[i] if i < len(colors) else None,
                attr_name=f"{series_type.value.lower()}_{unit.value.lower()}",
                file_id=f"{series_type.value.lower()}-{unit.value.lower()}",
            )
            if series_type == SeriesType.TAIL_PRUNING:
                self.units[unit]["window"] = window
                self.units[unit]["scaler"] = scaler
                self.units[unit]["file_id"] += f"-{window}-{scaler}"
        if not self.units:
            raise ValueError(f"Include at least one unit for series: {series_type}")

    def compare_on(self, outcome_type: OutcomeType):
        file_ids = []
        self._validate_and_reset(outcome_type)
        for unit, kwargs in self.units.items():
            if self._maybe_add_unit(outcome_type, unit, **kwargs):
                file_ids.append(kwargs["file_id"])
        if not file_ids:
            return

        add_horizontal_baselines(
            self.fig, self.outcomes.zero_cot, outcome_type, name="Zero CoT", dash="dash"
        )
        add_horizontal_baselines(
            self.fig, self.outcomes.plain, outcome_type, name="No CoT", dash="dot"
        )

        if self.plot_saver is None:
            self.fig.show()
        else:
            self.plot_saver.save(self.fig, *file_ids)

    def _validate_and_reset(self, outcome_type: OutcomeType) -> None:
        if self.plot_saver is not None:
            self.plot_saver.set_grouping_dirs(
                self.outcomes.slice_name, outcome_type.value.title()
            )
        title = outcome_type.get_title_component()
        title += f"  ({self.dataset.value.title()}/{self.outcomes.slice_name})"
        self.fig = maybe_init_fig(outcome_type, fig=self.fig, title=title, re_init=True)

    def _maybe_add_unit(
        self,
        outcome_type: OutcomeType,
        unit,
        **kwargs,
    ) -> bool:
        outcome_by_keep_p = self._get_outcome_by_keep_p(unit, **kwargs)
        if outcome_by_keep_p is None:
            return False
        return add_data_by_keep_p(
            self.fig,
            outcome_by_keep_p,
            outcome_type,
            name=kwargs["name"],
            dash=kwargs["dash"],
            color=kwargs["color"],
            symbol=kwargs["symbol"],
        )

    def _get_outcome_by_keep_p(self, unit, **kwargs) -> list | None:
        if self.series_type == SeriesType.TAIL_PRUNING:
            _, outcome_by_keep_p = get_tail_pruning_outcome_by_keep_p(
                outcomes=self.outcomes,
                unit=unit,
                select_window=kwargs["window"],
                select_scaler=kwargs["scaler"],
            )
            return outcome_by_keep_p
        elif self.series_type in [
            SeriesType.TOKEN_SKIP,
            SeriesType.RANDOM,
            SeriesType.MID_CUT,
        ]:
            return getattr(self.outcomes, kwargs["attr_name"])
        else:
            raise ValueError(f"Unsupported: {self.series_type}")


@command(name="plot")
class Plot:
    def __init__(self, general: GeneralConfig, path: PathConfig):
        self.general = general
        self.path = path
        self.print = ConditionalPrinter(general.verbose)
        if general.active_dataset == DatasetName.MISSING:
            raise ValueError(f"Missing runtime dataset: {general.active_dataset}")

    def run(self):
        for llm in self.general.llms:
            self.print(f"Processing {llm}...")
            for eq_type in ["all", "intersection"]:
                self._process_equalization_type(llm, eq_type)

    def _process_equalization_type(self, llm: Nickname, eq_type: str):
        self.print(f"    Plotting equalization_type='{eq_type}'...")
        outcomes_in_file = self.general.postprocess_file(
            self.path, eq_type, llm, "structured_outcomes.jsonl"
        )
        outcomes_per_slice = load_dataclass_jsonl(
            outcomes_in_file,
            t=StructuredOutcomes,
            dacite_config=Config(cast=[Enum, tuple], check_types=False),
        )
        plot_saver = PlotSaver(self.general, self.path, eq_type, llm)
        for outcomes in outcomes_per_slice:
            self._do_process_outcomes(outcomes, plot_saver)
        self.print("    Done.")

    def _do_process_outcomes(
        self, outcomes: StructuredOutcomes, plot_saver: PlotSaver
    ) -> None:
        desc = f"        Comparing {outcomes.slice_name} manipulations"
        for kwargs in tqdm(list(self._generate_all_compare_manipulations()), desc=desc):
            CompareManipulations(
                outcomes=outcomes,
                dataset=self.general.active_dataset,
                plot_saver=plot_saver,
            ).include_tail_pruning(
                unit=kwargs["tail"], window=10, scaler=1.0
            ).include_token_skip(
                unit=kwargs["token"]
            ).include_random(
                unit=kwargs["random"]
            ).include_mid_cut(
                unit=kwargs["mid"]
            ).compare_on(
                outcome_type=kwargs["outcome_type"]
            )

        desc = f"        Comparing {outcomes.slice_name} lexical units"
        for kwargs in tqdm(list(self._generate_all_compare_lexical_units()), desc=desc):
            CompareLexicalUnits(
                outcomes=outcomes,
                dataset=self.general.active_dataset,
                series_type=kwargs["series_type"],
                units=kwargs["units"],
                plot_saver=plot_saver,
                window=10,
                scaler=1.0,
            ).compare_on(outcome_type=kwargs["outcome_type"])

    @staticmethod
    def _generate_all_compare_manipulations():
        token_to_mid_map = {
            TokenSkipLexicalUnit.NEWLINE: MidCutpLexicalUnit.NEWLINE,
            TokenSkipLexicalUnit.SENTENCE: MidCutpLexicalUnit.SENTENCE,
            TokenSkipLexicalUnit.TOKEN: MidCutpLexicalUnit.TOKEN,
        }
        for outcome_type in OutcomeType:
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
