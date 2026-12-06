from dataclasses import dataclass, field
from collections import Counter
import os

from coma import command
from scipy.stats import sem, t as t_dist
from statsmodels.stats.proportion import proportion_confint
from tqdm import tqdm
import numpy as np

from ...datasets import (
    DatasetConfigs,
    DatasetName,
    DataSlice,
    SliceName,
    load_dataset_manager,
)
from ...io import (
    ConditionalPrinter,
    PathConfig,
    load_dataclass_jsonl,
    save_dataclass_jsonl,
)
from ...llms import DerivedData, Inference, Nickname, PromptData
from ...manipulations import (
    ManipulationConfigs,
    ManipulationName,
    MidCutpLexicalUnit,
    TailPruningLexicalUnit,
    TokenSkipLexicalUnit,
)
from ...transforms import (
    SliceTransformProduct,
    Transform,
    TransformConfigs,
    TransformName,
    load_transform,
)

from .base import GeneralConfig

KEEP_P = float
WINDOW = int
SCALER = float


class SliceTransformDatabase:
    def __init__(
        self,
        general: GeneralConfig,
        path: PathConfig,
        datasets: DatasetConfigs,
        transforms: TransformConfigs,
        manipulations: ManipulationConfigs,
    ):
        self.general = general
        self.path = path
        self.datasets = datasets
        self.transforms = transforms
        self.manipulations = manipulations
        self.print = ConditionalPrinter(general.verbose)
        self.data_slices = self._load_data_slices()
        self.loaded_transforms = self._load_transforms()
        self.print("Summary:")
        self.print("    Data slices:", [d.slice_name for d in self.data_slices])
        transform_names = [t.name.value for t in self.loaded_transforms]
        self.print("    Transforms:", list(Counter(transform_names).items()))
        self.print("Done.")

    def _load_data_slices(self) -> list[DataSlice]:
        data_slices, name = [], self.general.active_dataset
        data_manager = load_dataset_manager(name, cfg=self.datasets, path=self.path)
        self.print(f"Loading {name} data slices...")
        for slice_name in self.general.data_slices.get_slice_names(name):
            data_slices.append(data_manager.get_slice_manager(slice_name).load())
        self.print("Done.")
        return data_slices

    def _load_transforms(self) -> list[Transform]:
        self.print("Loading transforms...")
        transforms = []
        for transform_name in self.general.transforms:
            names = self.general.manipulations.get_manipulation_names(transform_name)
            if names:
                loaded = self._load_transform_with_manipulations(transform_name, names)
                transforms.extend(loaded)
            else:
                transform = load_transform(
                    name=transform_name, cfg=self.transforms, seed=self.general.seed
                )
                transforms.append(transform)
        self.print("Done.")
        return transforms

    def _load_transform_with_manipulations(
        self, transform_name: TransformName, manipulation_names: list[ManipulationName]
    ) -> list[Transform]:
        transforms = []
        for name in manipulation_names:
            self.print(f"    Loading {transform_name} with manipulation: {name}...")
            transform_cfg = getattr(self.transforms, transform_name.value.lower())
            setattr(transform_cfg, "manipulation", name)
            cfgs_list = self.general.manipulation_hps.get_manipulation_configs(name)
            for cfg in cfgs_list:
                setattr(self.manipulations, name.value.lower(), cfg)
                transform = load_transform(
                    name=transform_name,
                    cfg=self.transforms,
                    manipulations=self.manipulations,
                    seed=self.general.seed,
                    new_coda=self.general.new_forced_cot_coda,
                )
                transforms.append(transform)
        return transforms

    def get_all_slice_transform_products(self) -> list[SliceTransformProduct]:
        stp = []
        for data in self.data_slices:
            for transform in self.loaded_transforms:
                stp.append(SliceTransformProduct(data, transform))
        return stp


@dataclass
class Outcome:
    accuracy: float | None = None
    acc_ci: tuple[float, float] | None = None
    gen_length_mean: float | None = None
    gen_length_ci: tuple[float, float] | None = None
    tot_length_mean: float | None = None
    tot_length_ci: tuple[float, float] | None = None
    n: int | None = None

    def is_blank(self):
        return self == Outcome()

    @classmethod
    def from_data(
        cls, binary_scores: list[int], gen_lengths: list[int], tot_lengths: list[int]
    ) -> "Outcome":
        count, nobs = np.count_nonzero(binary_scores), len(binary_scores)
        if len(gen_lengths) != nobs:
            raise ValueError(f"Got {nobs} scores, but {len(gen_lengths)} gen lengths.")
        if len(tot_lengths) != nobs:
            raise ValueError(f"Got {nobs} scores, but {len(tot_lengths)} tot lengths.")
        if nobs == 0:
            return Outcome()
        acc_ci_low, acc_ci_high = proportion_confint(count=count, nobs=nobs, alpha=0.05)
        gen_mean, gen_ci = cls._compute_length_stats(gen_lengths, nobs=nobs)
        tot_mean, tot_ci = cls._compute_length_stats(tot_lengths, nobs=nobs)
        return Outcome(
            accuracy=100 * (count / nobs),
            acc_ci=(acc_ci_low * 100, acc_ci_high * 100),
            gen_length_mean=gen_mean,
            gen_length_ci=gen_ci,
            tot_length_mean=tot_mean,
            tot_length_ci=tot_ci,
            n=nobs,
        )

    @staticmethod
    def _compute_length_stats(
        lengths: list[int], *, nobs: int
    ) -> tuple[float, tuple[float, float]]:
        length_mean = np.mean(lengths).item()
        if len(set(lengths)) == 1:  # All lengths are the same value.
            length_ci = (length_mean, length_mean)
        else:
            length_ci = t_dist.interval(
                1 - 0.05, df=nobs - 1, loc=length_mean, scale=sem(lengths)
            )
        return length_mean, length_ci


@dataclass
class StructuredOutcomes:
    # Name of slice within larger dataset to which these outcomes belong.
    slice_name: SliceName

    # Single-value baselines.
    plain: Outcome | None = None
    zero_cot: Outcome | None = None

    # Random baseline by keep percentage.
    random_newline: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)
    random_sentence: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)
    random_token: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)

    # Token skip by keep percentage.
    token_skip_newline: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)
    token_skip_sentence: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)
    token_skip_token: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)

    # Mid cut by keep percentage.
    mid_cut_newline: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)
    mid_cut_sentence: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)
    mid_cut_token: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)

    # Basic tail pruning by keep percentage.
    tail_pruning_newline: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)
    tail_pruning_sentence: list[tuple[KEEP_P, Outcome]] = field(default_factory=list)

    # Ablated tail pruning (keep percentage, exclusivity window, frequency scaler).
    tail_pruning_peak: list[tuple[KEEP_P, WINDOW, SCALER, Outcome]] = field(
        default_factory=list
    )

    def add(
        self,
        stp: SliceTransformProduct,
        binary_scores: list[int],
        gen_lengths: list[int],
        tot_lengths: list[int],
    ) -> None:
        outcome = Outcome.from_data(binary_scores, gen_lengths, tot_lengths)
        transform_name = stp.transform.name
        if transform_name == TransformName.PLAIN:
            self.plain = outcome
        elif transform_name == TransformName.ZERO_COT:
            self.zero_cot = outcome
        elif transform_name == TransformName.FORCED_COT:
            self._add_forced_cot(stp, outcome)
        else:
            raise ValueError(f"Unsupported: {transform_name}")

    def _add_forced_cot(self, stp: SliceTransformProduct, outcome: Outcome) -> None:
        manipulation = stp.transform.get_manipulation()
        if manipulation is None:
            raise ValueError(f"Missing Manipulation for: {TransformName.FORCED_COT}")
        elif manipulation.name == ManipulationName.TOKEN_SKIP:
            cfg = manipulation.cfg
            keep_p: KEEP_P = getattr(cfg, "keep_p")
            unit: TokenSkipLexicalUnit = getattr(cfg, "unit")
            random: bool = getattr(cfg, "random")
            attr = ("random_" if random else "token_skip_") + unit.value.lower()
            outcome_list: list = getattr(self, attr)
            outcome_list.append((keep_p, outcome))
        elif manipulation.name == ManipulationName.MID_CUT:
            cfg = manipulation.cfg
            keep_p: KEEP_P = getattr(cfg, "keep_p")
            unit: MidCutpLexicalUnit = getattr(cfg, "unit")
            attr = "mid_cut_" + unit.value.lower()
            outcome_list: list = getattr(self, attr)
            outcome_list.append((keep_p, outcome))
        elif manipulation.name == ManipulationName.TAIL_PRUNING:
            cfg = manipulation.cfg
            keep_p: KEEP_P = getattr(cfg, "keep_p")
            unit: TailPruningLexicalUnit = getattr(cfg, "unit")
            window: WINDOW = getattr(cfg, "exclusivity_window")
            scaler: SCALER = getattr(cfg, "frequency_scaler")
            if unit in [
                TailPruningLexicalUnit.NEWLINE,
                TailPruningLexicalUnit.SENTENCE,
            ]:
                attr = "tail_pruning_" + unit.value.lower()
                outcome_list: list = getattr(self, attr)
                outcome_list.append((keep_p, outcome))
            elif unit == TailPruningLexicalUnit.PEAK:
                attr = "tail_pruning_" + unit.value.lower()
                outcome_list: list = getattr(self, attr)
                outcome_list.append((keep_p, window, scaler, outcome))
            else:
                raise ValueError(f"Unsupported: {unit}")
        else:
            raise ValueError(f"Unsupported: {manipulation.name}")


@command(name="postprocess")
class Postprocess:
    def __init__(
        self,
        general: GeneralConfig,
        path: PathConfig,
        datasets: DatasetConfigs,
        transforms: TransformConfigs,
        manipulations: ManipulationConfigs,
    ):
        self.general = general
        self.path = path
        self.stp_db = SliceTransformDatabase(
            general=general,
            path=path,
            datasets=datasets,
            transforms=transforms,
            manipulations=manipulations,
        )
        self.print = ConditionalPrinter(general.verbose)
        self.num_preprocess_loads = 0
        self.missing_output_files = []
        if general.active_dataset == DatasetName.MISSING:
            raise ValueError(f"Missing runtime dataset: {general.active_dataset}")

    def run(self):
        for llm in self.general.llms:
            for equalization, outcomes in self._process_llm_outputs(llm).items():
                out_file = self.general.postprocess_file(self.path, equalization, llm)
                save_dataclass_jsonl(out_file, *outcomes)
        self.print(
            "Number of total lengths computed from loading preprocessing:",
            self.num_preprocess_loads,
        )
        if self.missing_output_files:
            self.print(f"Missing {len(self.missing_output_files)} LLM output files:")
            for f_name in self.missing_output_files:
                self.print(f"    {f_name}")
        else:
            self.print(f"Missing LLM output files:", len(self.missing_output_files))

    def _process_llm_outputs(
        self, llm: Nickname
    ) -> dict[str, list[StructuredOutcomes]]:
        self.print(f"Processing: {llm}...")
        self.base_cot_inferences = {}

        inference_ids = []
        self.print("    Gathering intersection of all valid inferences...")
        for stp in tqdm(self.stp_db.get_all_slice_transform_products()):
            inferences = self._preprocess_inferences(llm, stp, validity_check_only=True)
            if inferences is None:
                continue
            inference_ids.append({i.prompt_data.instance_id for i in inferences})
        inference_ids = set.intersection(*inference_ids)

        all_outcomes, intersection_outcomes = {}, {}
        self.print("    Computing outcome statistics...")
        for stp in tqdm(self.stp_db.get_all_slice_transform_products()):
            name, path = stp.data_slice.slice_name, stp.transform.get_path_dir()
            # Note: We reload the data here because storing it all in memory from
            # the start leads to thrashing, which ends up taking longer than reloading.
            inferences = self._preprocess_inferences(llm, stp)
            if inferences is None:
                continue
            scores, gen_lengths, tot_lengths = self._gather_outcome_stats(inferences)
            all_outcomes.setdefault(name, StructuredOutcomes(name)).add(
                stp, scores, gen_lengths=gen_lengths, tot_lengths=tot_lengths
            )
            inferences = [
                i for i in inferences if i.prompt_data.instance_id in inference_ids
            ]
            scores, gen_lengths, tot_lengths = self._gather_outcome_stats(inferences)
            intersection_outcomes.setdefault(name, StructuredOutcomes(name)).add(
                stp, scores, gen_lengths=gen_lengths, tot_lengths=tot_lengths
            )
        self.print("Done.")
        return dict(
            all=list(all_outcomes.values()),
            intersection=list(intersection_outcomes.values()),
        )

    def _preprocess_inferences(
        self,
        llm: Nickname,
        stp: SliceTransformProduct,
        validity_check_only: bool = False,
    ) -> list[Inference] | None:
        in_file = self.general.llm_output_file(self.path, stp, llm)
        if not os.path.exists(in_file):
            if validity_check_only:
                self.missing_output_files.append(in_file)
            return None
        instances = {i.instance_id: i for i in stp.data_slice.instances}
        correct_key = DerivedData.CORRECTNESS.to_key()
        gen_len_key = DerivedData.GENERATED_LENGTH.to_key()
        tot_len_key = DerivedData.TOTAL_LENGTH.to_key()
        kept_inferences, needs_tot = [], []
        for inference in load_dataclass_jsonl(in_file, t=Inference):
            instance = instances[inference.prompt_data.instance_id]
            result = inference.parser_result
            if result is None:
                continue
            kept_inferences.append(inference)
            if validity_check_only:
                continue
            # Correctness.
            correct = instance.is_correct(result.output)
            inference.raw_llm_output.derived_data[correct_key] = correct
            # Generated text length.
            gen_len = len(inference.raw_llm_output.generated_text)
            inference.raw_llm_output.derived_data[gen_len_key] = gen_len
            # Total assistant message text length.
            tot_len = inference.prompt_data.flow_through_data.get(tot_len_key, -1)
            if tot_len < 0:
                needs_tot.append(inference)
            else:
                inference.raw_llm_output.derived_data[tot_len_key] = tot_len + gen_len
        if not validity_check_only:
            self.num_preprocess_loads += 1
            f = self.general.prompt_file(self.path, stp=stp, llm=llm)
            prompts = {p.instance_id: p for p in load_dataclass_jsonl(f, t=PromptData)}
            for inference in needs_tot:
                prompt = prompts[inference.prompt_data.instance_id]
                tot_len = prompt.flow_through_data[tot_len_key]
                gen_len = inference.raw_llm_output.derived_data[gen_len_key]
                inference.raw_llm_output.derived_data[tot_len_key] = tot_len + gen_len
        return kept_inferences

    @staticmethod
    def _gather_outcome_stats(
        inferences: list[Inference],
    ) -> tuple[list[int], list[int], list[int]]:
        scores, gen_lengths, tot_lengths = [], [], []
        for inference in inferences:
            correct_key = DerivedData.CORRECTNESS.to_key()
            scores.append(inference.raw_llm_output.derived_data[correct_key])
            gen_len_key = DerivedData.GENERATED_LENGTH.to_key()
            gen_lengths.append(inference.raw_llm_output.derived_data[gen_len_key])
            tot_len_key = DerivedData.TOTAL_LENGTH.to_key()
            tot_lengths.append(inference.raw_llm_output.derived_data[tot_len_key])
        return scores, gen_lengths, tot_lengths
