from coma import InvocationData, command, preload

from ...datasets import DatasetConfigs, load_dataset_manager
from ...io import ConditionalPrinter, PathConfig, load_dataclass_jsonl
from ...manipulations import ManipulationConfigs
from ...llms import (
    CheckpointedParallelInference,
    DummyConfig,
    LLMImplementation,
    OpenAIConfig,
    ParallelInference,
    PromptData,
)
from ...parsing import ParserManager, ParsersConfig
from ...transforms import SliceTransformProduct, TransformConfigs, load_transform

from .base import GeneralConfig


def pre_config_hook(data: InvocationData) -> None:
    preload(data, "general")
    general: GeneralConfig = data.parameters.get_config("general").get_latest()
    if general.active_llm_implementation == LLMImplementation.MISSING:
        raise ValueError("Missing LLM implementation.")
    elif general.active_llm_implementation == LLMImplementation.DUMMY:
        cfg_name, drop_cfg_names = "dummy", ["openai"]
    elif general.active_llm_implementation == LLMImplementation.OPENAI:
        cfg_name, drop_cfg_names = "openai", ["dummy"]
    else:
        raise ValueError(
            f"Unsupported implementation: {general.active_llm_implementation}"
        )
    preload(data, cfg_name)
    cfg = data.parameters.get_config(cfg_name)
    data.parameters.replace("llm_cfg", cfg.as_primitive(cfg.get_latest_key()))
    data.parameters.delete(*drop_cfg_names)


@command(
    name="infer",
    pre_config_hook=pre_config_hook,
    dummy=DummyConfig,
    openai=OpenAIConfig,
)
class Infer:
    def __init__(
        self,
        general: GeneralConfig,
        path: PathConfig,
        datasets: DatasetConfigs,
        transforms: TransformConfigs,
        manipulations: ManipulationConfigs,
        parsers: ParsersConfig,
        llm_cfg,
    ):
        self.general = general
        self.path = path
        self.print = ConditionalPrinter(general.verbose)

        # Load data and transform.
        data_manager = load_dataset_manager(
            name=general.active_dataset, cfg=datasets, path=path
        )
        data = data_manager.get_slice_manager(general.active_data_slice).load()
        transform = load_transform(
            name=general.active_transform,
            cfg=transforms,
            manipulations=manipulations,
            seed=general.seed,
            new_coda=general.new_forced_cot_coda,
        )
        self.stp = SliceTransformProduct(data, transform)

        # Load prior inference checkpoint (if any).
        self.infer = CheckpointedParallelInference(
            infer=ParallelInference(
                llm=general.active_llm,
                llm_implementation=general.active_llm_implementation,
                parser=ParserManager(parsers).get(general.active_parser),
                llm_cfg=llm_cfg,  # Passed to all LLMs' init.
                log_dir=path.log_dir,  # Passed to OpenaiLLM's init.
                trim_indicator=None,  # Trimming is causing CoT problems.
            ),
            complete_id_list=[i.instance_id for i in self.stp.data_slice.instances],
            out_file=general.llm_output_file(path, self.stp),
            batch_size=self.general.prompt_batch_size,
            verbose=self.general.verbose,
            frequency=self.general.checkpoint_frequency,
        )

    def run(self):
        self.print("Loading prompts...")
        prompt_file = self.general.prompt_file(self.path, self.stp)
        prompts = load_dataclass_jsonl(prompt_file, t=PromptData)
        self.print("Running inference...")
        self.infer(prompts, add_logprobs=True, add_prompt_logprobs=True)
