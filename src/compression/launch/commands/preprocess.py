from coma import command

from ...core import (
    SystemPrompt,
    SystemPromptsConfig,
    InstructionPrompt,
    InstructionPromptsConfig,
)
from ...datasets import DatasetConfigs, load_dataset_manager
from ...io import (
    ConditionalPrinter,
    PathConfig,
    load_dataclass_jsonl,
    save_dataclass_jsonl,
)
from ...manipulations import ManipulationConfigs
from ...llms import DerivedData, Inference, MessageType
from ...transforms import SliceTransformProduct, TransformConfigs, load_transform

from .base import GeneralConfig


@command(name="preprocess")
class Preprocess:
    def __init__(
        self,
        general: GeneralConfig,
        path: PathConfig,
        datasets: DatasetConfigs,
        transforms: TransformConfigs,
        manipulations: ManipulationConfigs,
        system_prompts: SystemPromptsConfig,
        instruction_prompts: InstructionPromptsConfig,
    ):
        self.general = general
        self.path = path
        self.transforms = transforms
        self.manipulations = manipulations
        self.system_prompts = system_prompts
        self.instruction_prompts = instruction_prompts
        self.print = ConditionalPrinter(general.verbose)
        self.print("Loading data...")
        self.data_slices, name = [], self.general.active_dataset
        data_manager = load_dataset_manager(name=name, cfg=datasets, path=path)
        for slice_name in self.general.data_slices.get_slice_names(name):
            self.data_slices.append(data_manager.get_slice_manager(slice_name).load())
        self.transform = load_transform(
            name=general.active_transform,
            cfg=transforms,
            manipulations=manipulations,
            seed=general.seed,
            new_coda=general.new_forced_cot_coda,
        )

    def run(self):
        for data_slice in self.data_slices:
            stp = SliceTransformProduct(data_slice, self.transform)
            system = self.system_prompts.prompts[stp.get_prompt_key()]
            instruction = self.instruction_prompts.prompts[stp.get_prompt_key()]
            self._do_run(stp, system, instruction)

    def _do_run(
        self,
        stp: SliceTransformProduct,
        system: SystemPrompt,
        instruction: InstructionPrompt,
    ) -> None:
        self.print(f"Generating prompts for: {stp.data_slice.slice_name}...")

        base_transform_name = stp.transform.get_base_transform()
        if base_transform_name == stp.transform.name:
            base_cot_inferences = None
        else:
            base_transform = load_transform(
                name=base_transform_name,
                cfg=self.transforms,
                manipulations=self.manipulations,
                seed=self.general.seed,
                new_coda=self.general.new_forced_cot_coda,
            )
            base_stp = SliceTransformProduct(stp.data_slice, base_transform)
            base_cot_output_file = self.general.llm_output_file(self.path, base_stp)

            base_cot_inferences = {
                i.prompt_data.instance_id: i
                for i in load_dataclass_jsonl(base_cot_output_file, t=Inference)
                if i.parser_result is not None
            }

        instances = {i.instance_id: i for i in stp.data_slice.instances}
        prompts = stp.transform.make_prompts(
            data=stp.data_slice,
            subset_to_process=list(instances.keys()),
            system=system,
            instruction=instruction,
            base_cot_inferences=base_cot_inferences,
        )

        for prompt in prompts:
            instance = instances[prompt.instance_id]
            prompt.flow_through_data.update(instance.flow_through_data)
            total_length = 0
            if prompt.messages[-1].message_type == MessageType.ASSISTANT:
                total_length = len(prompt.messages[-1].text)
            prompt.flow_through_data[DerivedData.TOTAL_LENGTH.to_key()] = total_length

        out_file = self.general.prompt_file(self.path, stp)
        save_dataclass_jsonl(out_file, *prompts)
