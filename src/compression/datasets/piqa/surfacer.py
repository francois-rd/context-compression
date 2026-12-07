from .dataclasses import PiqaMetaData


class PiqaSurfacer:
    def __init__(self, prefix: str):
        self.prefix = prefix

    def __call__(self, meta_data: PiqaMetaData, *args, **kwargs) -> str:
        raise NotImplementedError


class PiqaQADataSurfacer(PiqaSurfacer):
    def __init__(
        self,
        prefix: str,
        goal_answer_separator: str,
        answer_choice_separator: str,
        answer_choice_formatter: str,
    ):
        super().__init__(prefix)
        self.goal_answer_separator = goal_answer_separator
        self.answer_choice_separator = answer_choice_separator
        self.answer_choice_formatter = answer_choice_formatter

    def __call__(self, meta_data: PiqaMetaData, *args, **kwargs) -> str:
        answer_choices = [
            self.answer_choice_formatter.format(label, option)
            for label, option in meta_data.get_answer_choices().items()
        ]
        return (
            self.prefix
            + meta_data.goal
            + self.goal_answer_separator
            + self.answer_choice_separator.join(answer_choices)
        )


class PiqaInstanceSurfacer(PiqaSurfacer):
    def __init__(
        self,
        prefix: str,
        surfacer_separator: str,
        prefix_surfacer: PiqaSurfacer | None,
        qa_data_surfacer: PiqaSurfacer | None,
        suffix_surfacer: PiqaSurfacer | None,
    ):
        super().__init__(prefix)
        self.surfacer_separator = surfacer_separator
        self.prefix_surfacer = prefix_surfacer
        self.qa_data_surfacer = qa_data_surfacer
        self.suffix_surfacer = suffix_surfacer
        self.surfacers = [prefix_surfacer, qa_data_surfacer, suffix_surfacer]

    def __call__(self, meta_data: PiqaMetaData, *args, **kwargs) -> str:
        def fn_caller(fn):
            return fn(meta_data, *args, **kwargs)

        return self.prefix + self.surfacer_separator.join(
            [fn_caller(f) for f in self.surfacers if f is not None],
        )
