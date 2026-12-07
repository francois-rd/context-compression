from .dataclasses import FakePediaMetaData


class FakePediaSurfacer:
    def __init__(self, prefix: str):
        self.prefix = prefix

    def __call__(self, meta_data: FakePediaMetaData, *args, **kwargs) -> str:
        raise NotImplementedError


class FactParagraphSurfacer(FakePediaSurfacer):
    def __init__(self, prefix: str, is_factual: bool):
        super().__init__(prefix)
        self.is_factual = is_factual

    def __call__(self, meta_data: FakePediaMetaData, *args, **kwargs) -> str:
        if not self.is_factual:
            return self.prefix + meta_data.fact_paragraph
        main_paragraph, coda = meta_data.fact_paragraph.strip().rsplit("\n", 1)
        assert main_paragraph.strip() == meta_data.intermediate_paragraph.strip()
        return f"{self.prefix}{main_paragraph}\n{meta_data.rel_lemma.negate(coda)}"


class FakePediaQADataSurfacer(FakePediaSurfacer):
    def __init__(
        self,
        prefix: str,
        query_answer_separator: str,
        answer_choice_separator: str,
        answer_choice_formatter: str,
    ):
        super().__init__(prefix)
        self.query_answer_separator = query_answer_separator
        self.answer_choice_separator = answer_choice_separator
        self.answer_choice_formatter = answer_choice_formatter

    def __call__(self, meta_data: FakePediaMetaData, *args, **kwargs) -> str:
        if "label_order" not in kwargs:
            raise KeyError("No 'label_order' provided for surfacing.")

        answer_choices = meta_data.get_answer_choices()
        ordered_answer_choices = [
            self.answer_choice_formatter.format(label, answer_choices[label])
            for label in kwargs["label_order"]
        ]
        return (
            self.prefix
            + meta_data.query
            + self.query_answer_separator
            + self.answer_choice_separator.join(ordered_answer_choices)
        )


class FakePediaInstanceSurfacer(FakePediaSurfacer):
    def __init__(
        self,
        prefix: str,
        surfacer_separator: str,
        prefix_surfacer: FakePediaSurfacer | None,
        fact_paragraph_surfacer: FakePediaSurfacer | None,
        qa_data_surfacer: FakePediaSurfacer | None,
        suffix_surfacer: FakePediaSurfacer | None,
    ):
        super().__init__(prefix)
        self.surfacer_separator = surfacer_separator
        self.prefix_surfacer = prefix_surfacer
        self.fact_paragraph_surfacer = fact_paragraph_surfacer
        self.qa_data_surfacer = qa_data_surfacer
        self.suffix_surfacer = suffix_surfacer
        self.surfacers = [
            prefix_surfacer,
            fact_paragraph_surfacer,
            qa_data_surfacer,
            suffix_surfacer,
        ]

    def __call__(self, meta_data: FakePediaMetaData, *args, **kwargs) -> str:
        def fn_caller(fn):
            return fn(meta_data, *args, **kwargs)

        return self.prefix + self.surfacer_separator.join(
            [fn_caller(f) for f in self.surfacers if f is not None],
        )
