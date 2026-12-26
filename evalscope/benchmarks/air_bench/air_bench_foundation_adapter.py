# Copyright (c) Alibaba, Inc. and its affiliates.
"""AIR-Bench Foundation track adapter (single-choice MCQ across 19 tasks).

Reference: Yang et al., "AIR-Bench: Benchmarking Large Audio-Language Models via
Generative Comprehension", ACL 2024 (https://arxiv.org/abs/2402.07729).
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from evalscope.api.benchmark import AudioLanguageAdapter, BenchmarkMeta
from evalscope.api.dataset import DatasetDict, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, ContentAudio, ContentText
from evalscope.api.metric.scorer import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger

from .utils import (
    FOUNDATION_SUBSET_TO_CATEGORY,
    HF_REPO_ID,
    audio_path_to_base64,
    download_air_bench,
    load_meta,
    normalise_audio_for_content,
    prepare_samples,
    resolve_audio_path,
)

logger = get_logger()

QUESTION_PROMPT = (
    'Choose the most suitable answer from options A, B, C, and D to respond '
    'the question in next line, you may only choose A or B or C or D.'
)

VALID_LETTERS = ('A', 'B', 'C', 'D')

# Two different choice letters offered as alternatives: "A (yes) or B (no)", "either A or C", "(B) and (C)",
# "A. cafe or D. restaurant". Up to 12 words of option text may sit between them, with no "." "!" or "?" in them.
ALTERNATIVE_LETTERS = re.compile(
    r'\b([ABCD])\b(?:\s*[.):]?(?:\s+[^\s.!?]+){0,12}?)?\s*,?\s+(?:or|and|nor)\s+(?:either\s+)?(?:option\s+)?'
    r'\(?(?!\1)([ABCD])\b'
)
# Cues that a clause negates an option or offers it as one of several alternatives.
NEGATION_CUE = re.compile(r"\b(?:not|no|never|neither|nor|without|cannot)\b|n't\b")
ALTERNATIVE_CUE = re.compile(r'\b(?:or|either|nor)\b')
CLAUSE_BREAK = re.compile(r'[.,;:!?\n]')
SENTENCE_BREAK = re.compile(r'[.!?\n]')
# An explicit selection: "Answer: B", "the answer is (D)", "the correct option would be C". A letter that is
# offered with an alternative ("the answer is A or C") is not a selection.
EXPLICIT_SELECTION = re.compile(
    r'\b(?:(?i:answer)|(?i:option)(?=\s+(?i:is|would|should|will)\b))'
    r'(?i:\s+(?:is|would\s+be|should\s+be|will\s+be))?\s*[:\-]?\s*'
    r'[(\[]?(?:([ABCD])(?![A-Za-z])|([abcd])(?=\s*(?:[.,;:)\]]|$)))(?![)\].]?\s*,?\s+(?:or|and|nor)\s)'
)
# A capital "A" that starts a sentence and is followed by a lowercase word is the article ("A man speaks").
ARTICLE_A = re.compile(r'(?:^|(?<=[.!?\n])\s*)A(?=\s+[a-z])')
# A mention that sits in an enumeration or a blend names several things, not one choice.
BLEND_CUE = re.compile(r'\b(?:blend|mix|mixture|combination|fusion|hybrid)\b')
LIST_BEFORE = re.compile(r'(?:,|\band|\bor|&)\s*$')
# A following item is at most three words ("electronic, trip-hop, and new wave", not "rock, since it includes ...").
LIST_AFTER = re.compile(r'^\s*(?:,\s*(?:[^\s,.!?]+\s+){0,2}[^\s,.!?]+\s*(?:,|\s+(?:and|or)\b)|\s+(?:and|or|&)\s)')


@register_benchmark(
    BenchmarkMeta(
        name='air_bench_foundation',
        evaluation_version='v1.2',
        pretty_name='AIR-Bench-Foundation',
        dataset_id=HF_REPO_ID,
        hf_dataset_id='qyang1021/AIR-Bench-Dataset',
        paper_url='https://aclanthology.org/2024.acl-long.109/',
        tags=[Tags.AUDIO, Tags.MULTIPLE_CHOICE, Tags.KNOWLEDGE],
        description="""
## Overview

AIR-Bench Foundation is the discriminative half of [AIR-Bench](https://arxiv.org/abs/2402.07729) (Audio InstRuction Benchmark, ACL 2024 main conference) — the first instruction-following benchmark for large audio-language models (LALMs), covering **human speech, natural sounds and music**. The Foundation track contains roughly 25k single-choice questions spanning 19 logical tasks across three audio categories.

## Task Description

- **Task Type**: Single-choice question answering grounded on an audio clip.
- **Input**: One audio clip + a question with up to four candidate answers (A/B/C/D).
- **Output**: A single letter chosen from the provided options.

## Categories (19 tasks / 25 source-dataset subsets)

- **Speech** (11 dirs / 9 tasks): speech grounding, language ID, gender, emotion (IEMOCAP+MELD), age, speech entity recognition, intent classification, speaker counting, synthesized-voice detection.
- **Sound** (6 dirs / 4 tasks): audio grounding, vocal sound classification, acoustic scene classification (CochlScene+TUT2017), sound QA (avqa+clothoaqa).
- **Music** (8 dirs / 6 tasks): instruments, genre, MIDI pitch, MIDI velocity, music QA, music emotion.

## Prompt Template (matches official `Inference_Foundation.py`)

```text
Choose the most suitable answer from options A, B, C, and D to respond the question in next line, you may only choose A or B or C or D.
{question}
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
```

## Dataset Access

- The dataset is hosted on ModelScope: [`evalscope/AIR-Bench-Dataset`](https://modelscope.cn/datasets/evalscope/AIR-Bench-Dataset). It uses an *audiofolder + JSON metadata* layout. evalscope downloads it lazily via `modelscope.dataset_snapshot_download` on first run; the full release is ~49 GB, so it is recommended to limit which subsets are pulled via `extra_params`.
- If the dataset is already on disk, pass `dataset_args={'air_bench_foundation': {'local_path': '/path/to/AIR-Bench-Dataset'}}`; the local root should contain `Foundation/`.
- Some Foundation samples are FLAC. For OpenAI-compatible audio input evalscope converts them to cached WAV files, which requires either `soundfile` (`pip install "evalscope[air_bench]"`) or a working `ffmpeg` binary.

## Evaluation Notes

- Metric: **accuracy** (per source-dataset subset, plus per-category aggregation).
- Default prompt follows the official `Inference_Foundation.py` formatting so existing AIR-Bench leaderboard numbers can be reproduced.
- Set `extra_params={'subsets': [...]}` to limit to a subset of the 25 source directories — useful for partial downloads.
- Requires an OpenAI-compatible server that supports the `input_audio` content part for audio input.
""",  # noqa: E501
        subset_list=list(FOUNDATION_SUBSET_TO_CATEGORY.keys()),
        eval_split='test',
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        prompt_template=QUESTION_PROMPT,
        extra_params={
            'subsets': {
                'type': 'list',
                'description': 'Optional list of Foundation source-dataset directories to evaluate. '
                'Defaults to all 25 directories. Useful when only a subset has been downloaded locally.',  # noqa: E501
                'value': None,
            },
        },
    )
)
class AIRBenchFoundationAdapter(AudioLanguageAdapter):
    """Adapter for AIR-Bench Foundation single-choice MCQ tasks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reformat_subset = False
        self.category_map = FOUNDATION_SUBSET_TO_CATEGORY
        self._track_root: Optional[str] = None
        self._audio_cache_dir = ''

    # ------------------------------------------------------------------
    # Dataset loading (overridden — AIR-Bench is a soundfolder + JSON layout
    # that ``datasets.load_dataset`` cannot consume directly).
    # ------------------------------------------------------------------
    def load(self) -> Tuple[DatasetDict, None]:
        requested_subsets = self.extra_params.get('subsets') or list(self.subset_list)
        unknown = [s for s in requested_subsets if s not in FOUNDATION_SUBSET_TO_CATEGORY]
        if unknown:
            raise ValueError(
                f'Unknown AIR-Bench Foundation subset(s): {unknown}. '
                f'Valid choices: {sorted(FOUNDATION_SUBSET_TO_CATEGORY)}.'
            )

        track_root = download_air_bench(
            track='Foundation',
            dataset_id=self.dataset_id,
            data_source=self.dataset_hub,
            cache_dir=self.dataset_dir,
            subset_dirs=requested_subsets,
            revision=self.dataset_revision,
            force_redownload=self.force_redownload,
        )
        self._track_root = track_root
        self._audio_cache_dir = os.path.join(self.dataset_dir, 'air_bench_converted_audio')
        records = load_meta(track_root, 'Foundation')

        wanted = set(requested_subsets)
        per_subset_samples: Dict[str, List[Sample]] = {s: [] for s in requested_subsets}
        skipped_missing_audio = 0

        for record in records:
            folder = f'{record["task_name"]}_{record["dataset_name"]}'
            if folder not in wanted:
                continue
            sample = self._record_to_sample_with_root(record, track_root)
            if sample is None:
                skipped_missing_audio += 1
                continue
            per_subset_samples[folder].append(sample)

        if skipped_missing_audio:
            logger.warning(
                f'AIR-Bench Foundation: skipped {skipped_missing_audio} samples whose audio files '
                f'were missing on disk (likely partial download).'
            )

        dataset_dict = DatasetDict(
            {
                k: prepare_samples(
                    v,
                    limit=self.limit,
                    repeats=self.repeats,
                    shuffle=self.shuffle,
                    seed=self.seed,
                    name=f'air_bench_foundation/{k}',
                )
                for k, v in per_subset_samples.items()
            }
        )
        return dataset_dict, None

    # ------------------------------------------------------------------
    # Sample construction
    # ------------------------------------------------------------------
    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        # NOTE: this default override is kept for API compatibility — actual
        # sample construction happens in ``_record_to_sample_with_root`` so we
        # have access to the resolved track root for path joining.
        if self._track_root is None:
            raise RuntimeError('`_track_root` is not initialised; AIR-Bench samples must be constructed via `load()`.')
        sample = self._record_to_sample_with_root(record, self._track_root)
        if sample is None:
            raise FileNotFoundError(
                f'Audio file missing for AIR-Bench Foundation record uniq_id={record.get("uniq_id")}.'
            )
        return sample

    def _record_to_sample_with_root(self, record: Dict[str, Any], track_root: str) -> Optional[Sample]:
        task_name = record['task_name']
        dataset_name = record['dataset_name']

        audio_path, audio_format = resolve_audio_path(
            track_root=track_root,
            track='Foundation',
            task_name=task_name,
            dataset_name=dataset_name,
            rel_path=record['path'],
        )
        if not os.path.exists(audio_path):
            return None
        audio_path, audio_format = normalise_audio_for_content(
            audio_path,
            audio_format,
            cache_dir=self._audio_cache_dir,
        )
        audio_b64 = audio_path_to_base64(audio_path, audio_format)

        question = record['question']
        choice_a = record.get('choice_a')
        choice_b = record.get('choice_b')
        choice_c = record.get('choice_c')
        choice_d = record.get('choice_d')

        choices_block = f'A. {choice_a}\nB. {choice_b}\nC. {choice_c}\nD. {choice_d}'
        instruction = f'{QUESTION_PROMPT}\n{question}\n{choices_block}'

        target_letter = self._answer_to_letter(
            answer_gt=record['answer_gt'],
            choices=(choice_a, choice_b, choice_c, choice_d),
        )

        folder = f'{task_name}_{dataset_name}'
        category = FOUNDATION_SUBSET_TO_CATEGORY[folder]

        return Sample(
            input=[
                ChatMessageUser(
                    content=[
                        ContentAudio(audio=audio_b64, format=audio_format),
                        ContentText(text=instruction),
                    ]
                )
            ],
            target=target_letter,
            subset_key=folder,
            metadata={
                'uniq_id': record.get('uniq_id'),
                'task_name': task_name,
                'dataset_name': dataset_name,
                'category': category,
                'answer_gt_text': record['answer_gt'],
                'choices': {'A': choice_a, 'B': choice_b, 'C': choice_c, 'D': choice_d},
            },
        )

    @staticmethod
    def _answer_to_letter(answer_gt: Any, choices: Tuple[Any, ...]) -> str:
        """Return the letter (A/B/C/D) matching ``answer_gt`` against ``choices``.

        AIR-Bench's `answer_gt` field stores either the letter directly or the
        full text of the correct option. We normalise both forms.
        """
        if not isinstance(answer_gt, str):
            return ''
        text = answer_gt.strip()
        without_period = text.rstrip('.').strip()
        if without_period.upper() in VALID_LETTERS:
            return without_period.upper()
        # Some official options end in a period. Try their full text before the legacy fallback.
        for candidate in (text, without_period):
            for letter, choice_text in zip(VALID_LETTERS, choices):
                if choice_text is not None and str(choice_text).strip() == candidate:
                    return letter
        # Fall back to a sentinel that can never match a model letter; the
        # sample will simply be scored 0.
        return ''

    # ------------------------------------------------------------------
    # Answer extraction & scoring
    # ------------------------------------------------------------------
    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        if not prediction:
            return ''
        # An explicit selection wins over incidental letters. If the reply makes explicit selections of
        # different letters it has not settled on one, so it stays unparsed.
        selected = {(m.group(1) or m.group(2)).upper() for m in EXPLICIT_SELECTION.finditer(prediction)}
        if selected:
            return selected.pop() if len(selected) == 1 else ''
        # Otherwise take the first standalone A/B/C/D that is not the article "A" at the start of a sentence.
        articles = {m.end() - 1 for m in ARTICLE_A.finditer(prediction)}
        letters = [m for m in re.finditer(r'\b([ABCD])\b', prediction) if m.start() not in articles]
        if letters:
            # A reply that offers two letters as alternatives ("either A (yes) or B (no)") or lists three or
            # more options without choosing one has not made a choice, so it stays unparsed.
            if ALTERNATIVE_LETTERS.search(prediction) or len({m.group(1) for m in letters}) >= 3:
                return ''
            return letters[0].group(1)
        # A lone lowercase letter such as "b", "(c)" or "d." is still a choice. The marker must not
        # be followed by a letter, so an abbreviation such as "a.k.a." is not read as A.
        match = re.match(r'\s*[(\[]?([a-d])(?:[.)\]:](?!\w)|\s*$)', prediction)
        if match:
            return match.group(1).upper()
        # No choice letter. Official AIR-Bench maps such replies to an option with an optional GPT
        # alignment step (`align_in_foundation.py`). Accept a reply that names exactly one option's
        # text, and leave any other reply unparsed instead of reading its first character.
        return self._option_named_in_text(prediction, task_state.metadata.get('choices') or {})

    @staticmethod
    def _option_named_in_text(prediction: str, choices: Dict[str, Any]) -> str:
        """Return the letter of the only option whose text appears in ``prediction``, else ``''``."""
        reply = prediction.lower()
        spans: Dict[str, List[Tuple[int, int]]] = {}
        for letter, choice in choices.items():
            text = str(choice).strip().rstrip('.').strip().lower() if choice is not None else ''
            if text:
                pattern = rf'(?<![a-z0-9]){re.escape(text)}(?![a-z0-9])'
                found = [m.span() for m in re.finditer(pattern, reply)]
                if found:
                    spans[letter] = found

        # A mention that lies inside another option's longer mention ("subway" in "subway station")
        # does not name that option on its own.
        def inside_other(letter: str, start: int, end: int) -> bool:
            return any(
                s <= start and end <= e and (s, e) != (start, end)
                for other, other_spans in spans.items()
                if other != letter
                for s, e in other_spans
            )

        kept = {letter: [span for span in found if not inside_other(letter, *span)] for letter, found in spans.items()}
        named = [(letter, found) for letter, found in kept.items() if found]
        if len(named) != 1:
            return ''

        # A mention in a clause that negates it ("does not have the warmth associated with Real") or offers it
        # as one of several alternatives ("either electronic or experimental") does not choose that option.
        def hedged(start: int, end: int) -> bool:
            breaks_before = [m.end() for m in CLAUSE_BREAK.finditer(reply, 0, start)]
            clause_start = breaks_before[-1] if breaks_before else 0
            next_break = CLAUSE_BREAK.search(reply, end)
            clause_end = next_break.start() if next_break else len(reply)
            before, after = reply[clause_start:start], reply[end:clause_end]
            if NEGATION_CUE.search(before) or ALTERNATIVE_CUE.search(before + ' ' + after):
                return True
            # A mention in a list or a blend ("a blend of electronic, trip-hop, and new wave") is not a choice.
            sentence_breaks = [m.end() for m in SENTENCE_BREAK.finditer(reply, 0, start)]
            sentence_start = sentence_breaks[-1] if sentence_breaks else 0
            next_sentence = SENTENCE_BREAK.search(reply, end)
            sentence_end = next_sentence.start() if next_sentence else len(reply)
            before_in_sentence, after_in_sentence = reply[sentence_start:start], reply[end:sentence_end]
            return bool(
                BLEND_CUE.search(before_in_sentence)
                or LIST_BEFORE.search(before_in_sentence)
                or LIST_AFTER.search(after_in_sentence)
            )

        letter, found = named[0]
        return '' if any(hedged(*span) for span in found) else letter

    def match_score(self, original_prediction, filtered_prediction, reference, task_state) -> Score:
        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
            metadata={'parsed': bool(filtered_prediction)},
        )
        is_correct = (
            isinstance(filtered_prediction, str)
            and isinstance(reference, str)
            and reference != ''
            and filtered_prediction.upper() == reference.upper()
        )
        score.value = {'acc': 1.0 if is_correct else 0.0}
        score.main_score_name = 'acc'
        return score
