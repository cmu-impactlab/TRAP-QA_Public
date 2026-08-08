from __future__ import annotations

import random
import secrets
import string
from itertools import permutations
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

ALPHABET = string.ascii_uppercase + string.digits
DECIDER_DISAGREEMENT_STRATUM = "decider_disagreement"
VALID_SAMPLING_GRADES = {"correct", "partial", "incorrect", DECIDER_DISAGREEMENT_STRATUM}


@dataclass(frozen=True)
class AssignmentItem:
    id: str
    question_id: int
    model: str | None
    category: str
    sampling_grade: str | None = None


def secure_code(prefix: str = "TQ", groups: int = 3, group_len: int = 4) -> str:
    parts = ["".join(secrets.choice(ALPHABET) for _ in range(group_len)) for _ in range(groups)]
    return f"{prefix}-" + "-".join(parts)


def seeded_code(rng: random.Random, prefix: str = "TQ", groups: int = 3, group_len: int = 4) -> str:
    parts = ["".join(rng.choice(ALPHABET) for _ in range(group_len)) for _ in range(groups)]
    return f"{prefix}-" + "-".join(parts)


def make_rng(seed: int | None) -> tuple[random.Random, int]:
    actual_seed = seed if seed is not None else secrets.randbits(32)
    return random.Random(actual_seed), actual_seed


def balanced_sample(items: list[AssignmentItem], count: int, rng: random.Random) -> list[AssignmentItem]:
    if count > len(items):
        raise ValueError(f"Requested {count} unique items, but only {len(items)} are available.")

    by_category: dict[str, list[AssignmentItem]] = defaultdict(list)
    for item in items:
        by_category[item.category].append(item)
    for bucket in by_category.values():
        rng.shuffle(bucket)

    selected: list[AssignmentItem] = []
    category_order = sorted(by_category, key=lambda cat: len(by_category[cat]), reverse=True)
    while len(selected) < count and category_order:
        progressed = False
        for category in list(category_order):
            bucket = by_category[category]
            if bucket and len(selected) < count:
                selected.append(bucket.pop())
                progressed = True
            if not bucket:
                category_order.remove(category)
        if not progressed:
            break
    rng.shuffle(selected)
    return selected[:count]


def assign_disjoint(items: list[AssignmentItem], participant_count: int, tasks_per_participant: int, rng: random.Random) -> list[list[AssignmentItem]]:
    total = participant_count * tasks_per_participant
    selected = balanced_sample(items, total, rng)
    return [selected[i * tasks_per_participant:(i + 1) * tasks_per_participant] for i in range(participant_count)]


def assign_grading(
    items: list[AssignmentItem],
    participant_count: int,
    tasks_per_participant: int,
    responses_per_model: int | None,
    rng: random.Random,
) -> list[list[AssignmentItem]]:
    if responses_per_model is None:
        return assign_disjoint(items, participant_count, tasks_per_participant, rng)

    by_model: dict[str, list[AssignmentItem]] = defaultdict(list)
    for item in items:
        if item.model is None:
            raise ValueError("Grading item is missing a model.")
        by_model[item.model].append(item)

    models = sorted(by_model)
    expected = len(models) * responses_per_model
    if expected != tasks_per_participant:
        raise ValueError(
            f"grading-responses-per-model ({responses_per_model}) * model count ({len(models)}) = {expected}, "
            f"but grading-tasks-per-participant is {tasks_per_participant}."
        )

    for model_items in by_model.values():
        rng.shuffle(model_items)
        needed = participant_count * responses_per_model
        if len(model_items) < needed:
            raise ValueError(f"Not enough response rows for model '{model_items[0].model}': need {needed}, have {len(model_items)}.")

    assignments: list[list[AssignmentItem]] = [[] for _ in range(participant_count)]
    for model in models:
        bucket = by_model[model]
        for participant_index in range(participant_count):
            start = participant_index * responses_per_model
            end = start + responses_per_model
            assignments[participant_index].extend(bucket[start:end])

    for assignment in assignments:
        rng.shuffle(assignment)
    return assignments

def _pick_highest_remaining(candidates: list[int], remaining: list[int], rng: random.Random) -> int:
    high = max(remaining[index] for index in candidates)
    finalists = [index for index in candidates if remaining[index] == high]
    return rng.choice(finalists)


def _question_slots_for_category(
    question_ids: list[int],
    participant_quotas: list[int],
    question_minimum_occurrences: dict[int, int],
    question_maximum_occurrences: dict[int, int],
    question_priority: dict[int, int],
    rng: random.Random,
    unique_question_target: int | None = None,
) -> list[tuple[int, int]]:
    """Assign category questions to participants before models are selected."""
    total = sum(participant_quotas)
    question_count = len(question_ids)
    minimum_total = sum(question_minimum_occurrences[question_id] for question_id in question_ids)
    maximum_total = sum(question_maximum_occurrences[question_id] for question_id in question_ids)
    if minimum_total > total or total > maximum_total:
        raise ValueError(
            f"Category with {question_count} questions cannot supply {total} tasks under "
            "the requested question-occurrence constraints."
        )
    if any(
        question_minimum_occurrences[question_id] < 0
        or question_maximum_occurrences[question_id] < question_minimum_occurrences[question_id]
        for question_id in question_ids
    ):
        raise ValueError("Question occurrence constraints must satisfy 0 <= min <= max for every question.")
    if any(quota > question_count for quota in participant_quotas):
        raise ValueError("A participant category quota exceeds the available distinct questions in that category.")
    minimum_unique_questions = sum(
        1 for question_id in question_ids if question_minimum_occurrences[question_id] > 0
    )
    if unique_question_target is not None and not minimum_unique_questions <= unique_question_target <= min(total, question_count):
        raise ValueError(
            f"Category unique-question target must be between {minimum_unique_questions} and "
            f"{min(total, question_count)}."
        )

    for _ in range(300):
        remaining = list(participant_quotas)
        assigned_to_participant = [set() for _ in participant_quotas]
        occurrences: Counter[int] = Counter()
        result: list[tuple[int, int]] = []
        failed = False

        base_questions = [
            question_id
            for question_id in question_ids
            for _ in range(question_minimum_occurrences[question_id])
        ]
        rng.shuffle(base_questions)
        for question_id in base_questions:
            candidates = [
                participant
                for participant in range(len(participant_quotas))
                if remaining[participant] > 0 and question_id not in assigned_to_participant[participant]
            ]
            if not candidates:
                failed = True
                break
            participant = _pick_highest_remaining(candidates, remaining, rng)
            remaining[participant] -= 1
            assigned_to_participant[participant].add(question_id)
            occurrences[question_id] += 1
            result.append((participant, question_id))
        if failed:
            continue

        while sum(remaining) > 0:
            choices: list[tuple[int, int]] = []
            for question_id in question_ids:
                if occurrences[question_id] >= question_maximum_occurrences[question_id]:
                    continue
                for participant in range(len(participant_quotas)):
                    if remaining[participant] > 0 and question_id not in assigned_to_participant[participant]:
                        choices.append((participant, question_id))
            if not choices:
                failed = True
                break
            if unique_question_target is not None:
                if len(occurrences) < unique_question_target:
                    choices = [choice for choice in choices if occurrences[choice[1]] == 0]
                else:
                    choices = [choice for choice in choices if occurrences[choice[1]] > 0]
                if not choices:
                    failed = True
                    break
            if unique_question_target is not None and len(occurrences) >= unique_question_target:
                highest_priority = max(question_priority.get(question_id, 0) for _, question_id in choices)
                priority_choices = [choice for choice in choices if question_priority.get(choice[1], 0) == highest_priority]
                lowest_occurrence = min(occurrences[question_id] for _, question_id in priority_choices)
                priority_choices = [choice for choice in priority_choices if occurrences[choice[1]] == lowest_occurrence]
            else:
                lowest_occurrence = min(occurrences[question_id] for _, question_id in choices)
                least_repeated = [choice for choice in choices if occurrences[choice[1]] == lowest_occurrence]
                highest_priority = max(question_priority.get(question_id, 0) for _, question_id in least_repeated)
                priority_choices = [choice for choice in least_repeated if question_priority.get(choice[1], 0) == highest_priority]
            highest_remaining = max(remaining[participant] for participant, _ in priority_choices)
            finalists = [choice for choice in priority_choices if remaining[choice[0]] == highest_remaining]
            participant, question_id = rng.choice(finalists)
            remaining[participant] -= 1
            assigned_to_participant[participant].add(question_id)
            occurrences[question_id] += 1
            result.append((participant, question_id))

        if not failed and not any(remaining):
            return result

    raise RuntimeError("Could not allocate distinct category questions after 300 randomized attempts.")


def _build_question_slots(
    items: list[AssignmentItem],
    participant_category_targets: list[dict[str, int]],
    question_minimum_occurrences: dict[int, int],
    question_maximum_occurrences: dict[int, int],
    question_priority: dict[int, int],
    rng: random.Random,
    category_unique_question_targets: dict[str, int] | None = None,
) -> list[tuple[int, int]]:
    questions_by_category: dict[str, set[int]] = defaultdict(set)
    for item in items:
        questions_by_category[item.category].add(item.question_id)

    all_categories = set(questions_by_category)
    target_categories = {category for target in participant_category_targets for category in target}
    unknown_categories = sorted(target_categories - all_categories)
    if unknown_categories:
        raise ValueError(f"Sampling plan names categories not present in the response pool: {unknown_categories}")
    if category_unique_question_targets is not None:
        unknown_unique_categories = sorted(set(category_unique_question_targets) - all_categories)
        if unknown_unique_categories:
            raise ValueError(
                f"Sampling plan names category unique-question targets not present in the response pool: "
                f"{unknown_unique_categories}"
            )

    slots: list[tuple[int, int]] = []
    for category in sorted(all_categories):
        quotas = [int(target.get(category, 0)) for target in participant_category_targets]
        slots.extend(
            _question_slots_for_category(
                sorted(questions_by_category[category]),
                quotas,
                question_minimum_occurrences,
                question_maximum_occurrences,
                question_priority,
                rng,
                None if category_unique_question_targets is None else category_unique_question_targets.get(category),
            )
        )
    return slots


def _validate_constrained_grading_inputs(
    items: list[AssignmentItem],
    participant_count: int,
    tasks_per_participant: int,
    responses_per_model: int | None,
    participant_category_targets: list[dict[str, int]],
    grade_targets: dict[str, int],
    min_question_occurrences: int,
    max_question_occurrences: int,
) -> list[str]:
    if participant_count <= 0 or tasks_per_participant <= 0:
        raise ValueError("Constrained grading requires positive participant and task counts.")
    if responses_per_model is None:
        raise ValueError("Constrained grading requires --grading-responses-per-model.")
    if min_question_occurrences < 0 or max_question_occurrences < min_question_occurrences:
        raise ValueError("Question occurrence limits must satisfy 0 <= min <= max.")
    if len(participant_category_targets) != participant_count:
        raise ValueError(
            f"Sampling plan has category targets for {len(participant_category_targets)} participants, "
            f"but grading-participants is {participant_count}."
        )
    if any(sum(int(count) for count in target.values()) != tasks_per_participant for target in participant_category_targets):
        raise ValueError("Each participant's category targets must sum exactly to grading-tasks-per-participant.")
    if not grade_targets or set(grade_targets) - VALID_SAMPLING_GRADES:
        allowed = ", ".join(sorted(VALID_SAMPLING_GRADES))
        raise ValueError(f"Sampling plan gradeTargets may contain only: {allowed}.")
    if any(int(count) < 0 for count in grade_targets.values()):
        raise ValueError("Sampling plan gradeTargets may not contain negative counts.")

    total_tasks = participant_count * tasks_per_participant
    if sum(int(count) for count in grade_targets.values()) != total_tasks:
        raise ValueError("Sampling plan gradeTargets must sum to grading-participants * grading-tasks-per-participant.")

    by_model: dict[str, int] = Counter()
    by_question: set[int] = set()
    for item in items:
        if item.model is None:
            raise ValueError("Grading item is missing a model.")
        by_model[item.model] += 1
        by_question.add(item.question_id)
    models = sorted(by_model)
    if len(models) * responses_per_model != tasks_per_participant:
        raise ValueError(
            f"grading-responses-per-model ({responses_per_model}) * model count ({len(models)}) must equal "
            f"grading-tasks-per-participant ({tasks_per_participant}) for constrained grading."
        )
    needed_per_model = participant_count * responses_per_model
    for model, count in by_model.items():
        if count < needed_per_model:
            raise ValueError(f"Not enough response rows for model '{model}': need {needed_per_model}, have {count}.")

    question_count = len(by_question)
    if question_count * min_question_occurrences > total_tasks or total_tasks > question_count * max_question_occurrences:
        raise ValueError(
            f"The {min_question_occurrences}-to-{max_question_occurrences} question-occurrence rule is incompatible "
            f"with {total_tasks} tasks over {question_count} questions."
        )
    return models


def _initial_model_assignment(
    question_slots: list[tuple[int, int]],
    items_by_question_model: dict[tuple[int, str], AssignmentItem],
    models: list[str],
    participant_count: int,
    responses_per_model: int,
    grade_targets: dict[str, int],
    rng: random.Random,
    locked_models: dict[int, str] | None = None,
) -> list[str] | None:
    """Create a model-balanced starting point before optimizing grade composition."""
    locked_models = locked_models or {}
    assigned_models: list[str | None] = [locked_models.get(index) for index in range(len(question_slots))]
    used_models_by_question: dict[int, set[str]] = defaultdict(set)
    grade_counts: Counter[str] = Counter()
    for index, model in locked_models.items():
        _, question_id = question_slots[index]
        if model in used_models_by_question[question_id]:
            return None
        locked_item = items_by_question_model.get((question_id, model))
        if locked_item is None or locked_item.sampling_grade not in grade_targets:
            return None
        used_models_by_question[question_id].add(model)
        grade_counts[locked_item.sampling_grade] += 1
    for participant in range(participant_count):
        slot_indexes = [
            index
            for index, (slot_participant, _) in enumerate(question_slots)
            if slot_participant == participant and index not in locked_models
        ]
        rng.shuffle(slot_indexes)
        slot_indexes.sort(key=lambda index: int(bool(used_models_by_question[question_slots[index][1]])), reverse=True)
        remaining = {model: responses_per_model for model in models}
        for index, (slot_participant, _) in enumerate(question_slots):
            if slot_participant != participant or index not in locked_models:
                continue
            model = locked_models[index]
            remaining[model] -= 1
            if remaining[model] < 0:
                return None
        for slot_index in slot_indexes:
            _, question_id = question_slots[slot_index]
            candidates = [
                model
                for model in models
                if remaining[model] > 0
                and model not in used_models_by_question[question_id]
                and (item := items_by_question_model.get((question_id, model))) is not None
                and item.sampling_grade in VALID_SAMPLING_GRADES
            ]
            if not candidates:
                return None
            grade_deficits = {
                model: (
                    int(grade_targets[items_by_question_model[(question_id, model)].sampling_grade])
                    - grade_counts[items_by_question_model[(question_id, model)].sampling_grade]
                )
                / int(grade_targets[items_by_question_model[(question_id, model)].sampling_grade])
                if int(grade_targets[items_by_question_model[(question_id, model)].sampling_grade]) > 0
                else float("-inf")
                for model in candidates
            }
            highest_deficit = max(grade_deficits.values())
            grade_candidates = [model for model in candidates if grade_deficits[model] == highest_deficit]
            largest = max(remaining[model] for model in grade_candidates)
            model = rng.choice([model for model in grade_candidates if remaining[model] == largest])
            assigned_models[slot_index] = model
            remaining[model] -= 1
            used_models_by_question[question_id].add(model)
            grade_counts[items_by_question_model[(question_id, model)].sampling_grade] += 1
        if any(remaining.values()):
            return None
    return [model for model in assigned_models if model is not None]


def _solve_model_assignment(
    question_slots: list[tuple[int, int]],
    items_by_question_model: dict[tuple[int, str], AssignmentItem],
    models: list[str],
    participant_count: int,
    responses_per_model: int,
    grade_targets: dict[str, int],
    rng: random.Random,
    locked_models: dict[int, str] | None = None,
) -> list[AssignmentItem] | None:
    """Use quota-preserving within-grader model swaps to reach the exact global grade targets."""
    locked_models = locked_models or {}
    assigned_models = _initial_model_assignment(
        question_slots,
        items_by_question_model,
        models,
        participant_count,
        responses_per_model,
        grade_targets,
        rng,
        locked_models,
    )
    if assigned_models is None or len(assigned_models) != len(question_slots):
        return None

    slot_indexes_by_participant = [
        [index for index, (participant, _) in enumerate(question_slots) if participant == expected_participant]
        for expected_participant in range(participant_count)
    ]
    used_models_by_question: dict[int, set[str]] = defaultdict(set)
    grades: list[str] = []
    for slot_index, model in enumerate(assigned_models):
        _, question_id = question_slots[slot_index]
        item = items_by_question_model[(question_id, model)]
        if item.sampling_grade not in grade_targets:
            return None
        grades.append(item.sampling_grade)
        used_models_by_question[question_id].add(model)
    grade_counts = Counter(grades)

    def distance() -> int:
        return sum(abs(grade_counts[grade] - int(grade_targets[grade])) for grade in grade_targets)

    def swap_delta(first: int, second: int) -> tuple[int, str, str] | None:
        first_model = assigned_models[first]
        second_model = assigned_models[second]
        if first_model == second_model:
            return None
        _, first_question = question_slots[first]
        _, second_question = question_slots[second]
        if second_model in (used_models_by_question[first_question] - {first_model}):
            return None
        if first_model in (used_models_by_question[second_question] - {second_model}):
            return None
        first_replacement = items_by_question_model.get((first_question, second_model))
        second_replacement = items_by_question_model.get((second_question, first_model))
        if (
            first_replacement is None
            or second_replacement is None
            or first_replacement.sampling_grade not in grade_targets
            or second_replacement.sampling_grade not in grade_targets
        ):
            return None
        new_first_grade = first_replacement.sampling_grade
        new_second_grade = second_replacement.sampling_grade
        before = distance()
        for grade in (grades[first], grades[second]):
            grade_counts[grade] -= 1
        for grade in (new_first_grade, new_second_grade):
            grade_counts[grade] += 1
        after = distance()
        for grade in (new_first_grade, new_second_grade):
            grade_counts[grade] -= 1
        for grade in (grades[first], grades[second]):
            grade_counts[grade] += 1
        return after - before, new_first_grade, new_second_grade

    def apply_swap(first: int, second: int, new_first_grade: str, new_second_grade: str) -> None:
        first_model = assigned_models[first]
        second_model = assigned_models[second]
        _, first_question = question_slots[first]
        _, second_question = question_slots[second]
        for grade in (grades[first], grades[second]):
            grade_counts[grade] -= 1
        for grade in (new_first_grade, new_second_grade):
            grade_counts[grade] += 1
        used_models_by_question[first_question].remove(first_model)
        used_models_by_question[second_question].remove(second_model)
        used_models_by_question[first_question].add(second_model)
        used_models_by_question[second_question].add(first_model)
        assigned_models[first], assigned_models[second] = second_model, first_model
        grades[first], grades[second] = new_first_grade, new_second_grade

    stalled_steps = 0
    for _ in range(1_000):
        if distance() == 0:
            return [
                items_by_question_model[(question_slots[index][1], model)]
                for index, model in enumerate(assigned_models)
            ]
        surplus_slots = [
            index
            for index, grade in enumerate(grades)
            if grade_counts[grade] > int(grade_targets[grade])
        ]
        first_choices = [
            index for index in (surplus_slots or list(range(len(question_slots)))) if index not in locked_models
        ]
        rng.shuffle(first_choices)
        best: tuple[int, int, int, str, str] | None = None
        for first in first_choices[:40]:
            participant = question_slots[first][0]
            second_choices = [
                second
                for second in slot_indexes_by_participant[participant]
                if second != first and second not in locked_models
            ]
            rng.shuffle(second_choices)
            for second in second_choices:
                result = swap_delta(first, second)
                if result is None:
                    continue
                delta, new_first_grade, new_second_grade = result
                if best is None or delta < best[0]:
                    best = (delta, first, second, new_first_grade, new_second_grade)
                    if delta == -4:
                        break
            if best is not None and best[0] == -4:
                break
        if best is None:
            return None
        delta, first, second, new_first_grade, new_second_grade = best
        if delta < 0:
            apply_swap(first, second, new_first_grade, new_second_grade)
            stalled_steps = 0
        elif delta == 0:
            if stalled_steps >= 150:
                return None
            apply_swap(first, second, new_first_grade, new_second_grade)
            stalled_steps += 1
        elif stalled_steps < 150:
            # A sparse required stratum can need one temporary worsening swap before a quota-preserving improvement exists.
            apply_swap(first, second, new_first_grade, new_second_grade)
            stalled_steps += 1
        else:
            return None
    return None

def assign_constrained_grading(
    items: list[AssignmentItem],
    participant_count: int,
    tasks_per_participant: int,
    responses_per_model: int | None,
    participant_category_targets: list[dict[str, int]],
    grade_targets: dict[str, int],
    min_question_occurrences: int,
    max_question_occurrences: int,
    rng: random.Random,
    *,
    include_all_strata: Iterable[str] = (),
    required_stratum_max_question_occurrences: int | None = None,
    unique_question_target: int | None = None,
    category_unique_question_targets: dict[str, int] | None = None,
) -> list[list[AssignmentItem]]:
    """Assign response tasks while satisfying model, category, grade, and question-diversity constraints."""
    models = _validate_constrained_grading_inputs(
        items,
        participant_count,
        tasks_per_participant,
        responses_per_model,
        participant_category_targets,
        grade_targets,
        min_question_occurrences,
        max_question_occurrences,
    )
    include_all = set(include_all_strata)
    if include_all - set(grade_targets):
        unknown = sorted(include_all - set(grade_targets))
        raise ValueError(f"Required sampling strata are not present in gradeTargets: {unknown}")
    if required_stratum_max_question_occurrences is None:
        required_stratum_max_question_occurrences = max_question_occurrences
    if required_stratum_max_question_occurrences < max_question_occurrences:
        raise ValueError("The required-stratum occurrence maximum cannot be smaller than questionOccurrence.max.")

    eligible_items = [item for item in items if item.sampling_grade in grade_targets]
    items_by_question_model = {(item.question_id, str(item.model)): item for item in eligible_items}
    if len(items_by_question_model) != len(eligible_items):
        raise ValueError("Constrained grading pool contains duplicate question/model response items.")

    for stratum in include_all:
        available = sum(item.sampling_grade == stratum for item in items)
        target = int(grade_targets[stratum])
        if available != target:
            raise ValueError(
                f"Required stratum '{stratum}' must include every available item: expected target {available}, got {target}."
            )

    question_ids = {item.question_id for item in items}
    if unique_question_target is not None and not 0 <= unique_question_target <= len(question_ids):
        raise ValueError("unique_question_target must be between zero and the number of available questions.")
    if category_unique_question_targets is not None:
        if any(target < 0 for target in category_unique_question_targets.values()):
            raise ValueError("Category unique-question targets may not be negative.")
        if unique_question_target is not None and sum(category_unique_question_targets.values()) != unique_question_target:
            raise ValueError("Category unique-question targets must sum to unique_question_target.")
    question_minimum_occurrences = {question_id: min_question_occurrences for question_id in question_ids}
    question_maximum_occurrences = {question_id: max_question_occurrences for question_id in question_ids}
    required_question_counts = Counter(
        item.question_id for item in items if item.sampling_grade in include_all
    )
    for question_id, required_count in required_question_counts.items():
        if required_count > required_stratum_max_question_occurrences:
            raise ValueError(
                f"Question {question_id} has {required_count} required-stratum responses, exceeding the allowed "
                f"maximum of {required_stratum_max_question_occurrences}."
            )
        question_minimum_occurrences[question_id] = max(
            question_minimum_occurrences[question_id], required_count
        )
        question_maximum_occurrences[question_id] = max(
            question_maximum_occurrences[question_id], required_count
        )

    for _ in range(120):
        question_priority = Counter(
            item.question_id
            for item in eligible_items
            if item.sampling_grade == "partial"
        )
        question_slots = _build_question_slots(
            items,
            participant_category_targets,
            question_minimum_occurrences,
            question_maximum_occurrences,
            question_priority,
            rng,
            category_unique_question_targets,
        )
        locked_models: dict[int, str] = {}
        locked_model_counts: dict[int, Counter[str]] = defaultdict(Counter)
        for question_id, required_count in required_question_counts.items():
            required_models = [
                str(item.model)
                for item in eligible_items
                if item.question_id == question_id and item.sampling_grade in include_all
            ]
            slot_indexes = [
                index
                for index, (_, slot_question_id) in enumerate(question_slots)
                if slot_question_id == question_id
            ]
            if len(required_models) != required_count or len(slot_indexes) < required_count:
                raise RuntimeError("Required-stratum question slots could not be reserved for all required response items.")
            candidates: list[tuple[tuple[int, ...], tuple[str, ...]]] = []
            for chosen_slots in permutations(slot_indexes, required_count):
                for chosen_models in permutations(required_models):
                    if any(
                        locked_model_counts[question_slots[slot_index][0]][model] >= int(responses_per_model)
                        for slot_index, model in zip(chosen_slots, chosen_models)
                    ):
                        continue
                    candidates.append((chosen_slots, chosen_models))
            if not candidates:
                continue
            rng.shuffle(candidates)
            def lock_score(candidate: tuple[tuple[int, ...], tuple[str, ...]]) -> tuple[int, int]:
                slots, models_for_slots = candidate
                projected = [
                    locked_model_counts[question_slots[slot_index][0]][model] + 1
                    for slot_index, model in zip(slots, models_for_slots)
                ]
                return max(projected), sum(value * value for value in projected)
            chosen_slots, chosen_models = min(candidates, key=lock_score)
            for slot_index, model in zip(chosen_slots, chosen_models):
                locked_models[slot_index] = model
                locked_model_counts[question_slots[slot_index][0]][model] += 1
        selected = _solve_model_assignment(
            question_slots,
            items_by_question_model,
            models,
            participant_count,
            int(responses_per_model),
            grade_targets,
            rng,
            locked_models,
        )
        if selected is None:
            continue

        assignments: list[list[AssignmentItem]] = [[] for _ in range(participant_count)]
        for (participant, _), item in zip(question_slots, selected):
            assignments[participant].append(item)
        if unique_question_target is not None and len({item.question_id for assignment in assignments for item in assignment}) != unique_question_target:
            continue
        for assignment in assignments:
            rng.shuffle(assignment)
        _verify_constrained_assignments(
            assignments,
            participant_category_targets,
            grade_targets,
            responses_per_model,
            question_minimum_occurrences,
            question_maximum_occurrences,
        )
        return assignments

    raise RuntimeError(
        "Could not find an assignment satisfying all constrained-sampling requirements after 120 attempts. "
        "Review the plan targets, decider policy, and source-grade coverage."
    )


def _verify_constrained_assignments(
    assignments: list[list[AssignmentItem]],
    participant_category_targets: list[dict[str, int]],
    grade_targets: dict[str, int],
    responses_per_model: int | None,
    question_minimum_occurrences: dict[int, int],
    question_maximum_occurrences: dict[int, int],
) -> None:
    selected = [item for assignment in assignments for item in assignment]
    if len({item.id for item in selected}) != len(selected):
        raise RuntimeError("Constrained sampling produced duplicate response items.")
    if Counter(item.sampling_grade for item in selected) != Counter(grade_targets):
        raise RuntimeError("Constrained sampling did not meet the requested grade targets.")
    question_counts = Counter(item.question_id for item in selected)
    required_questions = {question_id for question_id, minimum in question_minimum_occurrences.items() if minimum > 0}
    if not required_questions <= set(question_counts):
        raise RuntimeError("Constrained sampling did not cover every required question.")
    if any(
        question_counts.get(question_id, 0) < minimum
        or question_counts.get(question_id, 0) > question_maximum_occurrences[question_id]
        for question_id, minimum in question_minimum_occurrences.items()
    ):
        raise RuntimeError("Constrained sampling did not meet question occurrence limits.")
    for participant, assignment in enumerate(assignments):
        if len({item.question_id for item in assignment}) != len(assignment):
            raise RuntimeError("Constrained sampling assigned a repeated question to one participant.")
        if responses_per_model is not None:
            expected_models = Counter({model: responses_per_model for model in {item.model for item in selected}})
            if Counter(item.model for item in assignment) != expected_models:
                raise RuntimeError("Constrained sampling did not meet per-participant model quotas.")
        if Counter(item.category for item in assignment) != Counter(participant_category_targets[participant]):
            raise RuntimeError("Constrained sampling did not meet per-participant category targets.")

def question_pool_from_grading(assignments: list[list[AssignmentItem]]) -> set[int]:
    return {item.question_id for assignment in assignments for item in assignment}


def counts_by_question(assignments: list[list[AssignmentItem]]) -> Counter:
    return Counter(item.question_id for assignment in assignments for item in assignment)


def assign_single_model_topup(
    items: list[AssignmentItem],
    participant_category_targets: list[dict[str, int]],
    grade_targets: dict[str, int],
    question_assignment_counts: Counter[int],
    rng: random.Random,
    *,
    include_all_strata: Iterable[str] = (),
) -> list[list[AssignmentItem]]:
    """Sample one new model's responses with exact strata/categories and history-aware coverage.

    A response pair can be human-graded only once, so all selected question IDs are unique.
    Within each required grade/category cell, questions with fewer prior human assignments are selected first.
    """
    participant_count = len(participant_category_targets)
    if not participant_count:
        raise ValueError("Top-up sampling requires at least one participant category target.")
    if not items or any(item.model is None for item in items):
        raise ValueError("Top-up sampling requires response items with a model.")
    if len({item.model for item in items}) != 1:
        raise ValueError("A single top-up batch must contain exactly one candidate model.")
    if len({item.id for item in items}) != len(items) or len({item.question_id for item in items}) != len(items):
        raise ValueError("A single-model top-up requires one unique response per question.")
    if any(sum(int(value) for value in target.values()) <= 0 for target in participant_category_targets):
        raise ValueError("Each top-up participant must receive at least one task.")
    if not grade_targets or set(grade_targets) - VALID_SAMPLING_GRADES:
        raise ValueError("Top-up grade targets contain an unknown sampling stratum.")
    if any(int(value) < 0 for value in grade_targets.values()):
        raise ValueError("Top-up grade targets may not be negative.")

    total_tasks = sum(sum(int(value) for value in target.values()) for target in participant_category_targets)
    if sum(int(value) for value in grade_targets.values()) != total_tasks:
        raise ValueError("Top-up grade targets must sum to the total requested tasks.")
    category_totals = Counter()
    for target in participant_category_targets:
        category_totals.update({category: int(value) for category, value in target.items()})

    eligible = [item for item in items if item.sampling_grade in grade_targets]
    by_grade_category: dict[tuple[str, str], list[AssignmentItem]] = defaultdict(list)
    for item in eligible:
        by_grade_category[(str(item.sampling_grade), item.category)].append(item)
    for bucket in by_grade_category.values():
        rng.shuffle(bucket)
        bucket.sort(key=lambda item: question_assignment_counts[item.question_id])

    include_all = set(include_all_strata)
    if include_all - set(grade_targets):
        raise ValueError("Top-up required strata must appear in the grade targets.")
    selected: list[AssignmentItem] = []
    selected_ids: set[str] = set()
    remaining_grade = Counter({grade: int(count) for grade, count in grade_targets.items()})
    remaining_category = Counter(category_totals)
    for stratum in include_all:
        required = [item for item in eligible if item.sampling_grade == stratum]
        if len(required) != remaining_grade[stratum]:
            raise ValueError(
                f"Top-up required stratum '{stratum}' must include every available item: "
                f"expected target {len(required)}, got {remaining_grade[stratum]}."
            )
        for item in required:
            if remaining_category[item.category] <= 0:
                raise ValueError(f"Top-up category quota cannot accommodate required stratum '{stratum}'.")
            selected.append(item)
            selected_ids.add(item.id)
            remaining_grade[stratum] -= 1
            remaining_category[item.category] -= 1

    # Treat every remaining requested stratum the same way here; callers may
    # still use ``include_all_strata`` when every available item in a stratum
    # must be selected.
    grades = [grade for grade in sorted(remaining_grade) if remaining_grade[grade] > 0]
    categories = sorted(category for category, count in remaining_category.items() if count > 0)
    available = {
        (grade, category): sum(
            item.id not in selected_ids for item in by_grade_category.get((grade, category), [])
        )
        for grade in grades
        for category in categories
    }

    @lru_cache(maxsize=None)
    def solve(grade_index: int, category_index: int, grade_left: int, category_left: tuple[int, ...]) -> tuple[int, ...] | None:
        if grade_index == len(grades):
            return () if not any(category_left) else None
        if category_index == len(categories):
            if grade_left:
                return None
            next_left = remaining_grade[grades[grade_index + 1]] if grade_index + 1 < len(grades) else 0
            return solve(grade_index + 1, 0, next_left, category_left)
        grade = grades[grade_index]
        category = categories[category_index]
        max_here = min(grade_left, category_left[category_index], available[(grade, category)])
        min_here = max(0, grade_left - sum(category_left[category_index + 1:]))
        for count in range(max_here, min_here - 1, -1):
            next_categories = list(category_left)
            next_categories[category_index] -= count
            result = solve(grade_index, category_index + 1, grade_left - count, tuple(next_categories))
            if result is not None:
                return (count,) + result
        return None

    if grades:
        solution = solve(0, 0, remaining_grade[grades[0]], tuple(remaining_category[category] for category in categories))
        if solution is None:
            raise RuntimeError("No feasible grade-by-category allocation exists for this top-up batch.")
        cell_counts: dict[tuple[str, str], int] = {}
        index = 0
        for grade in grades:
            for category in categories:
                cell_counts[(grade, category)] = solution[index]
                index += 1
        for (grade, category), count in cell_counts.items():
            selected.extend(by_grade_category[(grade, category)][:count])

    if len(selected) != total_tasks or Counter(item.sampling_grade for item in selected) != Counter(grade_targets):
        raise RuntimeError("Top-up sampling did not meet its requested grade targets.")
    if Counter(item.category for item in selected) != category_totals:
        raise RuntimeError("Top-up sampling did not meet its requested category targets.")
    if len({item.question_id for item in selected}) != len(selected):
        raise RuntimeError("Top-up sampling selected the same question more than once.")

    assignments: list[list[AssignmentItem]] = [[] for _ in range(participant_count)]
    for category in categories:
        bucket = [item for item in selected if item.category == category]
        rng.shuffle(bucket)
        offset = 0
        for participant, target in enumerate(participant_category_targets):
            count = int(target.get(category, 0))
            assignments[participant].extend(bucket[offset:offset + count])
            offset += count
    for assignment in assignments:
        rng.shuffle(assignment)
    if any(Counter(item.category for item in assignment) != Counter(participant_category_targets[index]) for index, assignment in enumerate(assignments)):
        raise RuntimeError("Top-up sampling did not meet per-participant category targets.")
    return assignments
