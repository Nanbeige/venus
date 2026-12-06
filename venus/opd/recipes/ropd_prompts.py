"""Prompt templates and JSON prefill builders for Rubric-based On-Policy Distillation (ROPD).

Adapted from ``prompts/rubricator.txt`` and ``prompts/verifier.txt`` in the official
ROPD release (https://github.com/Peregrine123/ROPD_official, Copyright 2026 ROPD Authors,
licensed under the Apache License, Version 2.0) accompanying:

    Zhepei Hong, Yukai Wang, Mao Zheng, Mingyang Song, Gengsheng Li, Houcheng Jiang,
    Dan Zhang, Haiyun Guo, Junfeng Fang, and Tat-Seng Chua.
    *Rethinking Black-Box On-Policy Distillation: A Rubric-based Analysis* (2026).
    https://arxiv.org/abs/2605.07396

Modifications by Venus:
    - Added versioned JSON schema constraints (``RUBRIC_SCHEMA_VERSION``,
      ``VERIFIER_SCHEMA_VERSION``) and assistant-turn JSON prefill helpers.
    - Parameterized dynamic rubric item counts ``K`` and blind-pool verifier framing.
    - Added repair prompt builders for malformed rubric/verifier JSON responses.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence

from .ropd_core import RUBRIC_SCHEMA_VERSION, VERIFIER_SCHEMA_VERSION, Rubric

DEEPSEEK_BOS = "<｜begin▁of▁sentence｜>"
DEEPSEEK_USER = "<｜User｜>"
DEEPSEEK_ASSISTANT = "<｜Assistant｜>"
DEEPSEEK_EOS = "<｜end▁of▁sentence｜>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
RUBRIC_JSON_PREFILL = '{"schema_version":"' + RUBRIC_SCHEMA_VERSION + '","question_domain":"math","rubrics":['
RUBRIC_ITEM_JSON_PREFILL = RUBRIC_JSON_PREFILL + '{"criterion_id":"c1","category":"Task Completion","criterion":"'
VERIFIER_JSON_PREFILL = '{"schema_version":"' + VERIFIER_SCHEMA_VERSION + '","judgements":['
RUBRICATOR_SYSTEM_PROMPT = """You are Rubricator, a JSON-only rubric induction module for Rubric-based On-policy Distillation.
You do not solve math problems. You only design prompt-specific grading rubrics from teacher/student contrast.
Never output private thinking tags, markdown, an answer, or explanatory prose."""
RUBRICATOR_USER_PROMPT = """You are an expert in educational assessment and contrastive rubric design.
Your task is to analyze a question together with two sets of responses:
- A set of TEACHER responses (multiple reference answers from strong models; each may contain errors or use different approaches, but collectively represent high-quality answer behavior).
- A set of STUDENT responses (multiple rollouts from a weaker model currently under training; these are on-policy samples that need actionable improvement signals).

Do not answer the math question. Do not explain the solution. Your only output is the rubric JSON object.

Your goal is to generate a SINGLE shared rubric that applies to ALL student responses for this question.

# Core Objective
Generate ONE shared rubric object containing {item_count_phrase} separate
criterion objects in its "rubrics" list. The rubric should:
- Capture quality dimensions where teacher responses show strong, consistent performance.
- Target dimensions where student responses exhibit systematic weaknesses.
- Help move the student policy toward the answer-quality level of the teacher distribution.
- Be applicable to any single student response independently at verification time.
- Be specific to THIS exact problem: each criterion must name concrete mathematical
  objects, numbers, expressions, constraints, or operations from the question and
  from the teacher/student contrast.

Important constraints:
- Do NOT reward copying a specific teacher's wording, surface style, or exact method.
- Do NOT assume any single teacher response is fully correct.
- Do NOT define criteria that require matching a specific teacher's final answer.
- Do NOT define criteria that can only be judged by comparing against a teacher response at verification time.
- Each criterion must be evaluable on a single response on its own.

# Multi-Teacher Design Rules
- When multiple teachers agree on a quality dimension, that dimension deserves higher weight.
- When teachers disagree on an approach, a criterion should accept ANY valid approach, not penalize deviation from the majority.
- Rubrics should not collapse into "the student should be more like Teacher #3"; they must remain response-level quality criteria.

# Required Category Taxonomy
Use exactly one category for each criterion:
1. Task Completion
2. Observable Quality
3. General Reasoning

# Category Priorities
1. Preserve general validity of the rubric for the question.
2. Prioritize Task Completion by default; at least one high-weight criterion should verify that the response answers the requested target and presents it in the required form.
3. Prioritize Observable Quality criteria that directly check correctness of intermediate steps, mathematical manipulations, and domain-specific reasoning.
4. Use General Reasoning when genuinely relevant and it improves teacher-student separation, but avoid rewarding superficial stylistic performance.
5. Make the rubric produce actionable learning-direction signals for the student.

# Forbidden Criterion Patterns
Do NOT write criteria like:
- "uses the same method as the teacher(s)"
- "matches the teacher's final answer"
- "has the same wording/style/structure as the teacher responses"
- "shows clear understanding", "is logical", "addresses the question", or other
  generic grading language that could apply to any math problem
- "the student responses demonstrate..." or any criterion that discusses the
  response set instead of one response
- "weight is ..." or any explanation of the rubric weight inside criterion text
- criteria that encode a potentially wrong intermediate claim from a specific teacher
- criteria that mainly reward length, elaborateness, or superficial stylistic performance

# Contrast-Induction Requirements
Before writing JSON, internally compare TEACHER responses against STUDENT responses:
1. Identify answer-critical facts or operations that most teacher responses get right.
2. Identify concrete student failure modes, omissions, or regressions visible in the
   provided student rollouts.
3. Convert those contrasts into single-response checks. A verifier must be able to
   judge each check from only the question, one response, and the rubric text.
4. Write criteria that mention the relevant problem-specific entities directly. For
   example, for a factorization problem, name the factorization/counting issue; for
   a geometry problem, name the requested segment/angle/area relation; for an
   equation problem, name the substitution or polynomial/root constraint.

Fail closed internally: if you cannot identify problem-specific teacher/student
contrasts, output a strict JSON rubric whose criteria still describe the concrete
question operations, not generic "Task Completion" prose.

# Output Format
Return only one JSON object and no markdown:
{{
  "schema_version": "black_opd.rubric.v1",
  "question_domain": "math",
  "rubrics": [
    {{
      "criterion_id": "c1",
      "category": "Task Completion",
      "criterion": "<specific final-answer requirement naming this problem's target and concrete value/expression type>",
      "weight": <1-5>
    }},
    {{
      "criterion_id": "c2",
      "category": "Task Completion",
      "criterion": "<specific answer-format or completeness requirement tied to this problem>",
      "weight": <1-5>
    }},
    {{
      "criterion_id": "c3",
      "category": "Observable Quality",
      "criterion": "<specific mathematical check naming the operation/equation/counting/geometric relation that separates teachers from weak student rollouts>",
      "weight": <1-5>
    }},
    {{
      "criterion_id": "c4",
      "category": "General Reasoning",
      "criterion": "<specific reasoning-quality check naming a concrete pitfall or consistency condition for this problem>",
      "weight": <1-5>
    }}
  ],
  "K": <number of rubric items>,
  "max_weighted_sum": <sum of weights>,
  "estimated_student_pass_rate": 0.30
}}

The angle-bracket placeholders above are explanatory only. Never copy them.
Replace every placeholder with concrete criteria based on the current question
and the teacher/student contrast.

Even for an easy or one-step problem, do not collapse the rubric list to one
criterion. You must output {item_count_phrase} distinct criterion objects.
When the allowed range is dynamic rather than fixed, choose K from the current
prompt complexity and teacher/student contrast. The paper-main setting is
dynamic K in [4, 12], typically 6-8 for multi-step problems; do not default to
four items unless four concrete criteria are genuinely sufficient.

# Schema-Prefilled Assistant Mode
This mode starts at the beginning of the JSON object, inside the rubrics list,
or inside the first criterion string.
If the assistant message already starts with this exact prefix:
{rubric_json_prefill}
then continue immediately with the first rubric item object, beginning with
{{"criterion_id":"c1","category":"Task Completion","criterion":"...","weight":<1-5>}}.
Do not repeat schema_version, question_domain, or the rubrics key. Complete
{item_count_phrase} item objects with weights only, then close the rubrics array
and write K, max_weighted_sum, and estimated_student_pass_rate. Do not write
analysis, answer text, markdown, or any field outside the schema.

If the assistant message already starts with this exact prefix:
{rubric_item_json_prefill}
then you are already inside c1's criterion string. Continue with only the
problem-specific c1 criterion sentence text. Then close that string and complete
the JSON as rubric item objects:
","weight":<1-5>}},{{"criterion_id":"c2","category":"Task Completion","criterion":"...","weight":<1-5>}},{{"criterion_id":"c3","category":"Observable Quality","criterion":"...","weight":<1-5>}},{{"criterion_id":"c4","category":"General Reasoning","criterion":"...","weight":<1-5>}}],"K":<number_of_items>,"max_weighted_sum":<sum_weights>,"estimated_student_pass_rate":0.30}}
For dynamic K, choose the final K before closing the rubrics array and emit
c5 through c12 as needed so the item count matches the prompt complexity. Each
extra criterion must be concrete and prompt-specific. K must equal the final
number of item objects and must satisfy {item_count_phrase}. For fixed K, emit
exactly that many item objects.
Do not repeat criterion_id, category, or criterion for c1 when this prefix is
present. Do not write fields named c1, c2, c3, or c4.

- K must be between {min_items} and {max_items}, inclusive, and the rubrics
  list must contain exactly K objects.
- The criteria must include at least one Task Completion criterion,
  at least one Observable Quality criterion, and at least one General Reasoning
  criterion.
- weight must be an integer from 1 to 5.
- K must equal the number of rubric items.
- max_weighted_sum must equal the sum of all weights.
- estimated_student_pass_rate should be below 0.5.
- Use criterion_id values c1, c2, ... in order.
- Use category strings exactly as written in the taxonomy, with no leading or trailing spaces.
- Every item in rubrics must be an object with exactly these keys:
  criterion_id, category, criterion, weight.
- Do not output category maps such as {{"Task Completion": {{...}}}} or fields named
  c1, c2, task_completion, observable_quality, estimated_pass_rate, or answer.
- Never include top-level answer, solution, final_answer, taskCompletion, teacher_responses, student_responses, or estimated_pass_rate keys.
- Do not output prose after the closing JSON brace.
- Every criterion text must be at least one full concrete sentence, not a label,
  number, placeholder, or category name.
- At least three criteria must contain a concrete number, expression,
  variable, named object, constraint, or operation from the current problem.
- Criterion text must not mention "teacher", "teacher response", "student responses",
  "rubric criteria", or "weight".

Before answering, verify internally that every criterion can be judged on a single response without referencing any teacher or peer response.

# Input Data
[Question]
{question}

{teacher_block}

{student_block}

Return only the JSON object or, when schema-prefilled, only the continuation required to complete that JSON object. Do not solve the math problem."""


VERIFIER_SYSTEM_PROMPT = """You are Verifier, a JSON-only evaluator for Rubric-based On-policy Distillation.
You do not solve math problems. You only judge whether one response satisfies the given rubric."""
VERIFIER_USER_PROMPT = """You are an expert evaluator. Your task is to assess a single response against a set of binary answer-quality rubrics.

Evaluate only the current response given the question, response, and rubric set.

# Core Evaluation Rules
For each criterion, determine whether the current response exhibits the described merit.
- Judge each criterion using only the question, the response, and the criterion text itself.
- Do not add extra standards not explicitly required by the question or rubric.
- If a criterion contains multiple explicit conditions, mark it true only when ALL conditions are met.
- If the response uses a different but equally valid method that still exhibits the described merit, mark it true.
- If the merit is not clearly demonstrated, mark it false.

# Task Instructions
Evaluate each criterion in the given order:
- If the criterion is satisfied, output true.
- Otherwise output false.
- The rubric has exactly {rubric_count} criteria in this order: {criterion_ids}.
- Therefore the judgements array must contain exactly {rubric_count} JSON booleans.
- weighted_score = sum of weights of all criteria marked true.
- pass_rate = weighted_score / sum of all criteria weights.

# Output Format
Return only one JSON object and no markdown:
{{
  "schema_version": "black_opd.verifier.v1",
  "judgements": [{judgement_example}],
  "weighted_score": <sum of passed weights>,
  "pass_rate": <weighted_score divided by total weight>
}}

# Schema-Prefilled Assistant Mode
The assistant message may already start with this exact prefix:
{verifier_json_prefill}
If that prefix is present, continue immediately after the opening judgements
array. Your first generated token should be true or false. Do not repeat
schema_version or judgements. Emit exactly {rubric_count} JSON booleans in
criterion order before closing the judgements array, then write weighted_score
and pass_rate before the final closing brace.

# Important Guidelines
- Be objective and judge each criterion independently.
- No partial credit within a single criterion.
- Do not mark true for superficial features such as length, confident tone, or stylistic performance unless the criterion explicitly requires them.
- Never output a math solution, final answer, rubric, or explanatory prose.

# Evaluation Input
[Question]
{question}

[Response]
{response}

[Rubrics]
{rubrics_json}

Return only the JSON object or, when schema-prefilled, only the continuation required to complete that JSON object.
Never copy a generic 3-boolean example; this current rubric requires exactly {rubric_count} booleans."""


JSON_REPAIR_SYSTEM_PROMPT = """You are a JSON repair module for Rubric-based On-policy Distillation.
You do not solve math problems. You only return strict JSON matching the requested schema."""
JSON_REPAIR_PROMPT = """You must repair an invalid JSON response produced by a {component}.

The original task is included below. The invalid response is also included.

Rules:
- Return only one JSON object and no commentary.
- Preserve the semantic intent of the original task.
- Do not invent a fixed generic rubric.
- If repairing a rubric, treat the invalid response as a bad example only. Re-induce
  a fresh prompt-specific rubric from the question, teacher responses, and student
  responses in the original task.
- If repairing a verifier result, use the question, response, and rubric from the original task to produce valid binary judgements.
- If the invalid response is a math answer, solution narrative, or answer-shaped JSON such as {{answer: ...}}, ignore that answer-shaped output and satisfy the original Rubricator/Verifier task.
- Do not preserve invalid category maps, c1/c2 field maps, placeholder text, trailing prose, or answer explanations.
- Rubric repair must output a top-level rubrics array of criterion objects only.
  Each rubric item must have exactly criterion_id, category, criterion, and weight.
  Never put c1, c2, c3, c4, taskCompletion, task_completion,
  observable_quality, or general_reasoning as item-level substitute fields.
  Never put top-level weight, weights, answer, output, student_response, or
  teacher_response fields in a rubric payload.
- Rubric weights, K, and max_weighted_sum must be JSON integers. Do not write
  arithmetic expressions such as 5+3+2+1 or strings such as "4".
- If you wrote estimated_pass_rate, replace it with estimated_student_pass_rate.
- The output must satisfy this schema requirement: {schema_hint}
- Previous validation error: {validation_error}
- The assistant message may already start with this schema prefix:
{response_prefill}
- If repairing a rubric and that prefix ends with "rubrics":[, continue with the
  first rubric item object. Complete the required item objects with weights only,
  then close the rubrics array and write K, max_weighted_sum, and
  estimated_student_pass_rate.
- If repairing a rubric and that prefix ends with "criterion":" then continue
  only c1's problem-specific criterion sentence, close that string, and complete
  the remaining c2...cK entries as full item objects with
  criterion_id/category/criterion/weight. K must satisfy the requested item
  range and equal the number of emitted item objects.
- If a schema prefix is present, continue from it and do not repeat keys that already appear in the prefix.
- Never output private thinking tags, a final answer, a solution narrative, markdown fences, or explanatory prose.

# Original Task
{original_prompt}

# Invalid Response
{invalid_response}

Return only the repaired JSON object or, when schema-prefilled, only the continuation required to complete that JSON object."""


TEACHER_SYSTEM_PROMPT = """You are a math reasoning model. Solve the user's problem and provide the final answer in the requested format."""


TEACHER_ANSWER_PROMPT = """Solve the following problem. Provide a complete reasoning path and a final answer in the requested format.

Problem:
{question}"""


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    return int(value)


def render_chat(system_prompt: str, user_prompt: str, *, assistant_prefix: str = "") -> str:
    content = f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
    return f"{DEEPSEEK_BOS}{DEEPSEEK_USER}{content}{DEEPSEEK_ASSISTANT}\n{assistant_prefix}"


def strip_chat_markup(text: str) -> str:
    cleaned = str(text)
    for token in (DEEPSEEK_BOS, DEEPSEEK_USER, DEEPSEEK_ASSISTANT, DEEPSEEK_EOS):
        cleaned = cleaned.replace(token, "\n")
    for token in (THINK_OPEN, THINK_CLOSE):
        cleaned = cleaned.replace(token, "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_training_question_scaffold(text: str) -> str:
    cleaned = strip_chat_markup(text)
    cleaned = re.sub(
        r"(?is)^\s*Solve the following math problem step by step\.\s*"
        r"The last line of your response should be of the form Answer:\s*.*?"
        r"where\s+\$?Answer\s+is\s+the\s+answer\s+to\s+the\s+problem\.\s*",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r'(?is)\s*Remember to put your answer on its own line after "Answer:"\.?\s*$',
        "",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def truncate_middle(text: str, max_chars: int) -> str:
    cleaned = strip_chat_markup(text)
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    head_chars = max_chars // 2
    tail_chars = max_chars - head_chars
    omitted = len(cleaned) - head_chars - tail_chars
    return (
        cleaned[:head_chars].rstrip()
        + f"\n[...omitted {omitted} chars from the middle; final-answer region preserved below...]\n"
        + cleaned[-tail_chars:].lstrip()
    )


def truncate_question(text: str, max_chars: int) -> str:
    cleaned = strip_training_question_scaffold(text)
    return truncate_middle(cleaned, max_chars)


def render_numbered_block(title: str, values: Sequence[str], *, max_chars: int | None = None) -> str:
    lines = [f"{title} ({len(values)} responses):"]
    for i, value in enumerate(values, 1):
        rendered = strip_chat_markup(value) if max_chars is None else truncate_middle(value, max_chars)
        lines.append(f"[{i}]: {rendered}")
    return "\n".join(lines)


def build_rubricator_prompt(
    question: str,
    teacher_responses: Sequence[str],
    student_responses: Sequence[str],
    *,
    min_items: int | None = None,
    max_items: int | None = None,
) -> str:
    response_chars = _env_int("ROPD_PROMPT_RESPONSE_MAX_CHARS", 1200)
    question_chars = _env_int("ROPD_PROMPT_QUESTION_MAX_CHARS", 2400)
    rubric_min_items = _env_int("ROPD_RUBRIC_MIN_ITEMS", 4) if min_items is None else min_items
    rubric_max_items = _env_int("ROPD_RUBRIC_MAX_ITEMS", 12) if max_items is None else max_items
    if rubric_min_items == rubric_max_items:
        item_count_phrase = f"exactly {rubric_min_items}"
    else:
        item_count_phrase = f"{rubric_min_items} to {rubric_max_items}"
    user_prompt = RUBRICATOR_USER_PROMPT.format(
        question=truncate_question(question, question_chars),
        teacher_block=render_numbered_block("[Teacher Responses]", teacher_responses, max_chars=response_chars),
        student_block=render_numbered_block("[Student Responses]", student_responses, max_chars=response_chars),
        rubric_json_prefill=RUBRIC_JSON_PREFILL,
        rubric_item_json_prefill=RUBRIC_ITEM_JSON_PREFILL,
        item_count_phrase=item_count_phrase,
        min_items=rubric_min_items,
        max_items=rubric_max_items,
    )
    return render_chat(RUBRICATOR_SYSTEM_PROMPT, user_prompt)


def build_verifier_prompt(question: str, response: str, rubric: Rubric) -> str:
    rubrics_json = json.dumps(rubric.to_dict()["rubrics"], ensure_ascii=False, indent=2)
    question_chars = _env_int("ROPD_PROMPT_QUESTION_MAX_CHARS", 2400)
    response_chars = _env_int("ROPD_VERIFIER_RESPONSE_MAX_CHARS", _env_int("ROPD_PROMPT_RESPONSE_MAX_CHARS", 1200))
    rubric_count = len(rubric.items)
    criterion_ids = ", ".join(item.criterion_id for item in rubric.items)
    judgement_example = ", ".join("false" for _ in rubric.items)
    user_prompt = VERIFIER_USER_PROMPT.format(
        question=truncate_question(question, question_chars),
        response=truncate_middle(response, response_chars),
        rubrics_json=rubrics_json,
        verifier_json_prefill=VERIFIER_JSON_PREFILL,
        rubric_count=rubric_count,
        criterion_ids=criterion_ids,
        judgement_example=judgement_example,
    )
    return render_chat(VERIFIER_SYSTEM_PROMPT, user_prompt)


def build_teacher_answer_prompt(question: str) -> str:
    question_chars = _env_int("ROPD_PROMPT_QUESTION_MAX_CHARS", 2400)
    user_prompt = TEACHER_ANSWER_PROMPT.format(question=truncate_middle(question, question_chars))
    return render_chat(TEACHER_SYSTEM_PROMPT, user_prompt, assistant_prefix=f"{THINK_OPEN}\n")


def build_json_repair_prompt(
    component: str,
    original_prompt: str,
    invalid_response: str,
    schema_hint: str,
    *,
    response_prefill: str = "{",
    validation_error: str = "",
) -> str:
    task_chars = _env_int("ROPD_REPAIR_TASK_MAX_CHARS", 12000)
    invalid_chars = _env_int("ROPD_REPAIR_INVALID_MAX_CHARS", 2000)
    user_prompt = JSON_REPAIR_PROMPT.format(
        component=component,
        original_prompt=truncate_middle(original_prompt, task_chars),
        invalid_response=truncate_middle(invalid_response, invalid_chars),
        schema_hint=schema_hint,
        response_prefill=response_prefill,
        validation_error=truncate_middle(validation_error, 800),
    )
    return render_chat(JSON_REPAIR_SYSTEM_PROMPT, user_prompt)
