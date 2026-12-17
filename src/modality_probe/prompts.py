"""User-turn text for one item, setting and option order.

Layout (the same in every setting; only the input line and the media change):
  <input line>          benchmark instruction naming the input (modality noun swapped per setting) if the benchmark
                        has one, else the plain preamble PREAMBLE[setting]
  <question line>       the benchmark's question, verbatim (inside the benchmark's own frame, e.g. "Question: ...")
  <options>             one per line, lettered in the shown order, in the benchmark's option format
  <answer line>         the benchmark's official answer instruction if it has one, else ANSWER_MC / ANSWER_YN
The question text is never rewritten.

Styles (official wording, where used):
  default    no official instruction
  avbind     answer line of av-binding-diverse-v1's mcq_prompt (metadata.jsonl)
  fourball   answer line of the four-ball MCQ v3 handoff (dataset/mcq_protocol.json, mcq_questions.jsonl prompt)
  dave       question frame, "(A) ..." options and answer line of the DAVE dataset card's audio-visual alignment example
             (huggingface.co/datasets/gorjanradevski/dave, raw/README.md)
  dailyomni  instruction and answer line of Daily-Omni's test_model/Qwen2.5-Omni/testmodel.py (github.com/Lliar-liar/
             Daily-Omni); its {media_desc} slot is set per setting (its own values for av / v / a, "given question" for
             t). Its script pastes the Python list of choices after "Choices:"; here they are one "A. ..." per line.
"""
from __future__ import annotations

SETTINGS = ("t", "a", "v", "av")
PREAMBLE = {"av": "You are given a video with audio.", "v": "You are given a video.",
            "a": "You are given an audio clip.", "t": "You are given only the question."}
ANSWER_MC = "Answer with the option's letter."
ANSWER_YN = "Answer yes or no."
# Yes / no items are asked in several forms (the "orders" of a yes / no item): both word orders of two phrasings, so
# an answer tied to the first-named word or to one phrasing does not count as solved. Form 0 = ANSWER_YN.
YN_FORMS = ("Answer yes or no.", "Answer no or yes.", "Reply with yes or no.", "Reply with no or yes.")
LETTERS = "ABCDEFGH"


def _or_list(k: int) -> str:
    L = list(LETTERS[:k])
    return L[0] if k == 1 else ", ".join(L[:-1]) + ", or " + L[-1]


STYLES = {
    "default": {"head": None, "q": "{q}", "opts_header": None, "opt": "{L}. {o}", "answer": None},
    "fourball": {"head": None, "q": "{q}", "opts_header": None, "opt": "{L}. {o}",
                 "answer": "Reply with only one letter: {letters}."},
    "avbind": {"head": None, "q": "{q}", "opts_header": None, "opt": "{L}. {o}",
               "answer": "Reply with only the letter of the correct answer."},
    "dave": {"head": None, "q": "{q} Answer using one of the following options:", "opts_header": None,
             "opt": "({L}) {o}", "answer": "Answer only with the letter corresponding to the choice."},
    "dailyomni": {"head": ("Your task is to accurately answer multiple-choice questions based on the {media}.\n"
                           "Select the single most accurate answer from the given choices."),
                  "media": {"av": "given video and audio together", "v": "given video", "a": "given audio",
                            "t": "given question"},
                  "q": "Question: {q}", "opts_header": "Choices:", "opt": "{L}. {o}",
                  "answer": ("Your answer should be a capital letter representing your choice: {letters}. "
                             "Don't generate any other text.")},
}


def user_text(item: dict, setting: str, order: tuple[int, ...] | None) -> str:
    """item: question, options (list, MC) or [] (yes/no), fmt ("mc" | "yn"), style. order: shown option indices."""
    if setting not in SETTINGS:
        raise ValueError(setting)
    st = STYLES[item.get("style", "default")]
    head = st["head"].format(media=st["media"][setting]) if st["head"] else PREAMBLE[setting]
    lines = [head, st["q"].format(q=item["question"])]
    if item["fmt"] == "yn":  # order = (form index,); () = form 0
        lines.append(YN_FORMS[order[0] if order else 0])
        return "\n".join(lines)
    shown = [item["options"][j] for j in order]
    if st["opts_header"]:
        lines.append(st["opts_header"])
    lines += [st["opt"].format(L=LETTERS[s], o=o) for s, o in enumerate(shown)]
    lines.append(st["answer"].format(letters=_or_list(len(shown))) if st["answer"] else ANSWER_MC)
    return "\n".join(lines)
