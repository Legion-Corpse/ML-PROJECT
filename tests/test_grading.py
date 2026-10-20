import pytest

from cascade_shift.grading import (
    canonical, clean_prediction, contains_match, exact_match, grade, list_match, normalize_answer,
)


def test_normalize_strips_articles_punctuation_case_accents():
    assert normalize_answer("The Nile!") == "nile"
    assert normalize_answer("  Beyoncé  Knowles ") == "beyonce knowles"
    assert normalize_answer("U.S.A.") == "usa"
    assert normalize_answer("O'Brien") == normalize_answer("OBrien")
    assert normalize_answer("Jean-Paul Sartre") == "jean paul sartre"
    assert normalize_answer("an apple, a day") == "apple day"
    assert normalize_answer("“Hamlet”") == "hamlet"


def test_clean_prediction():
    assert clean_prediction("Answer: Paris\nExplanation...") == "Paris"
    assert clean_prediction("  'Jane Austen'  ") == "Jane Austen"
    assert clean_prediction("**Mars**") == "Mars"
    assert clean_prediction("A-ha") == "A-ha"  # not mistaken for an "A:" prefix
    assert clean_prediction("") == ""


def test_exact_match_over_aliases():
    assert exact_match("the nile", ["Nile", "River Nile"])
    assert exact_match("River Nile.", ["Nile", "River Nile"])
    assert not exact_match("Amazon", ["Nile"])
    assert not exact_match("", ["Nile"])


def test_contains_match_whole_words_and_length_limit():
    golds = ["Nile"]
    assert contains_match("the river Nile", golds)
    assert not contains_match("Nilesh", golds)  # whole words only
    assert not contains_match("it might be the Nile but I am not completely certain", golds)  # > 5 extra words
    assert contains_match("1989", ["1989"])
    assert contains_match("in 1989", ["1989"])


def test_grade_flags_ambiguous_only_when_rules_disagree():
    g = grade("River Nile", ["Nile"])
    assert (g["em"], g["contains"], g["correct"], g["ambiguous"]) == (False, True, True, True)
    g = grade("Nile", ["Nile"])
    assert g["em"] and g["contains"] and g["correct"] and not g["ambiguous"]
    g = grade("Amazon", ["Nile"])
    assert not g["correct"] and not g["ambiguous"]


def test_empty_gold_aliases_are_ignored():
    assert not exact_match("", ["", "  "])
    assert exact_match("x", ["", "X"])


def test_containment_rejects_negation_and_alternatives():
    assert not contains_match("not Mars", ["Mars"])
    assert not contains_match("Paris or London", ["Paris"])
    assert not contains_match("Paris, London", ["Paris"])
    assert contains_match("planet Mars", ["Mars"])
    assert contains_match("Trinidad or Tobago", ["Trinidad or Tobago"])  # hedge word inside the alias


# ---- refinements after the pilot-1 audit (docs/pilot_audit_labels.csv): each case below is a real audited row

@pytest.mark.parametrize("question, golds, pred", [
    ("How many players are in the club in which Stephen Curry became part of in the 2015-2016 NBA season?",
     ["seven"], "7"),
    ("How was Tiger Pataudi related to Iftikhar Ali Khan Pataudi?", ["His son"], "Son"),
    ("who stars in the 50 shades of grey movie",
     ["Jennifer Ehle", "Jamie Dornan", "Dakota Johnson", "Marcia Gay Harden"], "Jamie Dornan, Dakota Johnson"),
    ("Who is the father of Edward I of Portugal?", ["John I of Portugal", "João I de Portugal"],
     "Edward I of Portugal was the son of King John I of Portugal."),
    ("By what are skeletal muscles attached to bones?", ["tendons"], "Muscles are attached to bones by tendons."),
    ("The rate of a reaction can be expressed either in terms of the decrease in the amount of what or the "
     "increase in the amount of a product per unit time?", ["reactant"], "reactants"),
])
def test_refinements_accept_audited_false_negatives(question, golds, pred):
    g = grade(pred, golds, question)
    assert g["correct"] and g["relaxed"] and g["ambiguous"]  # accepted, and sent to the manual audit


@pytest.mark.parametrize("question, golds, pred", [
    ("What is the capital of France?", ["Paris"], "Paris, London"),
    ("What is the capital of France?", ["Paris"], "Paris and London"),
    ("What is the capital of France?", ["Paris"], "Paris & London"),
    ("What is the capital of France?", ["Paris"], "Paris + London"),
    ("What is the capital of France?", ["Paris"], "Paris or London"),
    ("Which planet is red?", ["Mars"], "not Mars"),
    ("who was involved in the ww1 christmas truce", ["French", "British", "German"],
     "No one was involved in the WW1 Christmas Truce."),
    ("Which Ballet was formerly known by which name?", ["The Kirov Ballet"],
     "The Mariinsky Ballet was formerly known as the Mariinsky Theatre."),
    ("Was Suzanne Chun Oakland a member of the upper or lower chamber?", ["lower chamber"], "Upper"),
    ("How many players are on a team?", ["seven"], "seventeen"),
    ("How many players are on a team?", ["7"], "17"),
    ("Which decade?", ["1950s"], "1950"),
    ("Name the film", ["Her"], "Her"),
])
def test_refinements_keep_wrong_answers_wrong(question, golds, pred):
    g = grade(pred, golds, question)
    assert g["correct"] == (pred == "Her")  # only the exact "Her" is right


def test_canonical_forms():
    assert canonical("Seven") == "7" and canonical("His son") == "son" and canonical("Her") == "her"
    assert canonical("reactants") == "reactant" and canonical("glass") == "glass" and canonical("1950s") == "1950s"
    assert list_match("Paris, London", ["Paris", "London"]) and not list_match("Paris", ["Paris"])


@pytest.mark.xfail(strict=False, reason="known limits of the grader, found in the pilot-1 audit (paraphrases)")
@pytest.mark.parametrize("golds, pred", [
    (["Catholic Church"], "Catholic"), (["study of extinct plants"], "Study of ancient plants"),
    (["heterotrophs"], "Consumers"), (["waste product"], "excess waste"), (["~2500 ml/day"], "About 2-3 liters"),
])
def test_known_paraphrase_limits(golds, pred):
    assert grade(pred, golds, "q")["correct"]


def test_and_inside_the_alias_is_not_a_list_marker():
    assert grade("Trinidad and Tobago", ["Trinidad and Tobago"], "q")["correct"]
    assert grade("The island nation of Trinidad and Tobago", ["Trinidad and Tobago"], "q")["correct"]
