from cascade_shift.grading import clean_prediction, contains_match, exact_match, grade, normalize_answer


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
    assert g == {"em": False, "contains": True, "correct": True, "ambiguous": True}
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
