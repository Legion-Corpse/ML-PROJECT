import math

from cascade_shift.semantic_entropy import clusters, semantic_entropy


def test_equivalent_answers_share_a_cluster():
    assert clusters(["Paris", "paris.", "The city of Paris", "London", "London, England"]) == [[0, 1, 2], [3, 4]]


def test_entropy_values():
    assert semantic_entropy(["Mars"] * 5) == 0.0
    assert math.isclose(semantic_entropy(["a1", "b2", "c3", "d4"]), math.log(4))
    assert semantic_entropy(["", "", "x"]) > 0
