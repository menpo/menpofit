import pytest

from menpofit.checks import check_multi_scale_param


def test_a_value_of_the_right_type_is_repeated_per_scale():
    assert check_multi_scale_param(3, (int,), "x", 2) == [2, 2, 2]


def test_a_list_of_the_right_length_is_kept():
    assert check_multi_scale_param(2, (int,), "x", [1, 2]) == [1, 2]


def test_a_value_that_is_neither_of_the_type_nor_iterable_is_a_value_error():
    # this used to be an AttributeError: collections.Iterable has not existed since Python 3.10
    with pytest.raises(ValueError, match="x must be in"):
        check_multi_scale_param(2, (int,), "x", 1.5)
