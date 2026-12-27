from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from klib.describe import cat_plot
from klib.describe import corr_interactive_plot
from klib.describe import corr_mat
from klib.describe import corr_plot
from klib.describe import dist_plot
from klib.describe import missingval_plot


class Test_corr_mat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_corr_df = pd.DataFrame(
            [[1, 0, 3, 4, "a"], [3, 4, 5, 6, "b"], [5, 4, 2, 1, "c"]],
            columns=["Col1", "Col2", "Col3", "Col4", "Col5"],
        )

        cls.data_corr_list = [1, 2, -3]
        cls.data_corr_target_series = pd.Series([1, 2, -3], name="Target Series")
        cls.data_corr_target_array = np.array([1, 2, -3])
        cls.data_corr_target_list = [1, 2, -3]

    def test_output_type(self):
        # Test conversion from pd.io.formats.style.Styler to pd.core.frame.DataFrame
        assert isinstance(
            type(corr_mat(self.data_corr_df)),
            type(pd.io.formats.style.Styler),
        )
        assert isinstance(
            type(corr_mat(self.data_corr_list)),
            type(pd.io.formats.style.Styler),
        )
        assert isinstance(
            type(corr_mat(self.data_corr_df, target="Col1")),
            type(pd.io.formats.style.Styler),
        )
        assert isinstance(
            type(corr_mat(self.data_corr_df, target=self.data_corr_target_series)),
            type(pd.io.formats.style.Styler),
        )
        assert isinstance(
            type(corr_mat(self.data_corr_df, target=self.data_corr_target_array)),
            type(pd.io.formats.style.Styler),
        )
        assert isinstance(
            type(corr_mat(self.data_corr_df, target=self.data_corr_target_list)),
            type(pd.io.formats.style.Styler),
        )

        assert isinstance(
            type(corr_mat(self.data_corr_df, colored=False)),
            type(pd.DataFrame),
        )
        assert isinstance(
            type(corr_mat(self.data_corr_list, colored=False)),
            type(pd.DataFrame),
        )
        assert isinstance(
            type(corr_mat(self.data_corr_df, target="Col1", colored=False)),
            type(pd.DataFrame),
        )
        assert isinstance(
            type(
                corr_mat(
                    self.data_corr_df,
                    target=self.data_corr_target_series,
                    colored=False,
                ),
            ),
            type(pd.DataFrame),
        )
        assert isinstance(
            type(
                corr_mat(
                    self.data_corr_df,
                    target=self.data_corr_target_array,
                    colored=False,
                ),
            ),
            type(pd.DataFrame),
        )
        assert isinstance(
            type(
                corr_mat(
                    self.data_corr_df,
                    target=self.data_corr_target_list,
                    colored=False,
                ),
            ),
            type(pd.DataFrame),
        )

    def test_output_shape(self):
        # Test for output dimensions
        assert (
            corr_mat(self.data_corr_df).data.shape[0] == corr_mat(self.data_corr_df).data.shape[1]
        )
        assert (
            corr_mat(self.data_corr_list).data.shape[0]
            == corr_mat(self.data_corr_list).data.shape[1]
        )
        assert corr_mat(self.data_corr_df, target="Col1", colored=False).shape == (3, 1)
        assert corr_mat(
            self.data_corr_df,
            target=self.data_corr_target_series,
            colored=False,
        ).shape == (4, 1)
        assert corr_mat(
            self.data_corr_df,
            target=self.data_corr_target_array,
            colored=False,
        ).shape == (4, 1)
        assert corr_mat(
            self.data_corr_df,
            target=self.data_corr_target_list,
            colored=False,
        ).shape == (4, 1)

    def test_target_index_alignment(self):
        # List/ndarray targets must be paired with rows positionally even when
        # `data` does not carry a default RangeIndex; a Series target is
        # aligned on index labels.
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3]}, index=[10, 11, 12, 13])

        for target in ([1, 2, 3, 4], np.array([1, 2, 3, 4])):
            corr = corr_mat(df, target=target, colored=False)
            assert np.allclose(corr.loc["a"], 1.0)
            assert np.allclose(corr.loc["b"], 0.6)

        # Series target carries the same labels in a permuted order, so label
        # alignment (index 10 -> 1, 11 -> 2, 12 -> 3, 13 -> 4) recovers the
        # target and reproduces the positional result above. Pairing the values
        # positionally instead would give corr(a) = -1.0, corr(b) = -0.6, so
        # this case fails if the series is not aligned on its index.
        series = pd.Series([4, 3, 2, 1], index=[13, 12, 11, 10], name="target")
        corr = corr_mat(df, target=series, colored=False)
        assert np.allclose(corr.loc["a"], 1.0)
        assert np.allclose(corr.loc["b"], 0.6)

    def test_target_length_mismatch(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3]}, index=[10, 11, 12, 13])
        with pytest.raises(ValueError, match="does not match"):
            corr_mat(df, target=[1, 2, 3], colored=False)

    def test_target_scalar_array(self):
        # A zero-dimensional ndarray cannot be paired with rows; raise the same
        # ValueError contract instead of an incidental TypeError from len().
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3]})
        with pytest.raises(ValueError, match="one-dimensional"):
            corr_mat(df, target=np.array(5), colored=False)


class Test_plots(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_cat_plot_smoke(self):
        data = pd.DataFrame(
            {
                "cat1": ["a", "b", "a", "c", "a", "b"],
                "cat2": ["x", "x", "y", "z", "z", "z"],
            },
        )

        assert cat_plot(data, figsize=(4, 4)) is not None

    def test_cat_plot_non_string_columns(self):
        values = [1, 2, 0, 10, 2, 1, 0, 1, 1, 10, 5, 5, 7]
        columns = {
            "bool": [value > 1 for value in values],
            "nullable_bool": pd.array([value > 1 for value in values], dtype="boolean"),
            "date": pd.Timestamp("2024-01-01") + pd.to_timedelta(values, unit="D"),
            "int_category": pd.Categorical(values),
            "mixed": pd.Series([*values[:-1], "a"], dtype="object"),
        }

        for name, column in columns.items():
            data = pd.DataFrame({name: column})
            axes = cat_plot(data, figsize=(4, 4)).figure.axes
            # The plot of the same values as strings is the reference
            expected = cat_plot(data.map(str), figsize=(4, 4)).figure.axes

            assert [bar.get_height() for bar in axes[0].patches] == [
                bar.get_height() for bar in expected[0].patches
            ]
            assert [label.get_text() for label in axes[0].get_xticklabels()] == [
                label.get_text() for label in expected[0].get_xticklabels()
            ]
            assert axes[1].texts[0].get_text() == expected[1].texts[0].get_text()
            np.testing.assert_array_equal(
                axes[2].collections[0].get_array(),
                expected[2].collections[0].get_array(),
            )
        plt.close("all")

    def test_corr_plot_smoke(self):
        data = pd.DataFrame(
            {
                "a": [1, 2, 3, 4, 5],
                "b": [2, 4, 6, 8, 10],
                "c": [5, 4, 3, 2, 1],
            },
        )

        assert corr_plot(data, figsize=(4, 4)) is not None

    def test_corr_plot_uses_existing_ax(self):
        data = pd.DataFrame(
            {
                "a": [1, 2, 3, 4, 5],
                "b": [2, 4, 6, 8, 10],
                "c": [5, 4, 3, 2, 1],
            },
        )
        _, ax = plt.subplots()

        assert corr_plot(data, ax=ax) is ax

    def test_corr_interactive_plot_smoke(self):
        data = pd.DataFrame(
            {
                "a": [1, 2, 3, 4, 5],
                "b": [2, 4, 6, 8, 10],
                "c": [5, 4, 3, 2, 1],
            },
        )

        assert corr_interactive_plot(data, figsize=(4, 4)) is not None

    def test_dist_plot_smoke(self):
        data = pd.DataFrame({"a": np.arange(30), "b": np.arange(30) ** 2})

        assert dist_plot(data, size=2) is not None

    def test_dist_plot_uses_existing_ax(self):
        data = pd.Series(np.arange(30), name="a")
        _, ax = plt.subplots()

        assert dist_plot(data, ax=ax) is ax

    def test_dist_plot_existing_ax_requires_single_column(self):
        data = pd.DataFrame({"a": np.arange(30), "b": np.arange(30) ** 2})
        _, ax = plt.subplots()

        with pytest.raises(ValueError):
            dist_plot(data, ax=ax)

    def test_missingval_plot_smoke(self):
        data = pd.DataFrame({"a": [1, np.nan, 3], "b": [np.nan, 2, 3]})

        assert missingval_plot(data, figsize=(4, 4)) is not None
