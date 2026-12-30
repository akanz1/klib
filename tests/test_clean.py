from __future__ import annotations

import io
import sys
import unittest

import numpy as np
import pandas as pd

from klib.clean import clean_column_names
from klib.clean import convert_datatypes
from klib.clean import data_cleaning
from klib.clean import drop_missing
from klib.clean import mv_col_handling
from klib.clean import pool_duplicate_subsets


class Test_clean_column_names(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df1 = pd.DataFrame(
            {
                "Asd 5$ & (3€)": [1, 2, 3],
                "3+3": [2, 3, 4],
                "AsdFer #9": [3, 4, 5],
                '"asdäöüß"': [5, 6, 7],
                "dupli": [5, 6, 8],
                "also": [9, 2, 7],
                "-ä-__________!?:;some/(... \n ..))(++$%/name/    -.....": [2, 3, 7],
            },
        )
        cls.df2 = pd.DataFrame(
            {
                "dupli": [3, 2, 1],
                "also": [4, 5, 7],
                "verylongColumnNamesareHardtoRead": [9, 2, 7],
                "< #total@": [2, 6, 4],
                "count >= 10": [6, 3, 2],
            },
        )
        cls.df_clean_column_names = pd.concat([cls.df1, cls.df2], axis=1)

    def test_clean_column_names(self) -> None:
        expected_results = [
            "asd_5_dollar_and_3_euro",
            "3_plus_3",
            "asd_fer_hash_9",
            "asdaeoeuess",
            "dupli",
            "also",
            "ae_some_plus_plus_dollar_percent_name",
            "dupli_7",
            "also_8",
            "verylong_column_namesare_hardto_read",
            "smaller_hash_total_at",
            "count_larger_equal_10",
        ]
        for i, _ in enumerate(expected_results):
            assert clean_column_names(self.df_clean_column_names).columns[i] == expected_results[i]
        for i, _ in enumerate(expected_results):
            assert (
                clean_column_names(self.df_clean_column_names, hints=False).columns[i]
                == expected_results[i]
            )

    def test_clean_column_names_reserves_existing_suffixes(self) -> None:
        frame = pd.DataFrame([[1, 2, 3, 4]], columns=["Age", "Age!", "age_1", "age_2"])
        result = clean_column_names(frame, hints=False)
        assert result.columns.is_unique
        assert list(result.columns) == ["age", "age_3", "age_1", "age_2"]
        assert result.iloc[0].tolist() == [1, 2, 3, 4]
        pd.testing.assert_frame_equal(result, clean_column_names(result.copy(), hints=False))

    def test_clean_column_names_prints(self) -> None:
        captured_output = io.StringIO()
        sys.stdout = captured_output
        clean_column_names(self.df_clean_column_names, hints=True)
        sys.stdout = sys.__stdout__
        assert captured_output.getvalue() == (
            "Duplicate column names detected! Columns with index [7, 8] and names ['dupli', 'also'] have been renamed to ['dupli_7', 'also_8']. Long column names detected (>25 characters). Consider renaming the following columns ['ae_some_plus_plus_dollar_percent_name', 'verylong_column_namesare_hardto_read'].\n"
        )


class Test_drop_missing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_data_drop = pd.DataFrame(
            [
                [np.nan, np.nan, np.nan, np.nan, np.nan],
                [pd.NA, pd.NA, pd.NA, pd.NA, pd.NA],
                [pd.NA, "b", "c", "d", "e"],
                [pd.NA, 6, 7, 8, 9],
                [pd.NA, 2, 3, 4, pd.NA],
                [pd.NA, 6, 7, pd.NA, pd.NA],
            ],
            columns=["c1", "c2", "c3", "c4", "c5"],
        )

    def test_drop_missing(self) -> None:
        assert drop_missing(self.df_data_drop).shape == (4, 4)

        # Drop further columns based on threshold
        assert drop_missing(self.df_data_drop, drop_threshold_cols=0.5).shape == (4, 3)
        assert drop_missing(
            self.df_data_drop,
            drop_threshold_cols=0.5,
            col_exclude=["c1"],
        ).shape == (4, 4)
        assert drop_missing(self.df_data_drop, drop_threshold_cols=0.49).shape == (4, 2)
        assert drop_missing(self.df_data_drop, drop_threshold_cols=0).shape == (0, 0)

        # Drop further rows based on threshold
        assert drop_missing(self.df_data_drop, drop_threshold_rows=0.67).shape == (4, 4)
        assert drop_missing(self.df_data_drop, drop_threshold_rows=0.5).shape == (4, 4)
        assert drop_missing(self.df_data_drop, drop_threshold_rows=0.49).shape == (3, 4)
        assert drop_missing(self.df_data_drop, drop_threshold_rows=0.25).shape == (3, 4)
        assert drop_missing(self.df_data_drop, drop_threshold_rows=0.24).shape == (2, 4)
        assert drop_missing(
            self.df_data_drop,
            drop_threshold_rows=0.24,
            col_exclude=["c1"],
        ).shape == (2, 5)
        assert drop_missing(
            self.df_data_drop,
            drop_threshold_rows=0.24,
            col_exclude=["c2"],
        ).shape == (2, 4)
        assert drop_missing(
            self.df_data_drop,
            drop_threshold_rows=0.51,
            col_exclude=["c1"],
        ).shape == (3, 5)

    def test_drop_missing_repeated_index_labels(self) -> None:
        # The rows that are kept share their labels with the rows that are dropped
        data = self.df_data_drop.set_axis([0, 1, 0, 1, 2, 2])
        for threshold, rows in ((1, [2, 3, 4, 5]), (0.49, [2, 3, 4]), (0.24, [2, 3])):
            result = drop_missing(data, drop_threshold_rows=threshold)
            assert result.equals(data.iloc[rows, 1:])


class Test_data_cleaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_data_cleaning = pd.DataFrame(
            [
                [np.nan, np.nan, np.nan, np.nan, np.nan, 1],
                [pd.NA, pd.NA, pd.NA, pd.NA, pd.NA, 1],
                [pd.NA, "b", 6, "d", "e", 1],
                [pd.NA, "b", 7, 8, 9, 1],
                [pd.NA, "c", 3, 4, pd.NA, 1],
                [pd.NA, "d", 7, pd.NA, pd.NA, 1],
            ],
            columns=["c1", "c2", "c3", "c 4", "c5", "c6"],
        )

    def test_data_cleaning_repeated_index_labels(self) -> None:
        jan = pd.DataFrame({"name": ["Ann", "Ben", "Cat"], "score": [1, 2, 3]})
        feb = pd.DataFrame({"name": ["Dan", "Ben", "Eve"], "score": [4, 2, 5]})
        cleaned = data_cleaning(pd.concat([jan, feb]), show=None)
        assert cleaned["name"].tolist() == ["Ann", "Ben", "Cat", "Dan", "Eve"]

    def test_data_cleaning(self) -> None:
        assert data_cleaning(self.df_data_cleaning, show="all").shape == (5, 4)
        assert data_cleaning(self.df_data_cleaning, show=None).shape == (5, 4)

        assert data_cleaning(self.df_data_cleaning, col_exclude=["c6"]).shape == (5, 5)

        # an excluded column is kept even if cleaning the column names renames it
        df_renamed = self.df_data_cleaning.rename(columns={"c6": "Keep Me"})
        cleaned = data_cleaning(df_renamed, col_exclude=["Keep Me"], show=None)
        assert cleaned.shape == (5, 5)
        assert "keep_me" in cleaned.columns

        # other single valued columns are still dropped
        df_renamed = df_renamed.assign(**{"Drop Me": 2})
        cleaned = data_cleaning(df_renamed, col_exclude=["Keep Me"], show=None)
        assert cleaned.shape == (5, 5)
        assert "keep_me" in cleaned.columns
        assert "drop_me" not in cleaned.columns

        # the same goes for columns excluded from the categorical conversion
        df_cat = pd.DataFrame(
            {"id": range(100), "My Cat": ["a", "b"] * 50, "Other": ["c", "d"] * 50},
        )
        for cat_exclude in (["My Cat"], ["my_cat"]):
            cleaned = data_cleaning(df_cat, cat_exclude=cat_exclude, show=None)
            assert cleaned["my_cat"].dtype == "string"
            assert cleaned["other"].dtype == "category"

        # a column that is renamed to the name of an excluded column is still converted
        df_cat = df_cat.rename(columns={"Other": "my_cat"})
        cleaned = data_cleaning(df_cat, cat_exclude=["my_cat"], show=None)
        assert cleaned["my_cat"].dtype == "category"
        assert cleaned["my_cat_2"].dtype == "string"

        assert data_cleaning(
            self.df_data_cleaning,
            show="changes",
            clean_col_names=False,
            drop_duplicates=False,
        ).columns.tolist() == ["c2", "c3", "c 4", "c5"]

        assert data_cleaning(
            self.df_data_cleaning,
            show="changes",
            clean_col_names=False,
            drop_duplicates=False,
        ).columns.tolist() == ["c2", "c3", "c 4", "c5"]

        expected_results = ["string", "float32", "object", "object"]
        for i, _ in enumerate(expected_results):
            assert (
                data_cleaning(self.df_data_cleaning, convert_dtypes=True).dtypes.iloc[i]
                == expected_results[i]
            )

        expected_results = ["O", "O", "O", "O"]
        for i, _ in enumerate(expected_results):
            assert (
                data_cleaning(self.df_data_cleaning, convert_dtypes=False).dtypes.iloc[i]
                == expected_results[i]
            )

        expected_results = ["O", "O", "O", "O"]
        for i, _ in enumerate(expected_results):
            assert (
                data_cleaning(self.df_data_cleaning, convert_dtypes=False).dtypes.iloc[i]
                == expected_results[i]
            )


class Test_convert_dtypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_data_convert = pd.DataFrame(
            [
                [1, 7.0, "y", "x", pd.NA, "v"],
                [3, 8.0, "d", "e", pd.NA, "v"],
                [5, 7.0, "o", "z", pd.NA, "v"],
                [1, 7.0, "u", "f", pd.NA, "p"],
                [1, 7.0, "u", "f", pd.NA, "p"],
                [2, 7.0, "g", "a", pd.NA, "p"],
            ],
        )

    def test_convert_dtypes(self) -> None:
        expected_results = [
            "int8",
            "float32",
            "string",
            "string",
            "category",
            "category",
        ]
        for i, _ in enumerate(expected_results):
            assert (
                convert_datatypes(self.df_data_convert, cat_threshold=0.4).dtypes[i]
                == expected_results[i]
            )

        expected_results = [
            "int8",
            "float32",
            "string",
            "string",
            "object",
            "string",
        ]
        for i, _ in enumerate(expected_results):
            result_dtype = convert_datatypes(self.df_data_convert).dtypes.iloc[i]
            assert result_dtype.name == expected_results[i]

        expected_results = [
            "int8",
            "float32",
            "string",
            "string",
            "object",
            "category",
        ]
        for i, _ in enumerate(expected_results):
            result_dtype = convert_datatypes(
                self.df_data_convert,
                cat_threshold=0.5,
                cat_exclude=[4],
            ).dtypes.iloc[i]
            assert result_dtype.name == expected_results[i]

        expected_results = [
            "int8",
            "float32",
            "string",
            "category",
            "object",
            "category",
        ]
        for i, _ in enumerate(expected_results):
            result_dtype = convert_datatypes(
                self.df_data_convert,
                cat_threshold=0.95,
                cat_exclude=[2, 4],
            ).dtypes.iloc[i]
            assert result_dtype.name == expected_results[i]

        expected_results = ["int8", "float32", "string", "string", "object", "string"]
        for i, _ in enumerate(expected_results):
            result_dtype = convert_datatypes(
                self.df_data_convert,
                category=False,
                cat_threshold=0.95,
                cat_exclude=[2, 4],
            ).dtypes.iloc[i]
            assert result_dtype.name == expected_results[i]

    def test_convert_dtypes_object_numbers_with_na(self) -> None:
        data = pd.DataFrame(
            {
                "ints": pd.Series([1, 2, pd.NA], dtype=object),
                "floats": pd.Series([1.5, 2.5, pd.NA], dtype=object),
                "bools": pd.Series([True, False, pd.NA], dtype=object),
                "big_ints": pd.Series([2**63, 2**53 + 1, pd.NA], dtype=object),
                "complex": pd.Series([1 + 2j, 3 + 4j, np.nan]),
            },
        )
        result = convert_datatypes(data, category=False)
        assert result["ints"].dtype.name == "object"
        assert result["floats"].dtype.name == "object"
        assert result["bools"].dtype.name == "boolean"
        assert result["big_ints"].dtype.name == "object"
        assert result["big_ints"].iloc[:2].tolist() == [2**63, 2**53 + 1]
        assert result["big_ints"].isna().tolist() == [False, False, True]
        assert result["complex"].dtype.name == "complex128"


class Test_pool_duplicate_subsets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_data_subsets = pd.DataFrame(
            [
                [1, 7, "d", "x", pd.NA, "v"],
                [1, 8, "d", "e", pd.NA, "v"],
                [2, 7, "g", "z", pd.NA, "v"],
                [1, 7, "u", "f", pd.NA, "p"],
                [1, 7, "u", "z", pd.NA, "p"],
                [2, 7, "g", "z", pd.NA, "p"],
            ],
            columns=["c1", "c2", "c3", "c4", "c5", "c6"],
        )

    def test_pool_duplicate_subsets(self) -> None:
        assert pool_duplicate_subsets(self.df_data_subsets).shape == (6, 3)
        assert pool_duplicate_subsets(
            self.df_data_subsets,
            col_dupl_thresh=1,
        ).shape == (6, 6)

        assert pool_duplicate_subsets(self.df_data_subsets, subset_thresh=0).shape == (
            6,
            2,
        )

        assert pool_duplicate_subsets(self.df_data_subsets, return_details=True)[0].shape == (6, 3)
        assert pool_duplicate_subsets(self.df_data_subsets, return_details=True)[1] == [
            "c1",
            "c2",
            "c3",
            "c5",
        ]

        assert pool_duplicate_subsets(self.df_data_subsets, exclude=["c1"]).shape == (
            6,
            4,
        )

        assert pool_duplicate_subsets(
            self.df_data_subsets,
            exclude=["c1"],
            return_details=True,
        )[1] == ["c2", "c5", "c6"]

    def test_pool_duplicate_subsets_index(self) -> None:
        # the excluded columns have to stay in the rows they came from
        df = self.df_data_subsets.set_axis([10, 11, 12, 13, 14, 15])
        expected = pool_duplicate_subsets(self.df_data_subsets, exclude=["c1"])

        result = pool_duplicate_subsets(df, exclude=["c1"])
        assert result.index.tolist() == [10, 11, 12, 13, 14, 15]
        # pooled_vars holds the index label of the first row of each subset
        assert result["pooled_vars"].tolist() == (expected["pooled_vars"] + 10).tolist()
        pd.testing.assert_frame_equal(
            result.drop(columns="pooled_vars").reset_index(drop=True),
            expected.drop(columns="pooled_vars"),
        )

        # repeated index labels must not give different subsets the same id
        df = self.df_data_subsets.set_axis([10, 11, 12, 10, 11, 12])
        result = pool_duplicate_subsets(df, exclude=["c1"])
        assert result.index.tolist() == [10, 11, 12, 10, 11, 12]
        pd.testing.assert_frame_equal(result.reset_index(drop=True), expected)

        # the name of the index does not end up as the name of the pooled column
        df = self.df_data_subsets.rename_axis("id")
        assert "pooled_vars" in pool_duplicate_subsets(df, exclude=["c1"]).columns


class Test_mv_col_handling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # m1 and m2 share the same missing pattern (50% missing), y is uncorrelated
        # with that pattern.
        cls.df_mv = pd.DataFrame(
            {
                "m1": [np.nan] * 10 + [1.0] * 10,
                "m2": [np.nan] * 10 + [2.0] * 10,
                "y": [0, 1] * 10,
            },
        )

    def test_mv_col_handling(self) -> None:
        data, cols_mv, drop_cols = mv_col_handling(self.df_mv, return_details=True)
        assert cols_mv == ["m1", "m2"]
        assert drop_cols == ["m1"]
        assert data.columns.tolist() == ["m2", "y"]

    def test_mv_col_handling_single_numeric_column(self) -> None:
        # After m1 is dropped, m2 is the only column left to correlate with.
        data, _, drop_cols = mv_col_handling(
            self.df_mv[["m1", "m2"]],
            return_details=True,
        )
        assert drop_cols == ["m1"]
        assert data.columns.tolist() == ["m2"]

    def test_mv_col_handling_target(self) -> None:
        data, _, drop_cols = mv_col_handling(
            self.df_mv,
            target="y",
            return_details=True,
        )
        assert drop_cols == ["m1"]
        assert data.columns.tolist() == ["m2", "y"]

    def test_mv_col_handling_target_with_missing_values(self) -> None:
        # m1 and m2 are present exactly where y is high, and y has missing values itself
        y = pd.Series([0.0, 1.0] * 10).sort_values(ignore_index=True)
        y[[0, 5, 10, 15]] = np.nan
        for df in (self.df_mv.assign(y=y), self.df_mv.assign(y=y)[["y", "m1", "m2"]]):
            expected = mv_col_handling(df.drop(columns="y"), target=y, return_details=True)
            data, cols_mv, drop_cols = mv_col_handling(df, target="y", return_details=True)
            assert cols_mv == expected[1] == ["m1", "m2"]
            assert drop_cols == expected[2] == []
            assert data.equals(df)

    def test_mv_col_handling_never_drops_the_target(self) -> None:
        # y is missing exactly where m1 and m2 are, and comes first
        df = self.df_mv[["y", "m1", "m2"]].copy()
        df.loc[:9, "y"] = np.nan
        data, cols_mv, drop_cols = mv_col_handling(df, target="y", return_details=True)
        assert cols_mv == ["m1", "m2"]
        assert "y" not in drop_cols
        assert "y" in data.columns
