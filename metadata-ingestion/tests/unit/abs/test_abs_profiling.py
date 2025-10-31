"""Unit tests for ABS profiling functionality."""

from unittest.mock import MagicMock, patch

import pytest

from datahub.ingestion.source.abs.profiling import (
    _SingleColumnSpec,
    _SingleTableProfiler,
    null_str,
)
from datahub.ingestion.source.data_lake_common.pyspark_utils import (  # type: ignore[import-not-found]
    is_profiling_enabled,
)
from datahub.ingestion.source.profiling.common import Cardinality
from datahub.ingestion.source.s3.datalake_profiler_config import DataLakeProfilerConfig
from datahub.ingestion.source.s3.report import DataLakeSourceReport
from datahub.metadata.schema_classes import DatasetFieldProfileClass


class TestNullStr:
    """Tests for the null_str utility function."""

    def test_null_str_with_string(self):
        """Test null_str with a regular string."""
        assert null_str("test") == "test"

    def test_null_str_with_int(self):
        """Test null_str with an integer."""
        assert null_str(42) == "42"

    def test_null_str_with_float(self):
        """Test null_str with a float."""
        assert null_str(3.14) == "3.14"

    def test_null_str_with_none(self):
        """Test null_str with None returns None."""
        assert null_str(None) is None

    def test_null_str_with_zero(self):
        """Test null_str with zero."""
        assert null_str(0) == "0"

    def test_null_str_with_empty_string(self):
        """Test null_str with empty string."""
        assert null_str("") == ""

    def test_null_str_with_bool(self):
        """Test null_str with boolean."""
        assert null_str(True) == "True"
        assert null_str(False) == "False"


class TestSingleColumnSpec:
    """Tests for the _SingleColumnSpec dataclass."""

    def test_single_column_spec_creation(self):
        """Test creating a _SingleColumnSpec instance."""
        column_profile = DatasetFieldProfileClass(fieldPath="test_column")
        spec = _SingleColumnSpec(
            column="test_column",
            column_profile=column_profile,
        )

        assert spec.column == "test_column"
        assert spec.column_profile == column_profile
        assert spec.histogram_distinct is None
        assert spec.unique_count is None
        assert spec.non_null_count is None
        assert spec.cardinality is None

    def test_single_column_spec_with_all_fields(self):
        """Test creating a _SingleColumnSpec with all fields populated."""
        column_profile = DatasetFieldProfileClass(fieldPath="test_column")
        spec = _SingleColumnSpec(
            column="test_column",
            column_profile=column_profile,
            histogram_distinct=True,
            unique_count=100,
            non_null_count=95,
            cardinality=Cardinality.MANY,
        )

        assert spec.column == "test_column"
        assert spec.histogram_distinct is True
        assert spec.unique_count == 100
        assert spec.non_null_count == 95
        assert spec.cardinality == Cardinality.MANY


@pytest.mark.skipif(
    not is_profiling_enabled(),
    reason="PySpark not available, skipping profiling tests",
)
class TestSingleTableProfiler:
    """Tests for the _SingleTableProfiler class."""

    def _create_mock_dataframe(self, columns, row_count=10, column_types=None):
        """Helper to create a mock DataFrame."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            StringType,
        )

        df = MagicMock()
        df.columns = columns
        df.count.return_value = row_count

        if column_types is None:
            column_types = {column: StringType() for column in columns}  # type: ignore[misc]

        mock_fields = []
        for column in columns:
            field = MagicMock()
            field.name = column
            field.dataType = column_types[column]
            mock_fields.append(field)

        df.schema.fields = mock_fields

        # Mock RDD for sampling
        df.rdd.take.return_value = [
            {column: f"value_{i}" for column in columns}
            for i in range(min(row_count, 20))
        ]
        df.rdd.takeSample.return_value = [
            {column: f"value_{i}" for column in columns} for i in range(20)
        ]

        return df

    def _create_mock_spark(self):
        """Helper to create a mock SparkSession."""
        spark = MagicMock()
        return spark

    def _create_mock_analyzer(self):
        """Helper to create a mock analyzer."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalysisRunner,
        )

        with patch.object(AnalysisRunner, "__init__", return_value=None):
            analyzer = MagicMock()
            analyzer.addAnalyzer = MagicMock()
            analyzer.run = MagicMock()
            return analyzer

    def test_init_with_profile_table_level_only(self):
        """Test initialization with profile_table_level_only enabled."""
        df = self._create_mock_dataframe(["col1", "col2"])
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            profile_table_level_only=True,
        )
        report = DataLakeSourceReport()

        with patch(
            "datahub.ingestion.source.abs.profiling.AnalysisRunner"
        ) as mock_runner:
            mock_analyzer = self._create_mock_analyzer()
            mock_runner.return_value.onData.return_value = mock_analyzer

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            assert profiler.row_count == 10
            assert profiler.profile.rowCount == 10
            assert profiler.profile.columnCount == 2
            assert len(profiler.columns_to_profile) == 0
            assert len(profiler.column_specs) == 0

    def test_init_with_ignored_columns(self):
        """Test initialization with columns filtered by allow/deny patterns."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            StringType,
        )

        df = self._create_mock_dataframe(
            ["col1", "col2", "sensitive_data"],
            column_types={
                "col1": StringType(),  # type: ignore[misc]
                "col2": StringType(),  # type: ignore[misc]
                "sensitive_data": StringType(),  # type: ignore[misc]
            },
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            allow_deny_patterns={"deny": ["sensitive_*"]},
        )
        report = DataLakeSourceReport()

        # Mock the analysis result
        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            # Mock metrics response
            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 5},
                {"instance": "col2", "name": "ApproxCountDistinct", "value": 8},
            ]

            # Mock select and toPandas
            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 2, "col2": 3}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            assert "sensitive_data" in profiler.ignored_columns
            assert "col1" in profiler.columns_to_profile
            assert "col2" in profiler.columns_to_profile

    def test_init_with_max_number_of_fields_to_profile(self):
        """Test initialization with max_number_of_fields_to_profile limit."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            StringType,
        )

        columns = [f"col{i}" for i in range(10)]
        df = self._create_mock_dataframe(
            columns,
            column_types={col: StringType() for col in columns},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            max_number_of_fields_to_profile=5,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": f"col{i}", "name": "ApproxCountDistinct", "value": i}
                for i in range(5)
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {f"col{i}": i for i in range(5)}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            assert len(profiler.columns_to_profile) == 5
            assert report.number_of_files_filtered == 1

    def test_init_with_sample_values(self):
        """Test initialization with include_field_sample_values enabled."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            StringType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            row_count=5,
            column_types={"col1": StringType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            include_field_sample_values=True,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 5},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 1}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            assert len(profiler.column_specs) == 1
            assert profiler.column_specs[0].column_profile.sampleValues is not None

    def test_prep_methods(self):
        """Test all prep_* methods add analyzers when enabled."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            IntegerType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": IntegerType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            include_field_min_value=True,
            include_field_max_value=True,
            include_field_mean_value=True,
            include_field_median_value=True,
            include_field_stddev_value=True,
            include_field_quantiles=True,
            include_field_distinct_value_frequencies=True,
            include_field_histogram=True,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 10},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 1}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Reset the mock to track subsequent calls
            mock_analyzer.addAnalyzer.reset_mock()

            # Call prep methods
            profiler.prep_min_value("col1")
            profiler.prep_max_value("col1")
            profiler.prep_mean_value("col1")
            profiler.prep_median_value("col1")
            profiler.prep_stdev_value("col1")
            profiler.prep_quantiles("col1")
            profiler.prep_distinct_value_frequencies("col1")
            profiler.prep_field_histogram("col1")

            # Verify each method added an analyzer
            assert mock_analyzer.addAnalyzer.call_count == 8

    def test_prep_methods_disabled(self):
        """Test prep_* methods don't add analyzers when disabled."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            IntegerType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": IntegerType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            include_field_min_value=False,
            include_field_max_value=False,
            include_field_mean_value=False,
            include_field_median_value=False,
            include_field_stddev_value=False,
            include_field_quantiles=False,
            include_field_distinct_value_frequencies=False,
            include_field_histogram=False,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 10},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 1}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Reset the mock to track subsequent calls
            mock_analyzer.addAnalyzer.reset_mock()

            # Call prep methods
            profiler.prep_min_value("col1")
            profiler.prep_max_value("col1")
            profiler.prep_mean_value("col1")
            profiler.prep_median_value("col1")
            profiler.prep_stdev_value("col1")
            profiler.prep_quantiles("col1")
            profiler.prep_distinct_value_frequencies("col1")
            profiler.prep_field_histogram("col1")

            # Verify no analyzers were added
            assert mock_analyzer.addAnalyzer.call_count == 0

    def test_prepare_table_profiles_numeric_unique_cardinality(self):
        """Test prepare_table_profiles for numeric columns with UNIQUE cardinality."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            IntegerType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": IntegerType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(enabled=True)
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 10},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 0}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Set cardinality to UNIQUE
            profiler.column_specs[0].cardinality = Cardinality.UNIQUE

            profiler.prepare_table_profiles()

            # For UNIQUE cardinality, no histogram should be set
            assert profiler.column_specs[0].histogram_distinct is None

    def test_prepare_table_profiles_numeric_few_cardinality(self):
        """Test prepare_table_profiles for numeric columns with FEW cardinality."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            IntegerType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": IntegerType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            include_field_distinct_value_frequencies=True,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 5},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 0}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Set cardinality to FEW
            profiler.column_specs[0].cardinality = Cardinality.FEW

            mock_analyzer.addAnalyzer.reset_mock()
            profiler.prepare_table_profiles()

            # For FEW cardinality, histogram_distinct should be True
            assert profiler.column_specs[0].histogram_distinct is True
            # Should call prep_distinct_value_frequencies
            assert mock_analyzer.addAnalyzer.call_count >= 1

    def test_prepare_table_profiles_numeric_many_cardinality(self):
        """Test prepare_table_profiles for numeric columns with MANY cardinality."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            IntegerType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": IntegerType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            include_field_min_value=True,
            include_field_max_value=True,
            include_field_mean_value=True,
            include_field_median_value=True,
            include_field_stddev_value=True,
            include_field_quantiles=True,
            include_field_histogram=True,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 1000},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 0}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Set cardinality to MANY
            profiler.column_specs[0].cardinality = Cardinality.MANY

            mock_analyzer.addAnalyzer.reset_mock()
            profiler.prepare_table_profiles()

            # For MANY cardinality, histogram_distinct should be False
            assert profiler.column_specs[0].histogram_distinct is False
            # Should call multiple prep methods
            assert mock_analyzer.addAnalyzer.call_count >= 5

    def test_prepare_table_profiles_string_few_cardinality(self):
        """Test prepare_table_profiles for string columns with FEW cardinality."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            StringType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": StringType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            include_field_distinct_value_frequencies=True,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 5},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 0}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Set cardinality to FEW
            profiler.column_specs[0].cardinality = Cardinality.FEW

            mock_analyzer.addAnalyzer.reset_mock()
            profiler.prepare_table_profiles()

            # For string with FEW cardinality, histogram_distinct should be True
            assert profiler.column_specs[0].histogram_distinct is True

    def test_prepare_table_profiles_date_type(self):
        """Test prepare_table_profiles for date/timestamp columns."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            DateType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": DateType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(
            enabled=True,
            include_field_min_value=True,
            include_field_max_value=True,
        )
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 10},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 0}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Set cardinality to MANY
            profiler.column_specs[0].cardinality = Cardinality.MANY

            mock_analyzer.addAnalyzer.reset_mock()
            profiler.prepare_table_profiles()

            # For date type, min and max should be called
            assert mock_analyzer.addAnalyzer.call_count >= 2

    def test_extract_table_profiles_with_histogram(self):
        """Test extract_table_profiles processes histogram metrics correctly."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            IntegerType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": IntegerType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(enabled=True)
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 10},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 0}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Create mock analysis metrics for extract
            import pandas as pd

            analysis_metrics_data = {
                "entity": ["Column", "Column"],
                "instance": ["col1", "col1"],
                "name": ["Minimum", "Maximum"],
                "value": [1, 100],
            }
            mock_analysis_df = MagicMock()
            mock_analysis_df.toPandas.return_value = pd.DataFrame(analysis_metrics_data)

            profiler.extract_table_profiles(mock_analysis_df)

            assert profiler.profile.fieldProfiles is not None
            assert len(profiler.profile.fieldProfiles) == 1
            assert profiler.profile.fieldProfiles[0].min == "1"
            assert profiler.profile.fieldProfiles[0].max == "100"

    def test_extract_table_profiles_with_quantiles(self):
        """Test extract_table_profiles processes quantile metrics correctly."""
        from datahub.ingestion.source.data_lake_common.pyspark_utils import (
            AnalyzerContext,
            IntegerType,
        )

        df = self._create_mock_dataframe(
            ["col1"],
            column_types={"col1": IntegerType()},  # type: ignore[misc]
        )
        spark = self._create_mock_spark()

        config = DataLakeProfilerConfig(enabled=True)
        report = DataLakeSourceReport()

        mock_analysis_result = MagicMock()

        with (
            patch(
                "datahub.ingestion.source.abs.profiling.AnalysisRunner"
            ) as mock_runner,
            patch.object(AnalyzerContext, "successMetricsAsJson") as mock_metrics,
        ):
            mock_analyzer = self._create_mock_analyzer()
            mock_analyzer.run.return_value = mock_analysis_result
            mock_runner.return_value.onData.return_value = mock_analyzer

            mock_metrics.return_value = [
                {"instance": "col1", "name": "ApproxCountDistinct", "value": 10},
            ]

            mock_pandas_df = MagicMock()
            mock_pandas_df.T = {0: {"col1": 0}}
            df.select.return_value.toPandas.return_value = mock_pandas_df

            profiler = _SingleTableProfiler(
                dataframe=df,
                spark=spark,
                profiling_config=config,
                report=report,
                file_path="s3://bucket/test.csv",
            )

            # Create mock analysis metrics with quantiles
            import pandas as pd

            analysis_metrics_data = {
                "entity": [
                    "Column",
                    "Column",
                    "Column",
                    "Column",
                    "Column",
                ],
                "instance": ["col1", "col1", "col1", "col1", "col1"],
                "name": [
                    "ApproxQuantiles-0.05",
                    "ApproxQuantiles-0.25",
                    "ApproxQuantiles-0.5",
                    "ApproxQuantiles-0.75",
                    "ApproxQuantiles-0.95",
                ],
                "value": [5, 25, 50, 75, 95],
            }
            mock_analysis_df = MagicMock()
            mock_analysis_df.toPandas.return_value = pd.DataFrame(analysis_metrics_data)

            profiler.extract_table_profiles(mock_analysis_df)

            assert profiler.profile.fieldProfiles is not None
            assert len(profiler.profile.fieldProfiles) == 1
            assert profiler.profile.fieldProfiles[0].quantiles is not None
            assert len(profiler.profile.fieldProfiles[0].quantiles) == 5
