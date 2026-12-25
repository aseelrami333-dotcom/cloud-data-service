
import argparse
import json
import os
import sys
import time
import math
import tempfile

from pyspark.ml.fpm import FPGrowth

from pyspark.ml.clustering import KMeans

from pyspark.ml.feature import StandardScaler

from pyspark.ml.evaluation import ClusteringEvaluator

from pyspark.ml import Pipeline

from pyspark.ml.feature import (
    Imputer,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler
)

from pyspark.ml.classification import RandomForestClassifier

from pyspark.ml.evaluation import MulticlassClassificationEvaluator


from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# أسماء التحليلات المعتمدة في الموقع
ANALYSES = [
    "Classification",
    "K-Means Clustering",
    "FP-Growth (Association Rules)",
    "Time-based Aggregation"
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description= "Cloud-Based Data Processing Service"
    )

    parser.add_argument("--job-id", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--analysis",
        required=True,
        choices=ANALYSES
    )
    parser.add_argument("--params", default="{}")
    parser.add_argument("--output", required=True)

    # Optional: used during performance experiments
    parser.add_argument("--workers", type=int, default=None)

    args = parser.parse_args()

    try:
        params = json.loads(args.params)
    except json.JSONDecodeError as error:
        parser.error(f"Invalid JSON in --params: {error}")

    if not isinstance(params, dict):
        parser.error("--params must be a JSON object")
    
    if args.workers is not None and args.workers <= 0:
        parser.error("--workers must be a positive integer")    

    return args, params



def create_spark_session(job_id):
    """Create a Spark session for the current job."""
    spark = (
        SparkSession.builder
        .appName(f"CloudDataProcessing-{job_id}")
        .getOrCreate()
    )

    return spark


def read_input_data(spark, input_path):
    """Read CSV, JSON, or Parquet data based on the file extension."""

    # Remove query parameters, if present, before checking the extension
    clean_path = input_path.split("?")[0]
    file_extension = os.path.splitext(clean_path)[1].lower()

    if file_extension == ".csv":
        df = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .csv(input_path)
        )

    elif file_extension == ".json":
        df = spark.read.json(input_path)

    elif file_extension == ".parquet" or file_extension == "":
        # A folder (for example .../uploads/flights/) is read as one Parquet dataset:
        # Spark reads all the files inside it in parallel.
        df = spark.read.parquet(input_path)

    else:
        raise ValueError(
            f"Unsupported input file format: {file_extension}. "
            "Supported formats are CSV, JSON, and Parquet."
        )

    if not df.columns:
        raise ValueError("The input dataset contains no columns.")

    return df




def clean_and_measure(df, params):
    """Apply requested cleaning operations and calculate dataset measures."""

    operations = params.get("operations", {}) or {}

    if not isinstance(operations, dict):
        raise ValueError("operations must be a JSON object.")

    # Count original rows
    rows_before = df.count()

    # Calculate missing values before cleaning
    missing_expressions = []

    for field in df.schema.fields:
        column = F.col(field.name)
        data_type = field.dataType.typeName()

        missing_condition = column.isNull()

        if data_type in ("float", "double"):
            missing_condition = missing_condition | F.isnan(column)

        missing_expressions.append(
            F.sum(
                F.when(missing_condition, 1).otherwise(0)
            ).alias(field.name)
        )

    missing_result = df.agg(*missing_expressions).first().asDict()

    missing_values = sum(
        int(value or 0) for value in missing_result.values()
    )

    # Operation 1: Remove duplicates when requested
    duplicate_rows_removed = 0

    if operations.get("remove_duplicates", False):
        df = df.dropDuplicates()

        rows_after_duplicates = df.count()

        duplicate_rows_removed = (
            rows_before - rows_after_duplicates
        )

    # Operation 2: Handle missing values
    missing_action = operations.get(
        "missing_values", "Do nothing"
    )

    allowed_actions = {
        "Do nothing",
        "Drop rows with missing values",
        "Fill missing values (numbers = mean, text = 'Unknown')"
    }

    if missing_action not in allowed_actions:
        raise ValueError(
            f"Unsupported missing_values option: {missing_action}"
        )

    if missing_action == "Drop rows with missing values":

        valid_condition = None

        for field in df.schema.fields:
            column = F.col(field.name)
            data_type = field.dataType.typeName()

            missing_condition = column.isNull()

            if data_type in ("float", "double"):
                missing_condition = (
                    missing_condition | F.isnan(column)
                )

            current_condition = ~missing_condition

            if valid_condition is None:
                valid_condition = current_condition
            else:
                valid_condition = (
                    valid_condition & current_condition
                )

        if valid_condition is not None:
            df = df.filter(valid_condition)

    elif missing_action == "Fill missing values (numbers = mean, text = 'Unknown')":

        # Convert NaN values to null before calculating means
        for field in df.schema.fields:
            if field.dataType.typeName() in ("float", "double"):
                column = F.col(field.name)

                df = df.withColumn(
                    field.name,
                    F.when(
                        F.isnan(column),
                        F.lit(None).cast(field.dataType)
                    ).otherwise(column)
                )

        numeric_types = {
            "byte", "short", "integer", "long",
            "float", "double", "decimal"
        }

        numeric_columns = [
            field.name
            for field in df.schema.fields
            if field.dataType.typeName() in numeric_types
        ]

        string_columns = [
            field.name
            for field in df.schema.fields
            if field.dataType.typeName() == "string"
        ]

        # Calculate mean for numeric columns
        if numeric_columns:
            mean_expressions = [
                F.avg(F.col(column)).alias(column)
                for column in numeric_columns
            ]

            mean_values = df.agg(*mean_expressions).first().asDict()

            numeric_fill = {
                column: value
                for column, value in mean_values.items()
                if value is not None
            }

            if numeric_fill:
                df = df.fillna(numeric_fill)

        # Replace missing text values
        if string_columns:
            text_fill = {
                column: "Unknown"
                for column in string_columns
            }

            df = df.fillna(text_fill)

    # Count final rows
    rows_after = df.count()

    measures = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "columns": len(df.columns),
        "missing_values": missing_values,
        "duplicate_rows_removed": duplicate_rows_removed
    }

    return df, measures


def calculate_numeric_stats(df):
    """Calculate min, max, and mean for all numeric columns."""

    numeric_types = {
        "byte", "short", "integer", "long",
        "float", "double", "decimal"
    }

    numeric_fields = [
        field
        for field in df.schema.fields
        if field.dataType.typeName() in numeric_types
    ]

    if not numeric_fields:
        return {}

    aggregations = []

    for index, field in enumerate(numeric_fields):
        column = F.col(field.name)

        # Treat NaN values as missing
        if field.dataType.typeName() in ("float", "double"):
            column = F.when(
                F.isnan(column),
                F.lit(None).cast(field.dataType)
            ).otherwise(column)

        aggregations.extend([
            F.min(column).alias(f"min_{index}"),
            F.max(column).alias(f"max_{index}"),
            F.avg(column).alias(f"mean_{index}")
        ])

    # Calculate all statistics in one Spark aggregation
    result_row = df.agg(*aggregations).first()

    numeric_stats = {}

    for index, field in enumerate(numeric_fields):

        def safe_number(value):
            if value is None:
                return None

            number = float(value)

            return number if math.isfinite(number) else None

        numeric_stats[field.name] = {
            "min": safe_number(result_row[f"min_{index}"]),
            "max": safe_number(result_row[f"max_{index}"]),
            "mean": safe_number(result_row[f"mean_{index}"])
        }

    return numeric_stats




#Mission 1: Classification


def run_classification(df, params):
    """Train and evaluate a generic Random Forest classification model."""

    target = params.get("target")

    if not target:
        raise ValueError("Classification requires a target column.")

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")

    target_type = next(
        field.dataType.typeName()
        for field in df.schema.fields
        if field.name == target
    )

    
    # Define supported feature types
    numeric_types = {
        "byte", "short", "integer", "long",
        "float", "double", "decimal"
    }

    excluded_feature_columns = {
        target,
        "arr_delay_min",
        "tail_number",
        "arr_hhmm",
        "actual_elapsed_min",
        "air_time_min",
        "wheels_on_hhmm",
        "taxi_in_min"
    }

    # Exclude delay-related columns to prevent data leakage.
    excluded_feature_columns.update(
        column
        for column in df.columns
        if "delay" in column.lower()
        and column.lower().endswith("_min")
    )

    numeric_fields = [
        field for field in df.schema.fields
        if field.name not in excluded_feature_columns
        and field.dataType.typeName() in numeric_types
    ]

    boolean_fields = [
        field for field in df.schema.fields
        if field.name not in excluded_feature_columns
        and field.dataType.typeName() == "boolean"
    ]

    categorical_fields = [
        field for field in df.schema.fields
        if field.name not in excluded_feature_columns
        and field.dataType.typeName() == "string"
    ]

    feature_fields = (
        numeric_fields + boolean_fields + categorical_fields
    )

    if not feature_fields:
        raise ValueError(
            "No supported feature columns were found."
        )

    # Remove rows with missing target values
    target_column = F.col(target)

    valid_target = target_column.isNotNull()

    if target_type in ("float", "double"):
        valid_target = valid_target & (~F.isnan(target_column))

    work_df = df.filter(valid_target)

    # Keep a string representation of the target for label indexing
    label_input = "__spark_target_input"
    label_column = "__spark_label"

    work_df = work_df.withColumn(
        label_input,
        F.col(target).cast("string")
    )

    # Exclude feature columns that contain no valid values
    valid_expressions = []

    for index, field in enumerate(feature_fields):
        column = F.col(field.name)
        valid = column.isNotNull()

        if field.dataType.typeName() in ("float", "double"):
            valid = valid & (~F.isnan(column))

        valid_expressions.append(
            F.count(
                F.when(valid, 1)
            ).alias(f"valid_{index}")
        )

    valid_counts = work_df.agg(*valid_expressions).first()

    usable_fields = [
        field
        for index, field in enumerate(feature_fields)
        if (valid_counts[f"valid_{index}"] or 0) > 0
    ]

    numeric_fields = [
        field for field in usable_fields
        if field.dataType.typeName() in numeric_types
        or field.dataType.typeName() == "boolean"
    ]

    categorical_fields = [
        field for field in usable_fields
        if field.dataType.typeName() == "string"
    ]

    if not usable_fields:
        raise ValueError(
            "All potential feature columns are empty."
        )

    # Prepare numeric features
    numeric_input_columns = []

    for index, field in enumerate(numeric_fields):
        input_name = f"__spark_numeric_{index}"

        column = F.col(field.name)

        if field.dataType.typeName() in ("float", "double"):
            column = F.when(
                F.isnan(column),
                F.lit(None).cast("double")
            ).otherwise(column)

        work_df = work_df.withColumn(
            input_name,
            column.cast("double")
        )

        numeric_input_columns.append(input_name)

    # Prepare categorical feature columns
    categorical_input_columns = [
        field.name for field in categorical_fields
    ]

    stages = []

    # Convert target labels into numeric indices
    label_indexer = StringIndexer(
        inputCol=label_input,
        outputCol=label_column,
        handleInvalid="error"
    )

    stages.append(label_indexer)

    # Impute missing numeric feature values using their mean
    feature_columns = []

    if numeric_input_columns:
        numeric_imputed_columns = [
            f"__spark_imputed_{index}"
            for index in range(len(numeric_input_columns))
        ]

        imputer = Imputer(
            inputCols=numeric_input_columns,
            outputCols=numeric_imputed_columns,
            strategy="mean"
        )

        stages.append(imputer)
        feature_columns.extend(numeric_imputed_columns)

    # Encode categorical features
    if categorical_input_columns:
        indexed_columns = [
            f"__spark_indexed_{index}"
            for index in range(len(categorical_input_columns))
        ]

        encoded_columns = [
            f"__spark_encoded_{index}"
            for index in range(len(categorical_input_columns))
        ]

        category_indexer = StringIndexer(
            inputCols=categorical_input_columns,
            outputCols=indexed_columns,
            handleInvalid="keep"
        )

        encoder = OneHotEncoder(
            inputCols=indexed_columns,
            outputCols=encoded_columns,
            handleInvalid="keep"
        )

        stages.extend([category_indexer, encoder])
        feature_columns.extend(encoded_columns)

    # Combine all features into one vector
    feature_vector = "__spark_features"

    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol=feature_vector,
        handleInvalid="error"
    )

    stages.append(assembler)

    # Create the Random Forest model
    classifier = RandomForestClassifier(
        labelCol=label_column,
        featuresCol=feature_vector,
        numTrees=50,
        maxDepth=8,
        seed=42
    )

    stages.append(classifier)

    # Split data into training and testing sets
    training_data, testing_data = work_df.randomSplit(
        [0.8, 0.2],
        seed=42
    )

    if training_data.limit(1).count() == 0:
        raise ValueError("The training dataset is empty.")

    if testing_data.limit(1).count() == 0:
        raise ValueError("The testing dataset is empty.")

    # Train the complete ML pipeline
    pipeline = Pipeline(stages=stages)
    model = pipeline.fit(training_data)

    # Generate predictions
    predictions = model.transform(testing_data)

    # Evaluate classification performance
    metrics = {}

    for metric_name in [
        "accuracy",
        "f1",
        "weightedPrecision",
        "weightedRecall"
    ]:
        evaluator = MulticlassClassificationEvaluator(
            labelCol=label_column,
            predictionCol="prediction",
            metricName=metric_name
        )

        metrics[metric_name] = float(
            evaluator.evaluate(predictions)
        )

    metrics["training_rows"] = int(training_data.count())
    metrics["testing_rows"] = int(testing_data.count())

    return {
        "model": "RandomForestClassifier",
        "target": target,
        "features": [
            field.name for field in usable_fields
        ],
        "metrics": metrics
    }



#Mission 2: K-Means


def run_kmeans(df, params):
    """Perform generic K-Means clustering using numeric features."""

    k = params.get("k")

    if isinstance(k, bool) or not isinstance(k, int) or not 2 <= k <= 10:
        raise ValueError("K-Means requires an integer k between 2 and 10.")

    numeric_types = {
        "byte", "short", "integer", "long",
        "float", "double", "decimal"
    }

    numeric_fields = [
        field for field in df.schema.fields
        if field.dataType.typeName() in numeric_types
    ]

    if not numeric_fields:
        raise ValueError("K-Means requires at least one numeric feature.")

    # Identify numeric columns that contain valid values
    valid_expressions = []

    for index, field in enumerate(numeric_fields):
        column = F.col(field.name)
        valid = column.isNotNull()

        if field.dataType.typeName() in ("float", "double"):
            valid = valid & (~F.isnan(column))

        valid_expressions.append(
            F.count(F.when(valid, 1)).alias(f"valid_{index}")
        )

    valid_counts = df.agg(*valid_expressions).first()

    usable_fields = [
        field
        for index, field in enumerate(numeric_fields)
        if (valid_counts[f"valid_{index}"] or 0) > 0
    ]

    if not usable_fields:
        raise ValueError("All numeric feature columns are empty.")

    # Prepare numeric columns and convert NaN values to null
    feature_df = df.select([
        (
            F.when(
                F.isnan(F.col(field.name)),
                F.lit(None).cast("double")
            ).otherwise(F.col(field.name).cast("double"))
            if field.dataType.typeName() in ("float", "double")
            else F.col(field.name).cast("double")
        ).alias(f"__kmeans_input_{index}")
        for index, field in enumerate(usable_fields)
    ])

    input_columns = feature_df.columns

    # Fill missing numeric values using their column means
    imputed_columns = [
        f"__kmeans_imputed_{index}"
        for index in range(len(input_columns))
    ]

    imputer = Imputer(
        inputCols=input_columns,
        outputCols=imputed_columns,
        strategy="mean"
    )

    # Combine numeric columns into one feature vector
    assembler = VectorAssembler(
        inputCols=imputed_columns,
        outputCol="__kmeans_raw_features"
    )

    # Standardize features so different numeric scales do not dominate
    scaler = StandardScaler(
        inputCol="__kmeans_raw_features",
        outputCol="__kmeans_features",
        withStd=True,
        withMean=False
    )

    # Configure K-Means
    kmeans = KMeans(
        k=k,
        seed=42,
        maxIter=50,
        featuresCol="__kmeans_features",
        predictionCol="prediction"
    )

    pipeline = Pipeline(
        stages=[imputer, assembler, scaler, kmeans]
    )

    # Validate that enough rows exist
    row_count = feature_df.count()

    if row_count < k:
        raise ValueError(
            f"K-Means needs at least {k} rows, but only "
            f"{row_count} rows are available."
        )

    # Train the clustering pipeline
    model = pipeline.fit(feature_df)

    # Assign each row to a cluster
    predictions = model.transform(feature_df)

    # Calculate the number of rows in each cluster
    cluster_sizes = {
        str(row["prediction"]): int(row["count"])
        for row in (
            predictions
            .groupBy("prediction")
            .count()
            .collect()
        )
    }

    # Extract cluster centers
    kmeans_model = model.stages[-1]

    cluster_centers = [
        [float(value) for value in center]
        for center in kmeans_model.clusterCenters()
    ]

    # Calculate silhouette only if at least two clusters are represented
    actual_clusters = predictions.select(
        "prediction"
    ).distinct().count()

    silhouette = None

    if actual_clusters >= 2:
        evaluator = ClusteringEvaluator(
            featuresCol="__kmeans_features",
            predictionCol="prediction",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean"
        )

        silhouette = float(evaluator.evaluate(predictions))

    return {
        "model": "KMeans",
        "k": k,
        "feature_columns": [
            field.name for field in usable_fields
        ],
        "cluster_sizes": cluster_sizes,
        "cluster_centers_scaled": cluster_centers,
        "silhouette": silhouette
    }



# Mission 3 : FP Growth  : When some values are  repeated togather in groups  


def run_fpgrowth(df, params):
    """Discover frequent itemsets and association rules."""

    items_column = params.get("items_column")
    group_column = params.get("group_column")
    min_support = params.get("min_support")

    # Validate required parameters
    if not items_column or not group_column:
        raise ValueError(
            "FP-Growth requires items_column and group_column."
        )

    if items_column not in df.columns:
        raise ValueError(
            f"Items column '{items_column}' was not found."
        )

    if group_column not in df.columns:
        raise ValueError(
            f"Group column '{group_column}' was not found."
        )

    if items_column == group_column:
        raise ValueError(
            "items_column and group_column must be different."
        )

    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, (int, float))
        or not math.isfinite(min_support)
        or not 0.01 <= min_support <= 0.5
    ):
        raise ValueError(
            "min_support must be a number between 0.01 and 0.5."
        )

    # Remove rows without a group or an item
    valid_df = df.filter(
        F.col(group_column).isNotNull()
        & F.col(items_column).isNotNull()
    )

    # Build one transaction containing unique items per group
    transactions = (
        valid_df
        .groupBy(group_column)
        .agg(
            F.collect_set(
                F.col(items_column).cast("string")
            ).alias("items")
        )
        .filter(F.size("items") > 0)
    )

    transaction_count = transactions.count()

    if transaction_count == 0:
        raise ValueError(
            "No valid transactions were found for FP-Growth."
        )

    # Train FP-Growth
    fp_growth = FPGrowth(
        itemsCol="items",
        minSupport=float(min_support),
        minConfidence=0.8
    )

    model = fp_growth.fit(transactions)

    # Keep the top 100 frequent itemsets
    frequent_rows = (
        model.freqItemsets
        .orderBy(F.desc("freq"))
        .limit(100)
        .collect()
    )

    frequent_itemsets = [
        {
            "items": list(row["items"]),
            "frequency": int(row["freq"])
        }
        for row in frequent_rows
    ]

    # Keep the top 100 association rules
    rule_rows = (
        model.associationRules
        .orderBy(
            F.desc("confidence"),
            F.desc("lift")
        )
        .limit(100)
        .collect()
    )

    association_rules = [
        {
            "antecedent": list(row["antecedent"]),
            "consequent": list(row["consequent"]),
            "confidence": float(row["confidence"]),
            "lift": float(row["lift"]),
            "support": float(row["support"])
        }
        for row in rule_rows
    ]

    return {
        "model": "FPGrowth",
        "items_column": items_column,
        "group_column": group_column,
        "min_support": float(min_support),
        "transactions_count": int(transaction_count),
        "frequent_itemsets": frequent_itemsets,
        "association_rules": association_rules
    }


#Mission 4: Time-based Aggregation



def run_time_aggregation(df, params):
    """Aggregate a numeric column by day or month."""

    date_column = params.get("date_column")
    value_column = params.get("value_column")
    period = params.get("period")

    # Validate required parameters
    if not date_column or not value_column:
        raise ValueError(
            "Time aggregation requires date_column and value_column."
        )

    if date_column not in df.columns:
        raise ValueError(
            f"Date column '{date_column}' was not found."
        )

    if value_column not in df.columns:
        raise ValueError(
            f"Value column '{value_column}' was not found."
        )

    if date_column == value_column:
        raise ValueError(
            "Date and value columns must be different."
        )

    if period not in ("day", "month"):
        raise ValueError(
            "Period must be either 'day' or 'month'."
        )

    # Convert the date column into a Spark date
    parsed_date = F.to_date(F.col(date_column))

    # Convert the value column into a numeric value
    numeric_value = F.col(value_column).cast("double")

    working_df = (
        df.select(
            parsed_date.alias("__aggregation_date"),
            numeric_value.alias("__aggregation_value")
        )
        .filter(F.col("__aggregation_date").isNotNull())
    )

    # Choose daily or monthly grouping
    if period == "day":
        working_df = working_df.withColumn(
            "period",
            F.date_format(
                F.col("__aggregation_date"),
                "yyyy-MM-dd"
            )
        )
    else:
        working_df = working_df.withColumn(
            "period",
            F.date_format(
                F.col("__aggregation_date"),
                "yyyy-MM"
            )
        )

    # Calculate statistics for every period
    grouped_df = (
        working_df
        .groupBy("period")
        .agg(
            F.count("__aggregation_value").alias("records_count"),
            F.sum("__aggregation_value").alias("sum"),
            F.avg("__aggregation_value").alias("mean"),
            F.min("__aggregation_value").alias("min"),
            F.max("__aggregation_value").alias("max")
        )
        .orderBy("period")
    )

    results = [
        {
            "period": row["period"],
            "records_count": int(row["records_count"]),
            "sum": (
                float(row["sum"])
                if row["sum"] is not None else None
            ),
            "mean": (
                float(row["mean"])
                if row["mean"] is not None else None
            ),
            "min": (
                float(row["min"])
                if row["min"] is not None else None
            ),
            "max": (
                float(row["max"])
                if row["max"] is not None else None
            )
        }
        for row in grouped_df.collect()
    ]

    if not results:
        raise ValueError(
            "No valid dates were found for time aggregation."
        )

    return {
        "analysis": "Time-based Aggregation",
        "date_column": date_column,
        "value_column": value_column,
        "period": period,
        "groups_count": len(results),
        "aggregations": results
    }




#Saving the results in JSON file

def write_json_output(spark, output_path, result):
    """Write one JSON result file locally or to S3."""

    output_text = json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    )

    # Save locally during development and testing
    if not output_path.startswith(("s3://", "s3a://")):
        parent_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(parent_dir, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as file:
            file.write(output_text)

        return

    # Stage the JSON locally before copying it to S3
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            delete=False
        ) as temporary_file:
            temporary_file.write(output_text)
            temporary_path = temporary_file.name

        jvm = spark.sparkContext._jvm
        hadoop_conf = spark.sparkContext._jsc.hadoopConfiguration()

        destination = jvm.org.apache.hadoop.fs.Path(output_path)
        source = jvm.org.apache.hadoop.fs.Path(temporary_path)

        filesystem = destination.getFileSystem(hadoop_conf)

        filesystem.copyFromLocalFile(
            False,
            True,
            source,
            destination
        )

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)




# The Main method to run the project 



def main():
    """Main entry point for the Spark analytics job."""

    args, params = parse_arguments()

    spark = None

    try:
        start_time = time.perf_counter()

        # 1. Create Spark session
        spark = create_spark_session(args.job_id)
        spark.sparkContext.setLogLevel("ERROR")

        # 2. Read input dataset
        print(f"Reading input: {args.input}")
        df = read_input_data(spark, args.input)

        # 3. Apply cleaning and calculate measures
        cleaned_df, measures = clean_and_measure(df, params)

        # 4. Calculate numeric statistics
        numeric_stats = calculate_numeric_stats(cleaned_df)

        # 5. Run the selected analysis
        print(f"Running analysis: {args.analysis}")

        if args.analysis == "Classification":
            analysis_output = run_classification(
                cleaned_df, params
            )

        elif args.analysis == "K-Means Clustering":
            analysis_output = run_kmeans(
                cleaned_df, params
            )

        elif args.analysis == "FP-Growth (Association Rules)":
            analysis_output = run_fpgrowth(
                cleaned_df, params
            )

        elif args.analysis == "Time-based Aggregation":
            analysis_output = run_time_aggregation(
                cleaned_df, params
            )

        else:
            raise ValueError(
                f"Unsupported analysis: {args.analysis}"
            )

        # 6. Determine execution mode and worker count
        master = spark.sparkContext.master

        mode = (
            "Spark on EMR"
            if master == "yarn"
            else "Local Test"
        )

        if args.workers is not None:
            workers = args.workers
        elif master.startswith("local"):
            workers = 1
        else:
            configured_workers = (
                spark.sparkContext.getConf()
                .get("spark.executor.instances", "1")
            )
            workers = int(configured_workers)

        # 7. Calculate execution time
        execution_time = round(
            time.perf_counter() - start_time,
            3
        )

        # 8. Build final result in the website format
        result = {
            "job_id": args.job_id,
            "analysis": args.analysis,
            "mode": mode,
            "workers": workers,
            "execution_time_sec": execution_time,
            "measures": measures,
            "numeric_stats": numeric_stats,
            "output": analysis_output
        }

        # 9. Save result as JSON
        write_json_output(
            spark,
            args.output,
            result
        )

        print("\n=== SPARK JOB COMPLETED ===")
        print(json.dumps(result, ensure_ascii=False, indent=2))

        print(f"\nResult saved to: {args.output}")

    except Exception as error:
        print(
            f"SPARK JOB FAILED: {error}",
            file=sys.stderr
        )
        raise

    finally:
        # Always release Spark resources
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    main()

