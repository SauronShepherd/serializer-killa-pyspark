from common import parse_common_args, get_spark, timed, banner
from pyspark.sql import functions as F
from pyspark.sql.types import StringType
import pyarrow as pa
import pyarrow.compute as pc


def main():
    args = parse_common_args('Case 2 - Python UDF Swamp')
    spark = get_spark(args.app_name)
    banner('Case 2 — The Python UDF Swamp (The 4-Way Architectural Showdown)')

    # -------------------------------------------------------------------------
    # OPTIMIZATION SETUP: Enable Apache Arrow
    # -------------------------------------------------------------------------
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")

    # Generate the base DataFrame with messy, padded strings
    df = spark.range(0, args.rows, numPartitions=args.partitions).withColumn(
        'name', F.concat(F.lit(' User_'), (F.col('id') % 1000).cast('string'), F.lit('  '))
    )

    # -------------------------------------------------------------------------
    # PATH A: Native Spark SQL Functions (The Gold Standard)
    # -------------------------------------------------------------------------
    # 100% inside JVM Catalyst/Tungsten engine.
    timed('Native Spark SQL functions',
          lambda: df.withColumn('normalized', F.lower(F.trim(F.col('name'))))
          .groupBy('normalized').count().count())

    # -------------------------------------------------------------------------
    # PATH B: Regular Python UDF (The Row-by-Row Swamp)
    # -------------------------------------------------------------------------
    # Row-by-row Python serialization (Pickle) across a socket pipe.
    @F.udf(StringType())
    def normalize_py(s):
        return s.strip().lower() if s is not None else None

    timed('Regular Python UDF',
          lambda: df.withColumn('normalized', normalize_py(F.col('name')))
          .groupBy('normalized').count().count())

    # -------------------------------------------------------------------------
    # PATH C: Vectorized Pandas UDF (The Pandas String Illusion)
    # -------------------------------------------------------------------------
    # Batches data via Arrow, but forces a conversion to Pandas Series.
    # .str methods invoke a sequential Python object loop over the strings.
    @F.pandas_udf(StringType())
    def normalize_pandas(s_series):
        return s_series.str.strip().str.lower()

    timed('Vectorized Pandas UDF (The String Illusion)',
          lambda: df.withColumn('normalized', normalize_pandas(F.col('name')))
          .groupBy('normalized').count().count())

    # -------------------------------------------------------------------------
    # PATH D: Pure Arrow UDF (The Real Vectorized C++ Route)
    # -------------------------------------------------------------------------
    # No Pandas conversion layer. The input arrives directly as a pyarrow.Array.
    # The string operations execute purely inside the compiled C++ Arrow Compute engine.
    @F.arrow_udf(StringType())
    def normalize_arrow_pure(arrow_array: pa.Array) -> pa.Array:
        trimmed = pc.utf8_trim_whitespace(arrow_array)
        return pc.utf8_lower(trimmed)

    timed('Pure Vectorized Arrow UDF (C++ Engine, No Pandas)',
          lambda: df.withColumn('normalized', normalize_arrow_pure(F.col('name')))
          .groupBy('normalized').count().count())

    print('\nSpark UI Hints: Open the SQL tab and compare physical execution plans.')
    print('Path A: WholeStageCodegen (JVM)')
    print('Path B: BatchEvalPython (Row-by-Row Pickle)')
    print('Path C: ArrowEvalPython (Arrow -> Pandas Translation + Python Loop)')
    print('Path D: ArrowEvalPython (Pure Arrow -> C++ Compute Engine)')

    spark.stop()


if __name__ == '__main__':
    main()