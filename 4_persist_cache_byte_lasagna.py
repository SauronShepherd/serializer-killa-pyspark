from pyspark import StorageLevel
from pyspark.sql import functions as F
from common import parse_common_args, get_spark, timed, banner


def make_obj(i):
    return {
        'id': i,
        'key': i % 100_000,
        'text': f'event_{i % 1000}_' * 5,
        'arr': [i % 100, i % 101, i % 103, i % 107]
    }


def main():
    args = parse_common_args('Case 4 - Persist Cache Byte Lasagna')
    spark = get_spark(args.app_name)
    sc = spark.sparkContext
    banner('Case 4 — Persisted Cache Byte Lasagna (RDD vs DataFrame Showdown)')

    # -------------------------------------------------------------------------
    # PATH A: The Python RDD Cache (The Byte Lasagna)
    # -------------------------------------------------------------------------
    # CRITICAL FLAW: Persisting a Python RDD forces PySpark to serialize raw Python
    # dictionaries using Pickle, converting them into massive arrays of raw bytes
    # stored inside the JVM. Every subsequent read forces a heavy data transfer
    # back across the network socket pipe to be unpickled in Python.
    print("\n--- Starting Path A: Python RDD Byte Lasagna ---")
    rdd_cached = sc.range(0, args.rows, numSlices=args.partitions).map(make_obj).persist(StorageLevel.MEMORY_AND_DISK)

    timed('RDD: First action materializes cache', lambda: rdd_cached.count())
    timed('RDD: Second read from cache (Map/Sum)', lambda: rdd_cached.map(lambda x: x['key']).sum())
    timed('RDD: Third read from cache (Filter/Count)', lambda: rdd_cached.filter(lambda x: x['key'] % 7 == 0).count())

    rdd_cached.unpersist()

    # -------------------------------------------------------------------------
    # PATH B: The Native DataFrame Cache (The Tungsten Way)
    # -------------------------------------------------------------------------
    # THE TRUE FIX: Moving the data layout into DataFrames allows Spark to utilize
    # its native Tungsten engine. The cache stores the columns in highly compressed,
    # off-heap memory blocks inside the JVM. Subsequent reads execute natively
    # without ever paying a Python serialization or IPC pipe tax.
    print("\n--- Starting Path B: Native DataFrame Optimization ---")
    df_cached = spark.range(0, args.rows, numPartitions=args.partitions) \
        .withColumn('key', F.col('id') % 100000) \
        .withColumn('text', F.repeat(F.concat(F.lit('event_'), (F.col('id') % 1000).cast('string'), F.lit('_')), 5)) \
        .withColumn('arr', F.array(F.col('id') % 100, F.col('id') % 101, F.col('id') % 103, F.col('id') % 107)) \
        .persist(StorageLevel.MEMORY_AND_DISK)

    timed('DataFrame: First action materializes cache', lambda: df_cached.count())
    timed('DataFrame: Second read from cache (Aggregation)', lambda: df_cached.select(F.sum('key')).collect())
    timed('DataFrame: Third read from cache (Filter/Count)', lambda: df_cached.filter(F.col('key') % 7 == 0).count())

    df_cached.unpersist()

    print('\nSpark UI Hints: Navigate to the Storage tab while actions are running.')
    print('Compare the data size: RDD path will take gigabytes of space; DataFrame will be microscopic.')
    print('Prevent: Only cache data that is explicitly reused, and always prefer DataFrames over RDDs.')
    spark.stop()


if __name__ == '__main__':
    main()