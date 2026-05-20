from common import parse_common_args, get_spark, timed, banner
from pyspark.sql import functions as F


def main():
    args = parse_common_args('Case 3 - Collect Driver Murder')
    spark = get_spark(args.app_name)

    # FIX: Corrected banner typo from Case 2 to Case 3
    banner('Case 3 — collect() Driver Murder')

    # Generate a DataFrame with a bulky, repeated string column to maximize its memory footprint
    df = spark.range(0, args.rows, numPartitions=args.partitions).withColumn(
        'payload', F.repeat(F.concat(F.lit('payload_'), F.col('id').cast('string')), 3)
    )

    # -------------------------------------------------------------------------
    # PATH A: Safe Distributed Aggregation (The Right Way)
    # -------------------------------------------------------------------------
    # The heavy computation and data reduction happen entirely on the executors.
    # Only 100 rows are processed in final stages, and a single integer count is
    # returned to the driver, keeping driver memory usage near zero.
    timed('Safe distributed aggregation',
          lambda: df.groupBy((F.col('id') % 100).alias('bucket')).count().count())

    # -------------------------------------------------------------------------
    # PATH B: Bounded Limit Collect (The Controlled Way)
    # -------------------------------------------------------------------------
    # Pulls a strict, capped subset of records to the driver. This is safe for
    # data sampling and debugging because it guarantees the driver heap won't overflow.
    timed(f'Bounded collect of {args.collect_limit} rows',
          lambda: len(df.limit(args.collect_limit).collect()))

    # -------------------------------------------------------------------------
    # PATH C: The Driver Murderer (Dangerous Unbounded Collect)
    # -------------------------------------------------------------------------
    # CRITICAL FLAW: Bypasses the distributed engine entirely and forces every
    # executor to ship ALL raw rows over the network into the driver's single JVM heap.
    # This causes massive network congestion, high serialization time, and Java OutOfMemory (OOM) crashes.
    timed('DANGEROUS unbounded collect',
          lambda: len(df.collect()))

    print('\nSpark UI Hints: Look at the Executors tab and check the Driver row.')
    print('Monitor: Result Serialization Time, Getting Result Time, and Driver Peak Memory.')
    print('Prevent: Aggregate, sample, limit, use .show(), or write large outputs directly to storage.')
    spark.stop()


if __name__ == '__main__':
    main()