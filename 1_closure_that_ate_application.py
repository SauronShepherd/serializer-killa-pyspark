from common import parse_common_args, get_spark, timed, pickle_size, banner


class SuspiciousFeaturePipeline:
    def __init__(self, lookup_size, baggage_size):
        # Large list that we want to use for lookups during scoring
        self.lookup = [i % 997 for i in range(lookup_size)]

        # Heavy metadata and string baggage designed to bloat the object size.
        # This simulates real-world pipelines that hold onto heavy model weights or config.
        self.metadata = {f'k_{i}': f'value_{i % 1000}' for i in range(lookup_size)}
        self.extra_baggage = 'X' * baggage_size
        self.threshold = 123

    def score(self, x):
        # A bound method like this implicitly carries a reference to 'self' (the whole object)
        return self.lookup[x % len(self.lookup)] + self.threshold


def main():
    args = parse_common_args('Case 1 - Closure That Ate the Application')
    spark = get_spark(args.app_name)
    sc = spark.sparkContext
    banner('Case 1 — The Closure That Ate the Application (Fixed with broadcast and mapPartitions)')

    # Create an RDD. This will be distributed across multiple partitions.
    rdd = sc.range(0, args.rows, numSlices=args.partitions)

    # Instantiate the heavy pipeline object
    pipeline = SuspiciousFeaturePipeline(300_000 * args.scale, 3_000_000 * args.scale)

    # -------------------------------------------------------------------------
    # 1. THE BAD VERSION (Baseline)
    # -------------------------------------------------------------------------
    # CRITICAL FLAW: Passing `pipeline.score` directly means Python must serialize
    # the entire `pipeline` instance—including `self.extra_baggage`—and ship it
    # over the network to EVERY single Spark executor partition.
    pickle_size(pipeline.score, 'BAD bound method pipeline.score')
    timed('BAD closure captures pipeline.self', lambda: rdd.map(pipeline.score).sum())

    # -------------------------------------------------------------------------
    # 2. THE REAL FIXED VERSION (Broadcast + mapPartitions)
    # -------------------------------------------------------------------------
    # FIX PART A: Explicitly broadcast the large lookup list.
    # This sends the data to each executor EXACTLY ONCE per JVM/Executor node,
    # caching it in memory rather than sending it inside every single task closure.
    lookup_bc = sc.broadcast(pipeline.lookup)

    # FIX PART B: Extract the primitive primitive integer outside the object context.
    # Integers are tiny and lightweight to serialize.
    threshold = pipeline.threshold

    # FIX PART C: Use mapPartitions instead of a raw map.
    # Python closures capture variables by reference. By wrapping this in mapPartitions,
    # the outer function body runs exactly once per DATA PARTITION, not once per row.
    def score_partition(iterator):
        # [PER-PARTITION SETUP ZONE]
        # This line executes ONCE per partition. We resolve the broadcast variable
        # property here, completely eliminating millions of costly Python @property lookups.
        lookup = lookup_bc.value

        # [PER-ROW PROCESSING ZONE]
        # This loop processes the individual rows inside the partition.
        # Python evaluates this as a fast, localized generator loop.
        for x in iterator:
            yield lookup[x % len(lookup)] + threshold

    # The closure for `score_partition` only captures the tiny `lookup_bc` handle
    # and the `threshold` integer. The serialization payload becomes negligible.
    pickle_size(score_partition, 'FIXED mapPartitions closure')
    timed('FIXED closure uses mapPartitions', lambda: rdd.mapPartitions(score_partition).sum())

    # Clean up the broadcast memory from the executors to prevent memory leaks
    lookup_bc.destroy()

    print('\nSpark UI Hints: Look at Task Deserialization Time and Executor Computing Time.')
    print('Remedy: Avoid fat bound methods, extract primitives, broadcast large variables, and use mapPartitions.')
    spark.stop()


if __name__ == '__main__':
    main()