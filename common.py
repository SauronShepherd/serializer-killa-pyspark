import argparse
import time
import cloudpickle
from pyspark.sql import SparkSession


def parse_common_args(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--rows', type=int, default=1_000_000)
    parser.add_argument('--partitions', type=int, default=200)
    parser.add_argument('--scale', type=int, default=1)
    parser.add_argument('--app-name', type=str, default=description)
    parser.add_argument('--checkpoint', type=str, default='/tmp/pyspark_murder_spree_checkpoint')
    parser.add_argument('--collect-limit', type=int, default=100_000)
    return parser.parse_args()


def get_spark(app_name: str):
    spark = (SparkSession.builder.appName(app_name)
             .config('spark.sql.shuffle.partitions', '200')
             .getOrCreate())
    spark.sparkContext.setLogLevel('WARN')
    return spark


def timed(label, fn):
    print(f'--- {label} ---')
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    print(f'{label} elapsed: {elapsed:.2f} seconds')
    if result is not None:
        print(f'{label} result: {result}')
    return result


def human_bytes(n):
    units = ['B', 'KB', 'MB', 'GB', 'TB']
    size = float(n)
    for unit in units:
        if size < 1024:
            return f'{size:.2f} {unit}'
        size /= 1024
    return f'{size:.2f} PB'


def pickle_size(obj, label):
    try:
        payload = cloudpickle.dumps(obj)
        print(f'{label} pickle size: {human_bytes(len(payload))}')
        return len(payload)
    except Exception as exc:
        print(f'{label} failed to pickle: {type(exc).__name__}: {exc}')
        return None


def banner(title):
    print('' + '=' * 90)
    print(title)
    print('=' * 90)
