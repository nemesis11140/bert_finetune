"""串行调用本机单条接口，分别统计首条、连续请求和空闲后的延迟。"""
import argparse
import json
import math
import statistics
import time
from http.client import HTTPConnection


SAMPLES = (
    "店面不大，现包的虾饺倒是鲜得很，下次还会来",
    "菜品口味不错，分量稍微少了点",
    "服务态度很差，问个菜名都嫌我烦",
    "上菜真够快的，隔壁桌都吃完了我的汤还没来",
)


def predict(conn, text):
    body = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
    start = time.perf_counter()
    conn.request("POST", "/api/predict", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    raw = response.read()
    elapsed = (time.perf_counter() - start) * 1000
    data = json.loads(raw)
    if response.status != 200 or data["prediction"]["probs"] is None:
        raise RuntimeError(f"样例未完成模型推理，HTTP {response.status}: {data}")
    return data["latency_ms"], elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--count", type=int, default=40, help="连续请求次数")
    parser.add_argument("--idle", type=int, default=10, help="空闲秒数，0 跳过")
    args = parser.parse_args()
    if args.count < 1 or args.idle < 0:
        parser.error("count 必须为正，idle 不能为负")

    def report(label, pairs):
        for name, values in zip(("推理", "HTTP"), zip(*pairs)):
            if len(values) == 1:
                print(f"{label} {name} (ms)  {values[0]:.1f}")
                continue
            p95 = sorted(values)[math.ceil(len(values) * 0.95) - 1]
            print(f"{label} {name} (ms)  平均 {statistics.mean(values):.1f}"
                  f"  P50 {statistics.median(values):.1f}  P95 {p95:.1f}")

    conn = HTTPConnection("127.0.0.1", args.port, timeout=30)
    try:
        report("首条", [predict(conn, SAMPLES[0])])
        timings = [predict(conn, SAMPLES[i % len(SAMPLES)]) for i in range(args.count)]
        report(f"连续 {args.count} 条", timings)
        if args.idle:
            conn.close()
            time.sleep(args.idle)
            report(f"空闲 {args.idle} 秒后", [predict(conn, SAMPLES[0])])
    finally:
        conn.close()


if __name__ == "__main__":
    main()
