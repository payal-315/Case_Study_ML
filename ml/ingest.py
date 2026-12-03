import argparse
import time
import requests

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic transactions through the transaction API.")
    parser.add_argument("--count", type=int, default=15_000)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.count <= 20_000:
        parser.error("--count must be between 1 and 20000")
    response = requests.get(f"{args.api_url.rstrip('/')}/api/health", timeout=10)
    response.raise_for_status()
    remaining, created = args.count, 0
    while remaining:
        batch = min(remaining, args.batch_size, 20_000)
        response = requests.post(f"{args.api_url.rstrip('/')}/api/transactions/generate",
                                 json={"count": batch, "seed": 17 + created}, timeout=180)
        response.raise_for_status()
        created += response.json()["count"]
        remaining -= batch
        print(f"Generated {created:,}/{args.count:,} transactions")
        time.sleep(0.05)
    health = requests.get(f"{args.api_url.rstrip('/')}/api/health", timeout=10).json()
    print(f"Complete. Database contains {health['transaction_count']:,} transactions.")

if __name__ == "__main__":
    main()
