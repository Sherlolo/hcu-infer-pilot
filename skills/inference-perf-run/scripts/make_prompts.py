"""Create fixed-length token-ID JSONL. Replay via the recorded seed and round ID."""
import argparse
import hashlib
import json
import random
import secrets
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--length", type=int, default=131072)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--shared-prefix", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--round-id", help="Use the same ID and seed to replay. Default: fresh ID.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.shared_prefix <= args.length or min(args.count, args.length) < 1:
        parser.error("invalid count, length or prefix")
    if args.round_id is not None and not args.round_id.strip():
        parser.error("round ID must not be empty")
    metadata = Path(str(args.out) + ".meta.json")
    if args.out.exists() or metadata.exists():
        parser.error("choose a new output file and metadata path")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    vocab = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    if not vocab or any(type(token) is not int or token < 0 for token in vocab):
        parser.error("tokenizer has no usable vocabulary or has invalid token IDs")

    round_id = args.round_id or secrets.token_hex(12)
    rng = random.Random(f"{args.seed}:{round_id}")
    prefix = rng.choices(vocab, k=args.shared_prefix)
    digest = hashlib.sha256()
    with args.out.open("xb") as stream:
        for _ in range(args.count):
            ids = prefix + rng.choices(vocab, k=args.length - len(prefix))
            line = json.dumps(ids, separators=(",", ":")).encode("ascii") + b"\n"
            stream.write(line)
            digest.update(line)
    config = {
        "seed": args.seed, "round_id": round_id, "shared_prefix": args.shared_prefix,
        "length": args.length, "count": args.count, "prompts_sha256": digest.hexdigest(),
    }
    with metadata.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
    print(json.dumps(config))


if __name__ == "__main__":
    main()
