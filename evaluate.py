import argparse, json
from aerlem.engine import evaluate
from aerlem.utils import load_config

parser = argparse.ArgumentParser(description="Evaluate a trained AERLEM checkpoint")
parser.add_argument("--config", required=True); parser.add_argument("--checkpoint", required=True)
parser.add_argument("--split", default="test", choices=("dev", "test"))
args = parser.parse_args()
print(json.dumps(evaluate(load_config(args.config), args.checkpoint, args.split), indent=2))
