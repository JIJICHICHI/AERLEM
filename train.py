import argparse
from aerlem.engine import train
from aerlem.utils import load_config

parser = argparse.ArgumentParser(description="Train the complete AERLEM model")
parser.add_argument("--config", required=True)
args = parser.parse_args()
print(train(load_config(args.config)))
