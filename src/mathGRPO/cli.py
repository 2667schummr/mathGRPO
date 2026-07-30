import argparse
from mathGRPO import train

def main():
    parser = argparse.ArgumentParser(
        prog="mathGRPO",
        description="RL GRPO for mathematical reasoning"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    args = parser.parse_args()