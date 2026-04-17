import argparse


def str2bool(value):
    if isinstance(value, bool):
        return value

    normalized = value.lower()
    if normalized in {"yes", "true", "t", "y", "1"}:
        return True
    if normalized in {"no", "false", "f", "n", "0"}:
        return False

    raise argparse.ArgumentTypeError("Boolean value expected.")
