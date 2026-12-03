"""受信注册器限定的TPR/CPT读取worker；由累计预算后端执行。"""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("kind", choices=("tpr", "cpt"))
    args = parser.parse_args()
    if not args.executable.is_absolute() or not args.executable.is_file():
        raise ValueError("GROMACS可执行路径无效")
    inputs = {"tpr": ("-s", "run.tpr"), "cpt": ("-cp", "md.cpt")}
    with Path("diagnostic.txt").open("xb") as output:
        subprocess.run([str(args.executable), "dump", *inputs[args.kind]],
                       stdin=subprocess.DEVNULL, stdout=output, check=True)


if __name__ == "__main__":
    main()
