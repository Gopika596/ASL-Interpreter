"""Entry point for the AI-Based Real-Time Sign Language Translator.

Usage:
    py main.py run                         Launch the real-time translator
    py main.py collect                     Collect training samples (interactive)
    py main.py collect --label A           Collect samples for a single label
    py main.py collect --label A --samples 400
    py main.py train                       Train the CNN/MLP gesture model
"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="AI-Based Real-Time Sign Language Translator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run", help="Launch the real-time camera translator")

    p_collect = sub.add_parser("collect", help="Collect gesture training data")
    p_collect.add_argument("--label", type=str, default=None,
                           help="Static label to record first (e.g. A)")
    p_collect.add_argument("--word", type=str, default=None,
                           help="Dynamic word/phrase to record first, e.g. HELLO")
    p_collect.add_argument("--samples", type=int, default=None,
                           help="Frames per static label (default 300)")
    p_collect.add_argument("--reps", type=int, default=None,
                           help="Sequence repetitions per word (default 20)")

    sub.add_parser("train", help="Train the gesture recognition model")

    args = parser.parse_args()

    if args.command == "run":
        from src.app import run
        run()
    elif args.command == "collect":
        from src.collector import run_collect
        run_collect(label=args.label, samples=args.samples,
                    word=args.word, reps=args.reps)
    elif args.command == "train":
        from src.train import run_train
        run_train()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
