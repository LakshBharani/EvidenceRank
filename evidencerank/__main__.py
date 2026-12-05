import argparse
from .pipeline import prepare, train, evaluate


def main():
    parser = argparse.ArgumentParser(description='Supervised SciFact reranking and compression experiments')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'train', 'evaluate', 'export', 'benchmark'):
        p = sub.add_parser(name)
        p.add_argument('data_dir')
        p.add_argument('run_dir')
        if name == 'train':
            p.add_argument('--device', choices=('auto', 'cpu', 'mps'), default='auto')
    args = parser.parse_args()
    try:
        if args.command == 'train':
            train(args.data_dir, args.run_dir, args.device)
        elif args.command == 'prepare':
            prepare(args.data_dir, args.run_dir)
        elif args.command == 'evaluate':
            evaluate(args.data_dir, args.run_dir)
        else:
            from .deployment import export, benchmark
            (export if args.command == 'export' else benchmark)(args.data_dir, args.run_dir)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
