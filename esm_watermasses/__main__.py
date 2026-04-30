import argparse
import sys

from esm_watermasses.version import __version__
from esm_watermasses import coords, results


# Command dictionary
commands = {
    'coords': coords,
    'results': results,
}


def main():
    """
    Entry point for the main script ``esm_watermasses``
    """

    # Top level
    desc = 'Postprocessing and water mass transformation for MPAS and POP runs'
    parser = argparse.ArgumentParser(prog='esm_watermasses', description=desc)
    parser.add_argument(
        '-v', '--version', action='version',
        version=f'esm_watermasses {__version__}',
        help='Show version number and exit',
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest='command')
    subparsers.required = True
    for name, module in commands.items():
        subparser = subparsers.add_parser(name, help=module.__doc__)
        module.add_arguments(subparser)
        subparser.set_defaults(func=module.main)

    # Parse args
    args = parser.parse_args()

    # Call command
    args.func(args)


if __name__ == '__main__':
    main()
