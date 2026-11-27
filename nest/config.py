"""--config support shared by the plaid_dataset, train and predict scripts.

The config is a JSON object whose keys are option names without "--".
Priority: defaults < config file < command line. Keys starting with "_" are
ignored, so they can be used as comments.
"""

import argparse
import difflib
import json
import sys


def add_config_option(parser):
    parser.add_argument(
        "--config",
        default=None,
        help="JSON file of options (keys are the option names without --); "
        "command-line options override it",
    )


def json_object_type(func):
    """Lets a config give this option as a JSON object."""
    func.json_object = True
    return func


def config_to_argv(parser, config, path):
    # Going through argv means argparse checks types and choices for us.
    if not isinstance(config, dict):
        parser.error("%s: a config must be a JSON object {...}" % path)
    actions = {
        a.dest: a for a in parser._actions if a.option_strings and a.dest != "help"
    }
    argv = []
    for key, value in config.items():
        if key.startswith("_") or key == "config":
            continue
        if key not in actions:
            close = difflib.get_close_matches(key, list(actions), n=1)
            parser.error(
                "%s: unknown option %r%s"
                % (path, key, " (did you mean %r?)" % close[0] if close else "")
            )
        action, flag = actions[key], actions[key].option_strings[0]
        if action.nargs == 0:
            if not isinstance(value, bool):
                parser.error("%s: %r must be true or false" % (path, key))
            if value:
                argv.append(flag)
        elif value is None:
            continue
        elif isinstance(value, list) and action.nargs == "+":
            if not value or not all(isinstance(v, str) for v in value):
                parser.error("%s: %r must be a non-empty list of names" % (path, key))
            argv += [flag, *value]
        elif isinstance(value, (dict, bool)) and getattr(
            action.type, "json_object", False
        ):
            argv += [flag, json.dumps(value)]
        elif isinstance(value, (bool, list, dict)):
            parser.error("%s: %r cannot be %s" % (path, key, json.dumps(value)))
        else:
            argv += [flag, str(value)]
    return argv


def parse_args(parser, argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    path = pre.parse_known_args(argv)[0].config
    if path is not None:
        try:
            with open(path) as f:
                config = json.load(f)
        except (OSError, ValueError) as e:
            parser.error("--config %s: %s" % (path, e))
        argv = config_to_argv(parser, config, path) + argv
    return parser.parse_args(argv)


def defaults(parser):
    return {
        a.dest: a.default
        for a in parser._actions
        if a.option_strings and a.dest not in ("help", "config")
    }
