# Copyright (c) Alibaba, Inc. and its affiliates.
from evalscope.cli.base import ArgumentParserWithSubParsers, CLICommand


def subparser_func(args):
    """Function which will be called for a specific sub parser."""
    return EvalCMD(args)


class EvalCMD(CLICommand):
    name = 'eval'

    def __init__(self, args):
        self.args = args

    @staticmethod
    def define_args(parsers: ArgumentParserWithSubParsers) -> None:
        """define args for create pipeline template command."""
        from evalscope.arguments import add_argument

        parser = parsers.add_parser(EvalCMD.name)
        add_argument(parser)
        parser.set_defaults(func=subparser_func)

    def execute(self):
        from evalscope.run import run_task

        # ``--analysis-config`` is not a TaskConfig field; fold it into ``analysis_report``.
        analysis_config = vars(self.args).pop('analysis_config', None)
        if analysis_config:
            from evalscope.api.analysis import AnalysisReportConfig

            self.args.analysis_report = AnalysisReportConfig.from_source(analysis_config)

        run_task(self.args)
