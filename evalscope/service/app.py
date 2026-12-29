# Copyright (c) Alibaba, Inc. and its affiliates.
"""Flask service for EvalScope evaluation and performance testing."""

import multiprocessing
import os
from datetime import datetime

from flask import Flask, jsonify, send_from_directory

from evalscope.utils.logger import get_logger
from evalscope.version import __version__

from .api_models import ConfigResponse
from .blueprints import bp_eval, bp_perf, bp_reports, bp_tasks
from .responses import json_response
from .utils import OUTPUT_DIR as _DEFAULT_ROOT

logger = get_logger()

# Path to the built React SPA (web/dist).  Resolved relative to the
# repository root so that ``pip install -e .`` works out of the box.
_WEB_DIST = os.path.join(os.path.dirname(__file__), '..', 'web', 'dist')
_WEB_DIST = os.path.abspath(_WEB_DIST)


def create_app(outputs: str | None = None, allow_result_deletion: bool = False) -> Flask:
    """Create and configure the Flask application.

    Args:
        outputs: Root directory for evaluation outputs. If provided, it will be
                 used as the default scan path in the web dashboard.
        allow_result_deletion: Allow deleting saved evaluation and performance
                 results through the web dashboard and API. Disabled by default.
    """
    app = Flask(__name__)
    app.config['ALLOW_RESULT_DELETION'] = allow_result_deletion

    # Store the outputs path in app config so blueprints can access it
    if outputs:
        app.config['OUTPUTS_ROOT'] = os.path.abspath(outputs)
    else:
        app.config['OUTPUTS_ROOT'] = None

    # Ensure non-ASCII characters (e.g. Chinese) are serialised as-is in JSON
    # responses instead of being escaped to \uXXXX sequences.
    app.json.ensure_ascii = False

    # --- CORS (development convenience) -----------------------------------
    try:
        from flask_cors import CORS

        CORS(app)
    except ImportError:
        pass  # flask-cors not installed; same-origin only

    # Register blueprints
    from .blueprints.traces import bp_traces

    app.register_blueprint(bp_traces)
    app.register_blueprint(bp_eval)
    app.register_blueprint(bp_perf)
    app.register_blueprint(bp_reports)
    app.register_blueprint(bp_tasks)

    @app.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint."""
        return jsonify({'status': 'ok', 'service': 'evalscope', 'timestamp': datetime.now().isoformat()})

    @app.route('/api/v1/config', methods=['GET'])
    def get_config():
        """Return runtime configuration for the frontend."""
        outputs_root = app.config.get('OUTPUTS_ROOT')
        return json_response(
            ConfigResponse,
            {
                'outputs_root': outputs_root or _DEFAULT_ROOT,
                'version': __version__,
                'allow_result_deletion': bool(app.config['ALLOW_RESULT_DELETION']),
            },
        )

    # --- SPA static-file serving ------------------------------------------
    if os.path.isdir(_WEB_DIST):

        @app.route('/', defaults={'path': ''})
        @app.route('/<path:path>')
        def serve_spa(path):
            """Serve the React SPA for all non-API routes."""
            file_path = os.path.join(_WEB_DIST, path)
            if path.startswith('assets/'):
                return send_from_directory(_WEB_DIST, path)
            if path and os.path.isfile(file_path):
                return send_from_directory(_WEB_DIST, path)
            response = send_from_directory(_WEB_DIST, 'index.html')
            response.headers['Cache-Control'] = 'no-cache'
            return response

    @app.errorhandler(404)
    def not_found(error):
        return jsonify(
            {
                'error': 'Endpoint not found',
                'available_endpoints': {
                    'GET  /health': 'Health check',
                    'GET  /api/v1/config': 'Get runtime configuration',
                    'GET  /api/v1/reports/media/file': 'Serve a local media file (image/audio/video) by path',
                    'GET  /api/v1/eval/options': 'List evaluation fields and execution choices',
                    'POST /api/v1/eval/preview': 'Preview resolved evaluation settings',
                    'POST /api/v1/eval/invoke': 'Run model evaluation task (blocking)',
                    'GET  /api/v1/eval/benchmarks': 'List supported benchmarks with descriptions',
                    'GET  /api/v1/eval/log': 'Get evaluation log',
                    'GET  /api/v1/eval/progress': 'Get real-time evaluation progress',
                    'GET  /api/v1/eval/report': 'Get HTML evaluation report',
                    'POST /api/v1/eval/resume/invoke': 'Resume a previous evaluation (blocking)',
                    'POST /api/v1/perf/invoke': 'Run performance benchmark task (blocking)',
                    'GET  /api/v1/perf/log': 'Get performance benchmark log',
                    'GET  /api/v1/perf/progress': 'Get real-time performance benchmark progress',
                    'GET  /api/v1/perf/report': 'Get HTML performance benchmark report',
                    'GET  /api/v1/perf/list': 'List historical performance benchmark runs',
                    'GET  /api/v1/perf/detail': 'Get native metadata for a perf run',
                    'GET  /api/v1/perf/runs': 'List individual runs within a perf run',
                    'GET  /api/v1/perf/requests': 'Get paginated per-request records (DB) for a run',
                    'GET  /api/v1/perf/chart': 'Render a single perf chart (Plotly HTML)',
                    'GET  /api/v1/perf/compare/chart': 'Overlay a sweep metric across multiple perf runs',
                    'GET  /api/v1/perf/history/report': 'Get HTML report for a historical perf run',
                    'DELETE /api/v1/perf/run': 'Delete a historical perf run directory',
                    'GET  /api/v1/tasks/active': 'List currently running tasks',
                    'GET  /api/v1/tasks/recent': 'List the latest service-launched tasks',
                    'GET  /api/v1/reports': 'Filterable, paginated report listing',
                    'GET  /api/v1/reports/runs/<run_id>/models/<model_id>': 'Load a single model report',
                    'DELETE /api/v1/reports/runs/<run_id>/models/<model_id>': 'Delete an evaluation report from disk',
                    'GET  /api/v1/reports/runs/<run_id>/models/<model_id>/table': 'Get report data as JSON table',
                    'GET  /api/v1/reports/runs/<run_id>/models/<model_id>/predictions': 'Get model predictions',
                    'GET  /api/v1/reports/runs/<run_id>/models/<model_id>/analysis': 'Get AI analysis text',
                    'GET  /api/v1/reports/runs/<run_id>/models/<model_id>/charts/<chart_type>': 'Render a single-report chart',  # noqa: E501
                    'GET  /api/v1/reports/runs/<run_id>/html': 'Get HTML report file',
                    'GET  /api/v1/reports/charts/<chart_type>': 'Render a multi-report comparison chart',
                },
            }
        ), 404

    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f'Internal server error: {str(error)}')
        return jsonify({'error': 'Internal server error', 'message': str(error)}), 500

    return app


def run_service(
    host: str = '0.0.0.0',
    port: int = 9000,
    debug: bool = False,
    outputs: str | None = None,
    allow_result_deletion: bool = False,
) -> None:
    """Run the Flask service.

    Args:
        outputs: Root directory for evaluation outputs. If provided, the web
                 dashboard will use this as the default scan path instead of
                 ``./outputs``.
        allow_result_deletion: Allow deleting saved evaluation and performance
                 results through the web dashboard and API. Disabled by default.
    """

    # Force the multiprocessing start method to 'spawn' to avoid issues with
    # model loading in forked child processes on some platforms.
    multiprocessing.set_start_method('spawn', force=True)
    app = create_app(outputs=outputs, allow_result_deletion=allow_result_deletion)

    logger.info(f'Starting EvalScope service on {host}:{port}')
    logger.info('Available endpoints:')
    logger.info('  GET  /health                         - Health check')
    logger.info('  GET  /api/v1/eval/options            - List evaluation fields and execution choices')
    logger.info('  POST /api/v1/eval/preview           - Preview resolved evaluation settings')
    logger.info('  POST /api/v1/eval/invoke             - Run model evaluation task (blocking)')
    logger.info('  GET  /api/v1/eval/benchmarks         - List supported benchmarks with descriptions')
    logger.info('  GET  /api/v1/eval/log                - Get evaluation log')
    logger.info('  GET  /api/v1/eval/progress           - Get real-time evaluation progress')
    logger.info('  GET  /api/v1/eval/report             - Get HTML evaluation report')
    logger.info('  POST /api/v1/eval/resume/invoke      - Resume a previous evaluation (blocking)')
    logger.info('  POST /api/v1/perf/invoke             - Run performance benchmark task (blocking)')
    logger.info('  GET  /api/v1/perf/log                - Get performance benchmark log')
    logger.info('  GET  /api/v1/perf/progress           - Get real-time performance benchmark progress')
    logger.info('  GET  /api/v1/perf/report             - Get HTML performance benchmark report')
    logger.info('  GET  /api/v1/perf/list               - List historical performance benchmark runs')
    logger.info('  GET  /api/v1/perf/compare/chart      - Overlay a sweep metric across multiple perf runs')
    logger.info('  GET  /api/v1/perf/history/report     - Get HTML report for a historical perf run')
    logger.info('Refer to docs for parameters: https://evalscope.readthedocs.io/en/latest/user_guides/service.html')

    # Print a user-friendly dashboard URL
    display_host = host if host != '0.0.0.0' else '127.0.0.1'
    dashboard_url = f'http://{display_host}:{port}/dashboard'
    logger.info(f'Dashboard: {dashboard_url}')
    print(f'\n  🌐 EvalScope Dashboard: {dashboard_url}\n')

    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    run_service()
