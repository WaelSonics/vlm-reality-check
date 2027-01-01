import threading

import pytest

from fake_server import fake_server
from serving_check.draw import draw


@pytest.fixture(scope="session")
def questions(tmp_path_factory):
    """The full question set, drawn once for all tests."""
    folder = tmp_path_factory.mktemp("questions")
    draw(folder)
    return folder


@pytest.fixture(scope="session")
def serve(questions):
    """Start fake servers on a free port, stop them after the tests."""
    servers = []

    def start(**options):
        server = fake_server(questions, **options)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        server.url = f"http://127.0.0.1:{server.server_port}"
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()
