"""Offline access traps for demonstrations and synthetic verification."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def offline():
    def blocked(*args, **kwargs):
        raise RuntimeError('Offline demonstration forbids network and credential access.')
    targets=('socket.socket.connect','socket.socket.connect_ex','socket.getaddrinfo',
             'src.data.http.open_request','src.config.get_polygon_api_key',
             'src.data.polygon.get_polygon_api_key','dotenv.load_dotenv')
    with ExitStack() as stack:
        for target in targets:
            stack.enter_context(patch(target,side_effect=blocked))
        yield
