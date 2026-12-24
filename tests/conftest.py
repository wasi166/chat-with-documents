"""Shared test setup. The API needs a login since Step 10; the older tests are about
other things, so they run as an already-logged-in user unless marked `real_auth`."""

import pytest

import api.main as main
from rag.auth import User


@pytest.fixture(autouse=True)
def logged_in(request):
    if request.node.get_closest_marker("real_auth"):
        yield
        return
    main.app.dependency_overrides[main.current_user] = lambda: User(1, "tester")
    yield
    main.app.dependency_overrides.clear()
