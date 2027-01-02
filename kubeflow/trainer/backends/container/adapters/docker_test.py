# Copyright The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Unit tests for DockerClientAdapter.

The Docker SDK client is mocked, so no Docker daemon or network is required.
"""

from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter


@pytest.fixture
def client() -> MagicMock:
    """Mocked Docker SDK client injected into the adapter."""
    return MagicMock()


@pytest.fixture
def adapter(client: MagicMock) -> DockerClientAdapter:
    """DockerClientAdapter wired to a mocked Docker SDK client.

    Built with ``__new__`` so ``__init__`` never imports the real ``docker`` package: pytest puts
    this directory on ``sys.path``, where ``docker.py`` would shadow the SDK of the same name.
    """
    instance = DockerClientAdapter.__new__(DockerClientAdapter)
    instance.client = client
    return instance


def make_container(**attrs: Any) -> MagicMock:
    container = MagicMock()
    for key, value in attrs.items():
        setattr(container, key, value)
    return container


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="no host uses environment defaults",
            config={"args": {}},
            expected_output={
                "client_factory": "from_env",
                "from_env_calls": [call()],
                "docker_client_calls": [],
            },
        ),
        TestCase(
            name="explicit host connects to that host",
            config={"args": {"host": "unix:///custom.sock"}},
            expected_output={
                "client_factory": "DockerClient",
                "from_env_calls": [],
                "docker_client_calls": [call(base_url="unix:///custom.sock")],
            },
        ),
        TestCase(
            name="missing docker package raises a helpful ImportError",
            expected_status=FAILED,
            config={"args": {}, "docker_installed": False},
            expected_error=ImportError,
        ),
    ],
)
def test_init(test_case: TestCase) -> None:
    """Test DockerClientAdapter.__init__ builds the Docker client or explains how to install it."""
    print("Executing test:", test_case.name)
    fake_docker = MagicMock()
    docker_module = fake_docker if test_case.config.get("docker_installed", True) else None

    with patch.dict("sys.modules", {"docker": docker_module}):
        if test_case.expected_status == SUCCESS:
            adapter = DockerClientAdapter(**test_case.config["args"])
            expected = test_case.expected_output
            client_factory = getattr(fake_docker, expected["client_factory"])
            assert adapter.client is client_factory.return_value
            assert fake_docker.from_env.call_args_list == expected["from_env_calls"]
            assert fake_docker.DockerClient.call_args_list == expected["docker_client_calls"]
            assert adapter._runtime_type == "docker"
        else:
            with pytest.raises(test_case.expected_error, match=r"pip install kubeflow\[docker\]"):
                DockerClientAdapter(**test_case.config["args"])
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="existing network is reused without creating a new one",
            config={"network_exists": True},
            expected_output={"result": "net", "create_calls": []},
        ),
        TestCase(
            name="missing network is created with the given labels",
            config={"network_exists": False},
            expected_output={
                "result": "net",
                "create_calls": [call(name="net", check_duplicate=True, labels={"k": "v"})],
            },
        ),
    ],
)
def test_create_network(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.create_network reuses or creates the network."""
    print("Executing test:", test_case.name)
    if not test_case.config["network_exists"]:
        client.networks.get.side_effect = Exception("not found")

    result = adapter.create_network("net", {"k": "v"})

    assert result == test_case.expected_output["result"]
    client.networks.get.assert_called_once_with("net")
    assert client.networks.create.call_args_list == test_case.expected_output["create_calls"]
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="existing network is removed",
            config={"network_exists": True},
            expected_output={"remove_calls": [call()]},
        ),
        TestCase(
            name="lookup error is ignored and nothing is removed",
            config={"network_exists": False},
            expected_output={"remove_calls": []},
        ),
        TestCase(
            name="removal error is ignored",
            config={"network_exists": True, "remove_error": Exception("active endpoints")},
            expected_output={"remove_calls": [call()]},
        ),
    ],
)
def test_delete_network(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.delete_network removes the network and ignores errors."""
    print("Executing test:", test_case.name)
    network = client.networks.get.return_value
    network.remove.side_effect = test_case.config.get("remove_error")
    if not test_case.config["network_exists"]:
        client.networks.get.side_effect = Exception("not found")

    adapter.delete_network("net")

    client.networks.get.assert_called_once_with("net")
    assert network.remove.call_args_list == test_case.expected_output["remove_calls"]
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="container runs detached and its id is returned",
            config={
                "args": {
                    "image": "img:1",
                    "command": ["python", "-c", "print(1)"],
                    "name": "job-0",
                    "network_id": "net",
                    "environment": {"A": "1"},
                    "labels": {"l": "v"},
                    "volumes": {"/host": {"bind": "/c", "mode": "rw"}},
                    "working_dir": "/work",
                },
            },
            expected_output={
                "container_id": "abc123",
                "run_kwargs": {
                    "image": "img:1",
                    "command": ("python", "-c", "print(1)"),
                    "name": "job-0",
                    "detach": True,
                    "working_dir": "/work",
                    "network": "net",
                    "environment": {"A": "1"},
                    "labels": {"l": "v"},
                    "volumes": {"/host": {"bind": "/c", "mode": "rw"}},
                    "auto_remove": False,
                },
            },
        ),
        TestCase(
            name="empty environment, labels and volumes are passed through unchanged",
            config={
                "args": {
                    "image": "img:1",
                    "command": ["true"],
                    "name": "job-1",
                    "network_id": "net",
                    "environment": {},
                    "labels": {},
                    "volumes": {},
                    "working_dir": "/",
                },
            },
            expected_output={
                "container_id": "abc123",
                "run_kwargs": {
                    "image": "img:1",
                    "command": ("true",),
                    "name": "job-1",
                    "detach": True,
                    "working_dir": "/",
                    "network": "net",
                    "environment": {},
                    "labels": {},
                    "volumes": {},
                    "auto_remove": False,
                },
            },
        ),
        TestCase(
            name="docker error propagates to the caller",
            expected_status=FAILED,
            config={
                "args": {
                    "image": "missing:1",
                    "command": ["true"],
                    "name": "job-2",
                    "network_id": "net",
                    "environment": {},
                    "labels": {},
                    "volumes": {},
                    "working_dir": "/",
                },
                "error": RuntimeError("image not found"),
            },
            expected_error=RuntimeError,
        ),
    ],
)
def test_create_and_start_container(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.create_and_start_container starts a detached container."""
    print("Executing test:", test_case.name)
    if test_case.expected_status == SUCCESS:
        client.containers.run.return_value = make_container(id="abc123")
        container_id = adapter.create_and_start_container(**test_case.config["args"])
        assert container_id == test_case.expected_output["container_id"]
        client.containers.run.assert_called_once_with(**test_case.expected_output["run_kwargs"])
    else:
        client.containers.run.side_effect = test_case.config["error"]
        with pytest.raises(test_case.expected_error, match="image not found"):
            adapter.create_and_start_container(**test_case.config["args"])
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="streaming logs decode bytes and keep str chunks",
            config={"follow": True, "logs": [b"line1\n", "line2\n"]},
            expected_output=["line1\n", "line2\n"],
        ),
        TestCase(
            name="non-streaming bytes logs are decoded",
            config={"follow": False, "logs": b"all logs"},
            expected_output=["all logs"],
        ),
        TestCase(
            name="non-streaming str logs are passed through",
            config={"follow": False, "logs": "all logs"},
            expected_output=["all logs"],
        ),
        TestCase(
            name="undecodable bytes are dropped instead of raising",
            config={"follow": False, "logs": b"ok\xff"},
            expected_output=["ok"],
        ),
    ],
)
def test_container_logs(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.container_logs decodes streamed and non-streamed logs."""
    print("Executing test:", test_case.name)
    container = make_container()
    container.logs.return_value = test_case.config["logs"]
    client.containers.get.return_value = container
    follow = test_case.config["follow"]

    output = list(adapter.container_logs("abc", follow=follow))

    assert output == test_case.expected_output
    container.logs.assert_called_once_with(stream=follow, follow=follow)
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="image found locally returns True",
            config={"image_found": True},
            expected_output=True,
        ),
        TestCase(
            name="image lookup error returns False",
            config={"image_found": False},
            expected_output=False,
        ),
    ],
)
def test_image_exists(test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock) -> None:
    """Test DockerClientAdapter.image_exists reports whether the image is available locally."""
    print("Executing test:", test_case.name)
    if not test_case.config["image_found"]:
        client.images.get.side_effect = Exception("not found")

    assert adapter.image_exists("img:1") is test_case.expected_output
    client.images.get.assert_called_once_with("img:1")
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="bytes output is decoded",
            config={"output": b"hello"},
            expected_output="hello",
        ),
        TestCase(
            name="str output is passed through",
            config={"output": "hello"},
            expected_output="hello",
        ),
        TestCase(
            name="bytearray output is decoded",
            config={"output": bytearray(b"hello")},
            expected_output="hello",
        ),
        TestCase(
            name="docker failure is wrapped in RuntimeError",
            expected_status=FAILED,
            config={"error": Exception("daemon down")},
            expected_error=RuntimeError,
        ),
    ],
)
def test_run_oneoff_container(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.run_oneoff_container returns output or raises RuntimeError."""
    print("Executing test:", test_case.name)
    if test_case.expected_status == SUCCESS:
        client.containers.run.return_value = test_case.config["output"]
        assert adapter.run_oneoff_container("img", ["echo", "hello"]) == test_case.expected_output
        client.containers.run.assert_called_once_with(
            image="img", command=("echo", "hello"), detach=False, remove=True
        )
    else:
        client.containers.run.side_effect = test_case.config["error"]
        with pytest.raises(test_case.expected_error, match="One-off container failed to run"):
            adapter.run_oneoff_container("img", ["echo", "hello"])
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="running container has no exit code",
            config={"status": "running", "attrs": {}},
            expected_output=("running", None),
        ),
        TestCase(
            name="exited container reports its exit code",
            config={"status": "exited", "attrs": {"State": {"ExitCode": 3}}},
            expected_output=("exited", 3),
        ),
        TestCase(
            name="exited container with exit code 0 reports success",
            config={"status": "exited", "attrs": {"State": {"ExitCode": 0}}},
            expected_output=("exited", 0),
        ),
        TestCase(
            name="exited container without state has no exit code",
            config={"status": "exited", "attrs": {}},
            expected_output=("exited", None),
        ),
        TestCase(
            name="container lookup error reports unknown status",
            config={"lookup_fails": True},
            expected_output=("unknown", None),
        ),
    ],
)
def test_container_status(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.container_status reports status and exit code."""
    print("Executing test:", test_case.name)
    if test_case.config.get("lookup_fails", False):
        client.containers.get.side_effect = Exception("gone")
    else:
        client.containers.get.return_value = make_container(
            status=test_case.config["status"], attrs=test_case.config["attrs"]
        )

    assert adapter.container_status("abc") == test_case.expected_output
    client.containers.get.assert_called_once_with("abc")
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="returns IP of the requested network",
            config={
                "networks": {"other": {"IPAddress": "10.0.0.2"}, "net": {"IPAddress": "10.0.0.9"}}
            },
            expected_output="10.0.0.9",
        ),
        TestCase(
            name="falls back to first network with an IP",
            config={"networks": {"a": {"IPAddress": ""}, "b": {"IPAddress": "10.0.0.5"}}},
            expected_output="10.0.0.5",
        ),
        TestCase(
            name="returns None when no network has an IP",
            config={"networks": {"a": {"IPAddress": ""}}},
            expected_output=None,
        ),
        TestCase(
            name="returns None when container has no networks",
            config={"networks": {}},
            expected_output=None,
        ),
        TestCase(
            name="returns None when container lookup fails",
            config={"lookup_fails": True},
            expected_output=None,
        ),
    ],
)
def test_get_container_ip(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.get_container_ip finds the IP on the given network."""
    print("Executing test:", test_case.name)
    lookup_fails = test_case.config.get("lookup_fails", False)
    container = make_container(
        attrs={"NetworkSettings": {"Networks": test_case.config.get("networks", {})}}
    )
    if lookup_fails:
        client.containers.get.side_effect = Exception("gone")
    else:
        client.containers.get.return_value = container

    assert adapter.get_container_ip("abc", "net") == test_case.expected_output
    client.containers.get.assert_called_once_with("abc")
    if not lookup_fails:
        container.reload.assert_called_once_with()
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="containers are mapped to summaries and filters are passed through",
            config={
                "args": {"filters": {"label": ["job=a"]}},
                "containers": [
                    {
                        "id": "c1",
                        "name": "first",
                        "labels": {"job": "a"},
                        "status": "running",
                        "attrs": {"Created": "2025-01-01"},
                    },
                    {"id": "c2", "name": "second", "labels": {}, "status": "exited", "attrs": {}},
                ],
            },
            expected_output=[
                {
                    "id": "c1",
                    "name": "first",
                    "labels": {"job": "a"},
                    "status": "running",
                    "created": "2025-01-01",
                },
                {"id": "c2", "name": "second", "labels": {}, "status": "exited", "created": ""},
            ],
        ),
        TestCase(
            name="no filters lists all containers without filtering",
            config={"args": {}, "containers": []},
            expected_output=[],
        ),
        TestCase(
            name="docker error returns an empty list",
            config={"args": {}, "list_fails": True},
            expected_output=[],
        ),
    ],
)
def test_list_containers(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.list_containers maps containers to summaries."""
    print("Executing test:", test_case.name)
    if test_case.config.get("list_fails", False):
        client.containers.list.side_effect = Exception("boom")
    else:
        client.containers.list.return_value = [
            make_container(**container) for container in test_case.config["containers"]
        ]
    args = test_case.config["args"]

    result = adapter.list_containers(**args)

    assert result == test_case.expected_output
    client.containers.list.assert_called_once_with(all=True, filters=args.get("filters"))
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="network summary includes its labels",
            config={"attrs": {"Labels": {"k": "v"}}},
            expected_output={"id": "n1", "name": "net", "labels": {"k": "v"}},
        ),
        TestCase(
            name="network without labels reports empty labels",
            config={"attrs": {}},
            expected_output={"id": "n1", "name": "net", "labels": {}},
        ),
        TestCase(
            name="network lookup error returns None",
            config={"lookup_fails": True},
            expected_output=None,
        ),
    ],
)
def test_get_network(test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock) -> None:
    """Test DockerClientAdapter.get_network returns a network summary or None."""
    print("Executing test:", test_case.name)
    if test_case.config.get("lookup_fails", False):
        client.networks.get.side_effect = Exception("not found")
    else:
        network = MagicMock(id="n1", attrs=test_case.config["attrs"])
        network.name = "net"
        client.networks.get.return_value = network

    assert adapter.get_network("net") == test_case.expected_output
    client.networks.get.assert_called_once_with("net")
    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="dict result returns StatusCode",
            config={"result": {"StatusCode": 7}},
            expected_output=7,
        ),
        TestCase(
            name="dict result without StatusCode defaults to 0",
            config={"result": {}},
            expected_output=0,
        ),
        TestCase(
            name="non-dict result is coerced to int",
            config={"result": "4"},
            expected_output=4,
        ),
        TestCase(
            name="timeout error is raised as TimeoutError",
            expected_status=FAILED,
            config={"error": Exception("Read timeout expired")},
            expected_error=TimeoutError,
        ),
        TestCase(
            name="other errors propagate unchanged",
            expected_status=FAILED,
            config={"error": ValueError("bad id")},
            expected_error=ValueError,
        ),
    ],
)
def test_wait_for_container(
    test_case: TestCase, adapter: DockerClientAdapter, client: MagicMock
) -> None:
    """Test DockerClientAdapter.wait_for_container returns the exit code or raises."""
    print("Executing test:", test_case.name)
    container = make_container()
    client.containers.get.return_value = container

    if test_case.expected_status == SUCCESS:
        container.wait.return_value = test_case.config["result"]
        assert adapter.wait_for_container("abc", timeout=5) == test_case.expected_output
        container.wait.assert_called_once_with(timeout=5)
    else:
        container.wait.side_effect = test_case.config["error"]
        with pytest.raises(test_case.expected_error):
            adapter.wait_for_container("abc", timeout=5)
    print("test execution complete")
