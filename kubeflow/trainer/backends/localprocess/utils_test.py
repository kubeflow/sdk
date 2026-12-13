# Copyright 2026 The Kubeflow Authors.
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

"""Unit tests for the LocalProcessBackend utils in the Kubeflow Trainer SDK."""

import os

from kubeflow.trainer.backends.localprocess import constants as local_constants
from kubeflow.trainer.backends.localprocess.utils import get_local_runtime_trainer
from kubeflow.trainer.constants import constants

VENV_DIR = "/tmp/test-venv"


def test_torch_command_pins_local_addr_to_loopback() -> None:
    """Torch jobs must not derive the rendezvous address from the hostname.

    Since torch 2.12 a bare single-node torchrun uses c10d with
    MASTER_ADDR from socket.getfqdn() when no local address is given,
    which hangs until timeout when the hostname does not resolve (#1058).
    """
    trainer = get_local_runtime_trainer(
        runtime_name=constants.DEFAULT_TRAINING_RUNTIME,
        venv_dir=VENV_DIR,
        framework=local_constants.TORCH_FRAMEWORK_TYPE,
    )

    assert trainer.command == (
        os.path.join(VENV_DIR, "bin", local_constants.TORCH_COMMAND),
        "--local-addr=127.0.0.1",
    )


def test_non_torch_command_is_unchanged() -> None:
    """Non-torch frameworks keep the plain python entrypoint."""
    trainer = get_local_runtime_trainer(
        runtime_name=constants.DEFAULT_TRAINING_RUNTIME,
        venv_dir=VENV_DIR,
        framework="jax",
    )

    assert trainer.command == (os.path.join(VENV_DIR, "bin", local_constants.DEFAULT_COMMAND),)
