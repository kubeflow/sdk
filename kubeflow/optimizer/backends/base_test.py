# Copyright 2025 The Kubeflow Authors.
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

"""Unit tests for Optimizer RuntimeBackend interface and client initialization."""

from __future__ import annotations

from typing import Any, get_type_hints
from unittest.mock import Mock, patch

import pytest

from kubeflow.optimizer.api.optimizer_client import OptimizerClient
from kubeflow.optimizer.backends.base import RuntimeBackend
from kubeflow.optimizer.backends.kubernetes.backend import KubernetesBackend
from kubeflow.optimizer.types.algorithm_types import BaseAlgorithm


def test_runtime_backend_optimize_uses_base_algorithm():
    """Verify RuntimeBackend.optimize accepts BaseAlgorithm subclasses like KubernetesBackend."""
    base_hints = get_type_hints(RuntimeBackend.optimize)
    k8s_hints = get_type_hints(KubernetesBackend.optimize)

    assert base_hints["algorithm"] == BaseAlgorithm | None
    assert base_hints["algorithm"] == k8s_hints["algorithm"]


def test_optimizer_client_defaults_when_backend_config_is_none():
    """Verify OptimizerClient uses KubernetesBackendConfig when backend_config is None."""
    with patch("kubeflow.optimizer.api.optimizer_client.KubernetesBackend", return_value=Mock()):
        client = OptimizerClient(backend_config=None)
        assert client.backend is not None


@pytest.mark.parametrize("invalid_config", [{}, "", [], False, 0])
def test_optimizer_client_rejects_falsy_non_none_backend_config(invalid_config: Any):
    """Verify OptimizerClient rejects falsy non-None backend_config values."""
    with pytest.raises(ValueError, match="Invalid backend config"):
        OptimizerClient(backend_config=invalid_config)
