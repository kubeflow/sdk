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

"""Constants shared by the workspace packager, bootstrap and stores."""

# File name of the snapshot archive, both inside the store and at the pod mount path.
ARCHIVE_FILENAME = "workspace.tar.gz"

# Where stores mount the snapshot archive inside the training containers (read-only).
SNAPSHOT_MOUNT_PATH = "/workspace/.snapshot"

# Default directory the bootstrap extracts the workspace into. Users can override it at
# runtime with the KUBEFLOW_WORKSPACE_DIR environment variable.
DEFAULT_WORKSPACE_DIR = "/workspace/code"

# Environment variable that holds the extraction directory inside the training containers.
WORKSPACE_DIR_ENV = "KUBEFLOW_WORKSPACE_DIR"

# Environment variable that exposes the snapshot sha256 to the training code.
WORKSPACE_SHA256_ENV = "KUBEFLOW_WORKSPACE_SHA256"

# Name of the Pod volume that carries the snapshot archive.
VOLUME_NAME = "kubeflow-workspace"

# Per-project ignore file, read in addition to .gitignore.
KFIGNORE_FILENAME = ".kfignore"

# Git ignore file name; honoured at the workspace root and in every sub-directory.
GITIGNORE_FILENAME = ".gitignore"

# Paths that never belong in a workspace snapshot, whatever the ignore files say.
DEFAULT_EXCLUDES = (".git/", "__pycache__/", "*.pyc", ".ipynb_checkpoints/")

# Well-known secret files. Snapshots are stored unencrypted, so these are left out unless
# the user names them explicitly in ``include``.
SECRET_EXCLUDES = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa*",
    ".netrc",
    ".aws/",
    ".ssh/",
    ".kube/",
)

# Metadata keys put on the store object and on the TrainJob.
TRAINJOB_NAME_LABEL = "trainer.kubeflow.org/trainjob-name"
MANAGED_BY_LABEL = "app.kubernetes.io/managed-by"
MANAGED_BY_VALUE = "kubeflow-sdk"
WORKSPACE_SHA256_ANNOTATION = "trainer.kubeflow.org/workspace-sha256"
WORKSPACE_STORE_ANNOTATION = "trainer.kubeflow.org/workspace-store"
WORKSPACE_REF_ANNOTATION = "trainer.kubeflow.org/workspace-ref"

# Kubernetes rejects ConfigMaps larger than 1 MiB. Keep headroom for metadata and labels.
CONFIGMAP_MAX_SIZE_BYTES = 900 * 1024

# Infix of the ConfigMap that stores a TrainJob's snapshot: <job-name>-workspace-<suffix>,
# where <suffix> is random per upload so that no two submissions share a ConfigMap.
CONFIGMAP_NAME_SUFFIX = "-workspace"

# Key of WorkspaceRef.extra that holds the submission id: the random per-upload suffix.
# The bootstrap scopes restored trees to it, so another submission never reuses them.
SUBMISSION_EXTRA_KEY = "submission"

# Length and alphabet of the random per-upload suffix of the ConfigMap name.
CONFIGMAP_RANDOM_SUFFIX_LENGTH = 5
CONFIGMAP_RANDOM_SUFFIX_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
