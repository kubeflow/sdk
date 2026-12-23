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

from collections.abc import Callable, Iterator
import copy
import logging
import multiprocessing
import os
import random
import re
import string
import time
from typing import Any
import uuid

from kubeflow_trainer_api import models
from kubernetes import client, config, watch

import kubeflow.common.constants as common_constants
from kubeflow.common.types import KubernetesBackendConfig
import kubeflow.common.utils as common_utils
from kubeflow.trainer.backends.base import RuntimeBackend
import kubeflow.trainer.backends.kubernetes.utils as utils
import kubeflow.trainer.backends.kubernetes.workspace as k8s_workspace
from kubeflow.trainer.constants import constants
from kubeflow.trainer.options.common import WORKSPACE_KEY, Workspace
from kubeflow.trainer.types import types
from kubeflow.trainer.workspace import constants as workspace_constants, packager
from kubeflow.trainer.workspace.stores import ConfigMapStore, WorkspaceStore
from kubeflow.trainer.workspace.types import WorkspaceRef, WorkspaceSnapshot

logger = logging.getLogger(__name__)


class KubernetesBackend(RuntimeBackend):
    def __init__(self, cfg: KubernetesBackendConfig):
        if cfg.namespace is None:
            cfg.namespace = common_utils.get_default_target_namespace(cfg.context)

        # If client configuration is not set, use kube-config to access Kubernetes APIs.
        if cfg.client_configuration is None:
            # Load kube-config or in-cluster config.
            if cfg.config_file or not common_utils.is_running_in_k8s():
                config.load_kube_config(config_file=cfg.config_file, context=cfg.context)
            else:
                config.load_incluster_config()

        k8s_client = client.ApiClient(cfg.client_configuration)
        self.custom_api = client.CustomObjectsApi(k8s_client)
        self.core_api = client.CoreV1Api(k8s_client)

        self.namespace = cfg.namespace

        # Perform control-plane version metadata verification.
        self.verify_backend()

    def verify_backend(self) -> None:
        """Verify that the Trainer control plane exposes version metadata.

        This check only ensures that the public control-plane ConfigMap exists
        and contains a ``kubeflow_trainer_version`` field. It does not
        enforce version compatibility and never raises.
        """

        system_namespace = common_utils.get_component_namespace(
            common_constants.KUBEFLOW_SYSTEM_NAMESPACE_ENV_VAR,
            default="kubeflow-system",
        )
        config_map_name = "kubeflow-trainer-public"

        try:
            _ = self.core_api.read_namespaced_config_map(
                name=config_map_name,
                namespace=system_namespace,
            ).data["kubeflow_trainer_version"]
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Trainer control-plane version info is not available: "
                f"unable to read 'kubeflow_trainer_version' from ConfigMap "
                f"'{config_map_name}' in namespace '{system_namespace}': {e}. "
                "If your Trainer control-plane is installed in a different namespace, "
                "set the KUBEFLOW_SYSTEM_NAMESPACE environment variable accordingly."
            )
            return

    def list_runtimes(self) -> list[types.Runtime]:
        """List available runtimes, preferring namespaced over cluster-scoped for duplicates.

        If a TrainingRuntime with the same name exists in both the namespace and cluster scope,
        only the namespaced runtime is returned. Cluster-scoped runtimes are still returned
        when there is no namespaced runtime with the same name.
        """
        result: list[types.Runtime] = []

        cluster_thread = self.custom_api.list_cluster_custom_object(
            constants.GROUP,
            constants.VERSION,
            constants.CLUSTER_TRAINING_RUNTIME_PLURAL,
            async_req=True,
        )

        namespace_thread = self.custom_api.list_namespaced_custom_object(
            constants.GROUP,
            constants.VERSION,
            self.namespace,
            constants.TRAINING_RUNTIME_PLURAL,
            async_req=True,
        )

        # Fetch namespace-scoped TrainingRuntimes.
        namespace_runtimes = None
        try:
            namespace_runtimes = models.TrainerV1alpha1TrainingRuntimeList.from_dict(
                namespace_thread.get(common_constants.DEFAULT_TIMEOUT)
            )
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(f"Timeout to list {types.RuntimeKind.TRAINING_RUNTIME}s") from e
        except client.ApiException as e:
            if e.status != 404:
                raise RuntimeError(f"Failed to list {types.RuntimeKind.TRAINING_RUNTIME}s") from e
        except Exception as e:
            raise RuntimeError(f"Failed to list {types.RuntimeKind.TRAINING_RUNTIME}s") from e

        # Fetch cluster-scoped ClusterTrainingRuntimes.
        cluster_runtimes = None
        try:
            cluster_runtimes = models.TrainerV1alpha1ClusterTrainingRuntimeList.from_dict(
                cluster_thread.get(common_constants.DEFAULT_TIMEOUT)
            )
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to list {types.RuntimeKind.CLUSTER_TRAINING_RUNTIME}s"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to list {types.RuntimeKind.CLUSTER_TRAINING_RUNTIME}s"
            ) from e

        # Collect runtimes in a map, preferring namespaced over cluster-scoped
        runtimes_by_name = {}

        # Add namespaced runtimes first (they have priority)
        if namespace_runtimes:
            for runtime in namespace_runtimes.items:
                if runtime.metadata and runtime.metadata.name:
                    runtimes_by_name[runtime.metadata.name] = runtime

        # Add cluster runtimes only if not already present
        if cluster_runtimes:
            for runtime in cluster_runtimes.items:
                if runtime.metadata and runtime.metadata.name:
                    runtimes_by_name.setdefault(
                        runtime.metadata.name,
                        runtime,
                    )

        try:
            for runtime in runtimes_by_name.values():
                if not (
                    runtime.metadata
                    and runtime.metadata.labels
                    and constants.RUNTIME_FRAMEWORK_LABEL in runtime.metadata.labels
                ):
                    logger.warning(
                        "Runtime %s missing %s label",
                        runtime.metadata.name if runtime.metadata else "<unknown>",
                        constants.RUNTIME_FRAMEWORK_LABEL,
                    )
                    continue

                result.append(self.__get_runtime_from_cr(runtime))
        except Exception:
            logger.exception(
                "Failed to parse runtime %s",
                runtime.metadata.name if runtime.metadata else "<unknown>",
            )
            raise
        return result

    def get_runtime(self, name: str) -> types.Runtime:
        """Prefer namespaced runtime, fall back to cluster-scoped only if it does not exist"""
        try:
            ns_thread = self.custom_api.get_namespaced_custom_object(
                constants.GROUP,
                constants.VERSION,
                self.namespace,
                constants.TRAINING_RUNTIME_PLURAL,
                name,
                async_req=True,
            )
            runtime = models.TrainerV1alpha1TrainingRuntime.from_dict(
                ns_thread.get(common_constants.DEFAULT_TIMEOUT)
            )
            return self.__get_runtime_from_cr(runtime)

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to get {types.RuntimeKind.TRAINING_RUNTIME}: {self.namespace}/{name}"
            ) from e
        except client.ApiException as e:
            if e.status != 404:
                raise RuntimeError(
                    f"Failed to get {types.RuntimeKind.TRAINING_RUNTIME}: {self.namespace}/{name}"
                ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to get {types.RuntimeKind.TRAINING_RUNTIME}: {self.namespace}/{name}"
            ) from e

        try:
            cluster_thread = self.custom_api.get_cluster_custom_object(
                constants.GROUP,
                constants.VERSION,
                constants.CLUSTER_TRAINING_RUNTIME_PLURAL,
                name,
                async_req=True,
            )
            runtime = models.TrainerV1alpha1ClusterTrainingRuntime.from_dict(
                cluster_thread.get(common_constants.DEFAULT_TIMEOUT)
            )
            return self.__get_runtime_from_cr(runtime)
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to get {types.RuntimeKind.CLUSTER_TRAINING_RUNTIME}: {name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to get Runtime: {name} (checked both namespaced and cluster scope)"
            ) from e

    def get_runtime_packages(self, runtime: types.Runtime):
        if runtime.trainer.trainer_type == types.TrainerType.BUILTIN_TRAINER:
            raise ValueError("Cannot get Runtime packages for BuiltinTrainer")

        # Create a deepcopy of the runtime to avoid modifying the original command.
        runtime_copy = copy.deepcopy(runtime)

        # Run mpirun only within the single process.
        if runtime_copy.trainer.command[0] == "mpirun":
            mpi_command = list(constants.MPI_COMMAND)
            mpi_command[1:3] = ["-np", "1"]
            runtime_copy.trainer.set_command(tuple(mpi_command))

        def print_packages():
            import shutil
            import subprocess
            import sys

            # Print Python version.
            print(f"Python: {sys.version}")

            # Print Python packages.
            if shutil.which("pip"):
                pip_list = subprocess.run(["pip", "list"], capture_output=True, text=True)
                print(pip_list.stdout)
            else:
                print("Unable to get installed packages: pip command not found")

            # Print nvidia-smi if GPUs are available.
            if shutil.which("nvidia-smi"):
                print("Available GPUs on the single training node")
                nvidia_smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
                print(nvidia_smi.stdout)

        # Create the TrainJob and wait until it completes.
        # If Runtime trainer has GPU resources use them, otherwise run TrainJob with 1 CPU.
        job_name = None
        try:
            job_name = self.train(
                runtime=runtime_copy,
                trainer=types.CustomTrainer(
                    func=print_packages,
                    num_nodes=1,
                    resources_per_node=(
                        {"cpu": 1} if runtime_copy.trainer.device != "gpu" else None
                    ),
                ),
            )
            self.wait_for_job_status(job_name)
            print("\n".join(self.get_job_logs(name=job_name)))
        finally:
            if job_name is not None:
                try:
                    self.delete_job(job_name)
                except Exception:
                    logger.exception(
                        "Failed to delete temporary TrainJob %s/%s created by get_runtime_packages",
                        self.namespace,
                        job_name,
                    )

    def train(
        self,
        runtime: str | types.Runtime | None = None,
        initializer: types.Initializer | None = None,
        trainer: types.CustomTrainer
        | types.CustomTrainerContainer
        | types.BuiltinTrainer
        | None = None,
        options: list | None = None,
    ) -> str:
        # Process options to extract configuration
        job_spec = {}
        labels = None
        annotations = None
        name = None
        trainer_overrides = {}
        runtime_patches = None
        active_deadline_seconds = None

        if options:
            for option in options:
                option(job_spec, trainer, self)

            metadata_section = job_spec.get("metadata", {})
            labels = metadata_section.get("labels")
            annotations = metadata_section.get("annotations")
            name = metadata_section.get("name")

            # Extract spec-level configurations
            spec_section = job_spec.get("spec", {})
            trainer_overrides = spec_section.get("trainer", {})
            runtime_patches = spec_section.get("runtimePatches")
            active_deadline_seconds = spec_section.get("activeDeadlineSeconds")

        # Generate unique name for the TrainJob if not provided
        train_job_name = name or (
            random.choice(string.ascii_lowercase)
            + uuid.uuid4().hex[: constants.JOB_NAME_UUID_LENGTH]
        )

        workspace: Workspace | None = job_spec.get(WORKSPACE_KEY)
        if workspace is not None:
            return self._train_with_workspace(
                workspace,
                train_job_name,
                runtime=runtime,
                trainer=trainer,
                labels=labels,
                annotations=annotations,
                initializer=initializer,
                trainer_overrides=trainer_overrides,
                runtime_patches=runtime_patches,
                active_deadline_seconds=active_deadline_seconds,
            )

        # Build the TrainJob spec using the common _get_trainjob_spec method
        trainjob_spec = self._get_trainjob_spec(
            runtime=runtime,
            initializer=initializer,
            trainer=trainer,
            trainer_overrides=trainer_overrides,
            runtime_patches=runtime_patches,
            active_deadline_seconds=active_deadline_seconds,
        )

        # Build the TrainJob.
        train_job = models.TrainerV1alpha1TrainJob(
            apiVersion=constants.API_VERSION,
            kind=constants.TRAINJOB_KIND,
            metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                name=train_job_name, labels=labels, annotations=annotations
            ),
            spec=trainjob_spec,
        )

        # Create the TrainJob.
        self._create_trainjob(train_job)

        logger.debug(
            f"{constants.TRAINJOB_KIND} {self.namespace}/{train_job_name} has been created"
        )

        return train_job_name

    def _train_with_workspace(
        self,
        workspace: Workspace,
        train_job_name: str,
        *,
        runtime: str | types.Runtime | None,
        trainer: types.CustomTrainer | types.CustomTrainerContainer | types.BuiltinTrainer | None,
        labels: dict[str, str] | None,
        annotations: dict[str, str] | None,
        **spec_args: Any,
    ) -> str:
        """Ship the workspace snapshot, then create the TrainJob that restores it.

        The snapshot is stored before the TrainJob exists, so its Pods never wait for a
        missing volume. Everything that can be checked locally is checked before the
        upload. The snapshot is deleted when the TrainJob is known not to use it, and kept
        for the orphan sweep when the outcome of the creation is unknown.
        """
        runtime = self._resolve_runtime(runtime)
        _validate_workspace_job(trainer, spec_args["trainer_overrides"], annotations)
        if not isinstance(trainer, (types.CustomTrainer, types.CustomTrainerContainer)):
            raise ValueError("Workspace option requires CustomTrainer or CustomTrainerContainer")

        store = workspace.store or ConfigMapStore(core_api=self.core_api)
        snapshot = packager.pack(
            workspace.path,
            include=workspace.include,
            exclude=workspace.exclude,
            max_size_bytes=workspace.size_limit(store),
        )
        workdir = k8s_workspace.workspace_dir(runtime, trainer)

        def build_trainjob(ref: WorkspaceRef) -> models.TrainerV1alpha1TrainJob:
            return models.TrainerV1alpha1TrainJob(
                apiVersion=constants.API_VERSION,
                kind=constants.TRAINJOB_KIND,
                metadata=models.IoK8sApimachineryPkgApisMetaV1ObjectMeta(
                    name=train_job_name,
                    labels=labels,
                    annotations={**(annotations or {}), **k8s_workspace.annotations(ref)},
                ),
                spec=self._get_trainjob_spec(
                    runtime=runtime,
                    trainer=trainer,
                    workspace=(store, k8s_workspace.Restore(ref=ref, workdir=workdir)),
                    **spec_args,
                ),
            )

        # Validate the whole TrainJob (runtime and trainer types, reserved volume and mount,
        # extraction directory) before anything is stored.
        build_trainjob(
            WorkspaceRef(
                store=store.name,
                sha256=snapshot.sha256,
                location="",
                extra={workspace_constants.SUBMISSION_EXTRA_KEY: "validate"},
            )
        )

        ref = store.upload(snapshot, job_name=train_job_name, namespace=self.namespace)
        uploaded_at = time.monotonic()
        logger.debug(
            f"Workspace snapshot {snapshot.sha256} ({len(snapshot.files)} files, "
            f"{snapshot.size_bytes} bytes) stored in {ref.store} {ref.location}"
        )

        try:
            train_job = build_trainjob(ref)
            # Bound how long an unowned snapshot can belong to a live submission, so that the
            # orphan sweep never deletes one that is still about to be used.
            elapsed = time.monotonic() - uploaded_at
            if elapsed > k8s_workspace.WORKSPACE_SUBMIT_DEADLINE_SECONDS:
                raise TimeoutError(
                    f"{constants.TRAINJOB_KIND} {self.namespace}/{train_job_name} was not "
                    f"submitted within {k8s_workspace.WORKSPACE_SUBMIT_DEADLINE_SECONDS}s of "
                    f"storing its workspace snapshot ({elapsed:.0f}s)"
                )
        except Exception:
            self._delete_workspace(store, ref)
            raise

        created = self._create_workspace_trainjob(train_job, store, ref)
        logger.debug(
            f"{constants.TRAINJOB_KIND} {self.namespace}/{train_job_name} has been created"
        )

        # Let the TrainJob own the snapshot, so that they are garbage collected together.
        owner_uid = (created.get("metadata") or {}).get("uid")
        if owner_uid:
            store.attach_owner(
                ref, owner_uid=owner_uid, owner_name=train_job_name, namespace=self.namespace
            )
        else:
            logger.warning(
                f"Unable to read the UID of {constants.TRAINJOB_KIND} "
                f"{self.namespace}/{train_job_name}; its workspace snapshot {ref.location} "
                "is deleted by delete_job() instead of garbage collection"
            )

        return train_job_name

    def _create_workspace_trainjob(
        self,
        train_job: models.TrainerV1alpha1TrainJob,
        store: WorkspaceStore,
        ref: WorkspaceRef,
    ) -> dict[str, Any]:
        """Create the TrainJob and settle what happens to its snapshot if that fails.

        A rejected TrainJob gets its snapshot deleted. After a timeout, a server error or a
        lost connection the TrainJob may exist anyway, so it is read back: it is ours only
        if its ``workspace-ref`` annotation names this snapshot. If it cannot be found, the
        create may still commit, so the snapshot is kept.
        """
        name = (train_job.metadata.name if train_job.metadata else None) or ""
        try:
            created = self._create_trainjob(train_job)
        except (TimeoutError, RuntimeError) as e:
            cause = e.__cause__
            if isinstance(cause, client.ApiException) and 400 <= (cause.status or 0) < 500:
                self._delete_workspace(store, ref)
                raise

            existing = self._read_trainjob(name)
            if existing is None:
                raise type(e)(
                    f"{e}. The {constants.TRAINJOB_KIND} may still be created, so its "
                    f"workspace snapshot {self.namespace}/{ref.location} is kept; delete_job() "
                    "or the orphan sweep deletes it"
                ) from cause

            recorded = ((existing.get("metadata") or {}).get("annotations") or {}).get(
                workspace_constants.WORKSPACE_REF_ANNOTATION
            )
            if recorded != ref.location:
                # Another submission created a TrainJob with this name.
                self._delete_workspace(store, ref)
                raise

            logger.warning(
                f"Creating {constants.TRAINJOB_KIND} {self.namespace}/{name} reported an error "
                f"({cause!r}), but it exists with workspace snapshot {ref.location}; continuing"
            )
            return existing
        return created if isinstance(created, dict) else {}

    def _read_trainjob(self, name: str) -> dict[str, Any] | None:
        """Return the TrainJob ``name``, or None if it cannot be read."""
        try:
            trainjob_cr = self.custom_api.get_namespaced_custom_object(
                constants.GROUP,
                constants.VERSION,
                self.namespace,
                constants.TRAINJOB_PLURAL,
                name,
                _request_timeout=common_constants.DEFAULT_TIMEOUT,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Failed to read {constants.TRAINJOB_KIND} {self.namespace}/{name}: {e}")
            return None
        return trainjob_cr if isinstance(trainjob_cr, dict) else None

    def _create_trainjob(self, train_job: models.TrainerV1alpha1TrainJob) -> dict[str, Any]:
        """Create the TrainJob and return the created object."""
        name = train_job.metadata.name if train_job.metadata else None
        try:
            return self.custom_api.create_namespaced_custom_object(
                constants.GROUP,
                constants.VERSION,
                self.namespace,
                constants.TRAINJOB_PLURAL,
                train_job.to_dict(),
            )
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to create {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to create {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e

    def _resolve_runtime(self, runtime: str | types.Runtime | None) -> types.Runtime:
        """Return the Runtime object for a runtime name, or the default runtime."""
        if runtime is None:
            return self.get_runtime(constants.DEFAULT_TRAINING_RUNTIME)
        if isinstance(runtime, str):
            return self.get_runtime(runtime)
        return runtime

    def _delete_workspace(self, store: WorkspaceStore, ref: WorkspaceRef) -> None:
        """Delete a snapshot whose TrainJob could not be created, without raising."""
        try:
            store.delete(ref, namespace=self.namespace)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                f"Failed to delete the workspace snapshot {ref.location} of a TrainJob "
                f"that could not be created: {e}"
            )

    def list_jobs(self, runtime: types.Runtime | None = None) -> list[types.TrainJob]:
        result = []
        try:
            thread = self.custom_api.list_namespaced_custom_object(
                constants.GROUP,
                constants.VERSION,
                self.namespace,
                constants.TRAINJOB_PLURAL,
                async_req=True,
            )

            trainjob_list = models.TrainerV1alpha1TrainJobList.from_dict(
                thread.get(common_constants.DEFAULT_TIMEOUT)
            )

            if not trainjob_list:
                return result

            for trainjob in trainjob_list.items:
                # If runtime object is set, we check the TrainJob's runtime reference.
                if (
                    runtime is not None
                    and trainjob.spec
                    and trainjob.spec.runtime_ref
                    and trainjob.spec.runtime_ref.name != runtime.name
                ):
                    continue

                result.append(self.__get_trainjob_from_cr(trainjob))

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to list {constants.TRAINJOB_KIND}s in namespace: {self.namespace}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to list {constants.TRAINJOB_KIND}s in namespace: {self.namespace}"
            ) from e

        return result

    def get_job(self, name: str) -> types.TrainJob:
        """Get the TrainJob object"""

        try:
            thread = self.custom_api.get_namespaced_custom_object(
                constants.GROUP,
                constants.VERSION,
                self.namespace,
                constants.TRAINJOB_PLURAL,
                name,
                async_req=True,
            )

            trainjob = models.TrainerV1alpha1TrainJob.from_dict(
                thread.get(common_constants.DEFAULT_TIMEOUT)  # type: ignore
            )

        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to get {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to get {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e

        return self.__get_trainjob_from_cr(trainjob)  # type: ignore

    def get_job_logs(
        self,
        name: str,
        follow: bool = False,
        step: str = constants.NODE + "-0",
    ) -> Iterator[str]:
        """Get the TrainJob logs"""
        # Get the TrainJob Pod name.
        pod_name = None
        for c in self.get_job(name).steps:
            if c.status != constants.POD_PENDING and c.name == step:
                pod_name = c.pod_name
                break
        if pod_name is None:
            return

        # Remove the number for the node step.
        container_name = re.sub(r"-\d+$", "", step)
        yield from self._read_pod_logs(
            pod_name=pod_name, container_name=container_name, follow=follow
        )

    def wait_for_job_status(
        self,
        name: str,
        status: set[str] = {constants.TRAINJOB_COMPLETE},
        timeout: int = 600,
        polling_interval: int = 2,
        callbacks: list[Callable[[types.TrainJob], None]] | None = None,
    ) -> types.TrainJob:
        job_statuses = {
            constants.TRAINJOB_CREATED,
            constants.TRAINJOB_RUNNING,
            constants.TRAINJOB_COMPLETE,
            constants.TRAINJOB_FAILED,
        }
        if not status.issubset(job_statuses):
            raise ValueError(f"Expected status {status} must be a subset of {job_statuses}")

        if polling_interval <= 0:
            raise ValueError(
                f"Polling interval must be a positive number, got polling_interval={polling_interval}"
            )
        if polling_interval >= timeout:
            raise ValueError(
                f"Polling interval must be strictly less than timeout. "
                f"Received polling_interval={polling_interval}, timeout={timeout}"
            )

        for _ in range(round(timeout / polling_interval)):
            # Check the status after event is generated for the TrainJob's Pods.
            trainjob = self.get_job(name)
            logger.debug(f"TrainJob {name}, status {trainjob.status}")

            # Invoke callbacks if provided
            if callbacks:
                for callback in callbacks:
                    callback(trainjob)

            # Raise an error if TrainJob is Failed and it is not the expected status.
            if (
                constants.TRAINJOB_FAILED not in status
                and trainjob.status == constants.TRAINJOB_FAILED
            ):
                raise RuntimeError(f"TrainJob {name} is Failed")

            # Return the TrainJob if it reaches the expected status.
            if trainjob.status in status:
                return trainjob

            time.sleep(polling_interval)

        raise TimeoutError(f"Timeout waiting for TrainJob {name} to reach status: {status} status")

    def delete_job(self, name: str):
        # Read the snapshot of this TrainJob first: a later TrainJob with the same name has
        # its own snapshot, which must survive.
        workspace = None
        trainjob_cr = self._read_trainjob(name)
        if trainjob_cr is not None:
            workspace = k8s_workspace.ref_from_annotations(
                (trainjob_cr.get("metadata") or {}).get("annotations")
            )

        try:
            self.custom_api.delete_namespaced_custom_object(
                constants.GROUP,
                constants.VERSION,
                self.namespace,
                constants.TRAINJOB_PLURAL,
                name=name,
            )
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to delete {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e

        logger.debug(f"{constants.TRAINJOB_KIND} {self.namespace}/{name} has been deleted")

        # The TrainJob owns its snapshot, unless setting the owner failed.
        if workspace is not None and workspace.store == ConfigMapStore.name:
            store = ConfigMapStore(core_api=self.core_api)
            try:
                store.delete(workspace, namespace=self.namespace)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"Failed to delete the workspace snapshot of {constants.TRAINJOB_KIND} "
                    f"{self.namespace}/{name}: {e}. Delete it with: kubectl delete configmap "
                    f"-n {self.namespace} {workspace.location}"
                )

    def get_job_workspace(self, name: str, path: str | os.PathLike) -> WorkspaceSnapshot:
        """Download the workspace snapshot of a TrainJob, verify it and extract it into path.

        Raises:
            ValueError: The TrainJob has no workspace snapshot, or ``path`` is not an empty
                directory.
            WorkspaceError: The snapshot cannot be read or does not match its sha256.
        """
        if os.path.exists(path) and (not os.path.isdir(path) or os.listdir(path)):
            raise ValueError(f"path must be a new or empty directory: {os.fspath(path)}")

        try:
            trainjob_cr = self.custom_api.get_namespaced_custom_object(
                constants.GROUP,
                constants.VERSION,
                self.namespace,
                constants.TRAINJOB_PLURAL,
                name,
                async_req=True,
            ).get(common_constants.DEFAULT_TIMEOUT)
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to get {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to get {constants.TRAINJOB_KIND}: {self.namespace}/{name}"
            ) from e

        ref = k8s_workspace.ref_from_annotations(
            (trainjob_cr.get("metadata") or {}).get("annotations")
        )
        if ref is None:
            raise ValueError(
                f"{constants.TRAINJOB_KIND} {self.namespace}/{name} has no workspace snapshot"
            )
        if ref.store != ConfigMapStore.name:
            raise ValueError(f"Workspace store {ref.store!r} is not supported by this SDK")

        store = ConfigMapStore(core_api=self.core_api)
        archive = store.download(ref, namespace=self.namespace)
        packager.unpack(archive, path, ref.sha256)
        return k8s_workspace.snapshot_from_archive(archive, ref.sha256)

    def get_job_events(self, name: str) -> list[types.Event]:
        # Get all pod names related to this TrainJob
        trainjob = self.get_job(name)

        # Create set of all TrainJob-related resource names
        trainjob_resources = {name}
        for step in trainjob.steps:
            trainjob_resources.add(step.name)
            if step.pod_name:
                trainjob_resources.add(step.pod_name)

        events = []
        try:
            # Retrieve events from the namespace
            event_response: models.IoK8sApiCoreV1EventList = self.core_api.list_namespaced_event(
                namespace=self.namespace,
                async_req=True,
            ).get(common_constants.DEFAULT_TIMEOUT)

            # Filter events related to this TrainJob or its pods
            for event in event_response.items:
                if not (event.metadata and event.involved_object and event.first_timestamp):
                    continue

                involved_object = event.involved_object

                # Check if event is related to TrainJob resources
                if (
                    involved_object.kind in {constants.TRAINJOB_KIND, "JobSet", "Job", "Pod"}
                    and involved_object.name in trainjob_resources
                ):
                    events.append(
                        types.Event(
                            involved_object_kind=involved_object.kind,
                            involved_object_name=involved_object.name,
                            message=event.message or "",
                            reason=event.reason or "",
                            event_time=event.first_timestamp,
                        )
                    )

            # Sort events by first occurrence time
            events.sort(key=lambda e: e.event_time)

            return events
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout getting {constants.TRAINJOB_KIND} events: {self.namespace}/{name}"
            ) from e

    def __get_runtime_from_cr(
        self,
        runtime_cr: models.TrainerV1alpha1ClusterTrainingRuntime
        | models.TrainerV1alpha1TrainingRuntime,
    ) -> types.Runtime:
        if not (
            runtime_cr.metadata
            and runtime_cr.metadata.name
            and runtime_cr.spec
            and runtime_cr.spec.ml_policy
            and runtime_cr.spec.template.spec
            and runtime_cr.spec.template.spec.replicated_jobs
        ):
            raise Exception(
                f"{runtime_cr} is invalid — missing one or more required fields: "
                f"metadata.name, spec.ml_policy, spec.template.spec.replicated_jobs."
            )

        if not (
            runtime_cr.metadata.labels
            and constants.RUNTIME_FRAMEWORK_LABEL in runtime_cr.metadata.labels
        ):
            raise Exception(
                f"Runtime {runtime_cr.metadata.name} must have "
                f"{constants.RUNTIME_FRAMEWORK_LABEL} label"
            )

        return types.Runtime(
            name=runtime_cr.metadata.name,
            kind=types.RuntimeKind(runtime_cr.kind),
            trainer=utils.get_runtime_trainer(
                runtime_cr.metadata.labels[constants.RUNTIME_FRAMEWORK_LABEL],
                runtime_cr.spec.template.spec.replicated_jobs,
                runtime_cr.spec.ml_policy,
            ),
        )

    def _read_pod_logs(self, pod_name: str, container_name: str, follow: bool) -> Iterator[str]:
        """Read logs from a pod container."""
        try:
            if follow:
                log_stream = watch.Watch().stream(
                    self.core_api.read_namespaced_pod_log,
                    name=pod_name,
                    namespace=self.namespace,
                    container=container_name,
                    follow=True,
                )

                # Stream logs incrementally.
                yield from log_stream  # type: ignore
            else:
                logs = self.core_api.read_namespaced_pod_log(
                    name=pod_name,
                    namespace=self.namespace,
                    container=container_name,
                )

                yield from logs.splitlines()

        except Exception as e:
            raise RuntimeError(
                f"Failed to read logs for the pod {self.namespace}/{pod_name}"
            ) from e

    def __get_trainjob_from_cr(
        self,
        trainjob_cr: models.TrainerV1alpha1TrainJob,
    ) -> types.TrainJob:
        if not (
            trainjob_cr.metadata
            and trainjob_cr.metadata.name
            and trainjob_cr.metadata.namespace
            and trainjob_cr.spec
            and trainjob_cr.metadata.creation_timestamp
        ):
            raise Exception(f"TrainJob CR is invalid: {trainjob_cr}")

        name = trainjob_cr.metadata.name
        namespace = trainjob_cr.metadata.namespace

        runtime = self.get_runtime(trainjob_cr.spec.runtime_ref.name)

        # Construct the TrainJob from the CR.
        trainjob = types.TrainJob(
            name=name,
            creation_timestamp=trainjob_cr.metadata.creation_timestamp,
            runtime=runtime,
            steps=[],
            # Number of nodes is taken from TrainJob or TrainingRuntime
            num_nodes=(
                trainjob_cr.spec.trainer.num_nodes
                if trainjob_cr.spec.trainer and trainjob_cr.spec.trainer.num_nodes
                else runtime.trainer.num_nodes
            ),
            status=constants.TRAINJOB_CREATED,  # The default TrainJob status.
            workspace=k8s_workspace.ref_from_annotations(trainjob_cr.metadata.annotations),
        )

        # Add the TrainJob components, e.g. trainer nodes and initializer.
        try:
            response = self.core_api.list_namespaced_pod(
                namespace,
                label_selector=constants.POD_LABEL_SELECTOR.format(trainjob_name=name),
                async_req=True,
            ).get(common_constants.DEFAULT_TIMEOUT)

            # Convert Pod to the correct format.
            # This is required to convert Pod's container resources into API object from str
            pod_list = models.IoK8sApiCoreV1PodList.from_dict(response.to_dict())
            if not pod_list:
                return trainjob

            sorted_pods = sorted(
                pod_list.items,
                key=lambda pod: (
                    pod.metadata is not None and pod.metadata.creation_timestamp is not None,
                    pod.metadata.creation_timestamp if pod.metadata else None,
                ),
                reverse=True,
            )
            seen_step_keys: set[str] = set()
            for pod in sorted_pods:
                # Pod must have labels to detect the TrainJob step.
                # Every Pod always has a single TrainJob step.
                if not (pod.metadata and pod.metadata.name and pod.metadata.labels and pod.spec):
                    raise Exception(f"TrainJob Pod is invalid: {pod}")

                role = pod.metadata.labels[constants.JOBSET_RJOB_NAME_LABEL]
                step_key = role
                if role in {constants.LAUNCHER, constants.NODE}:
                    step_key = f"{role}-{pod.metadata.labels[constants.JOB_INDEX_LABEL]}"

                if step_key in seen_step_keys:
                    continue
                seen_step_keys.add(step_key)

                # Get the Initializer step.
                if role in {
                    constants.DATASET_INITIALIZER,
                    constants.MODEL_INITIALIZER,
                }:
                    trainjob.steps.append(
                        utils.get_trainjob_initializer_step(
                            pod.metadata.name,
                            pod.spec,
                            pod.status,
                        )
                    )
                # Get the Node step.
                elif role in {
                    constants.LAUNCHER,
                    constants.NODE,
                }:
                    trainjob.steps.append(
                        utils.get_trainjob_node_step(
                            pod.metadata.name,
                            pod.spec,
                            pod.status,
                            trainjob.runtime,
                            role,
                            int(pod.metadata.labels[constants.JOB_INDEX_LABEL]),
                        )
                    )
        except multiprocessing.TimeoutError as e:
            raise TimeoutError(
                f"Timeout to list {constants.TRAINJOB_KIND}'s steps: {namespace}/{name}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to list {constants.TRAINJOB_KIND}'s steps: {namespace}/{name}"
            ) from e

        # Update the TrainJob status from its conditions.
        if trainjob_cr.status and trainjob_cr.status.conditions:
            for c in trainjob_cr.status.conditions:
                if (
                    c.type == constants.TRAINJOB_COMPLETE
                    and c.status == "True"
                    or c.type == constants.TRAINJOB_FAILED
                    and c.status == "True"
                ):
                    trainjob.status = c.type
        else:
            # The TrainJob running status is defined when all training node (e.g. Pods) are
            # running or succeeded.
            num_running_nodes = sum(
                1
                for step in trainjob.steps
                if step.name.startswith(constants.NODE)
                and (
                    step.status == constants.TRAINJOB_RUNNING
                    or step.status == constants.POD_SUCCEEDED
                )
            )

            if trainjob.num_nodes == num_running_nodes:
                trainjob.status = constants.TRAINJOB_RUNNING

        return trainjob

    def _get_trainjob_spec(
        self,
        runtime: str | types.Runtime | None = None,
        initializer: types.Initializer | None = None,
        trainer: types.CustomTrainer
        | types.CustomTrainerContainer
        | types.BuiltinTrainer
        | None = None,
        trainer_overrides: dict[str, Any] | None = None,
        runtime_patches: list[dict[str, Any]] | None = None,
        active_deadline_seconds: int | None = None,
        *,
        workspace: tuple[WorkspaceStore, k8s_workspace.Restore] | None = None,
    ) -> models.TrainerV1alpha1TrainJobSpec:
        """Get TrainJob spec from the given parameters.

        ``workspace`` is the store of a workspace snapshot and how the trainer containers
        restore it before the training command runs.
        """

        if runtime is None:
            runtime = self.get_runtime(constants.DEFAULT_TRAINING_RUNTIME)
        elif isinstance(runtime, str):
            runtime = self.get_runtime(runtime)

        # Build the Trainer.
        trainer_cr = models.TrainerV1alpha1Trainer()

        if trainer:
            # If users choose to use a custom training script.
            if isinstance(trainer, (types.CustomTrainer, types.CustomTrainerContainer)):
                if runtime.trainer.trainer_type != types.TrainerType.CUSTOM_TRAINER:
                    raise ValueError(f"CustomTrainer can't be used with {runtime} runtime")
                trainer_cr = utils.get_trainer_cr_from_custom_trainer(
                    runtime, trainer, workspace=workspace[1] if workspace else None
                )

            # If users choose to use a builtin trainer for post-training.
            elif isinstance(trainer, types.BuiltinTrainer):
                if runtime.trainer.trainer_type != types.TrainerType.BUILTIN_TRAINER:
                    raise ValueError(f"BuiltinTrainer can't be used with {runtime} runtime")
                trainer_cr = utils.get_trainer_cr_from_builtin_trainer(
                    runtime, trainer, initializer
                )

            else:
                raise ValueError(
                    f"The trainer type {type(trainer)} is not supported. "
                    "Please use CustomTrainer, CustomTrainerContainer, or BuiltinTrainer."
                )

        # Apply trainer overrides if trainer was not provided but overrides exist
        if trainer_overrides:
            if "command" in trainer_overrides:
                trainer_cr.command = trainer_overrides["command"]
            if "args" in trainer_overrides:
                trainer_cr.args = trainer_overrides["args"]

        if workspace is not None:
            store, restore = workspace
            # CustomTrainer commands restore the workspace themselves; a container command
            # is wrapped instead.
            if isinstance(trainer, types.CustomTrainerContainer) and trainer_cr.command:
                trainer_cr.command = k8s_workspace.wrap_container_command(
                    trainer_cr.command, restore.bootstrap()
                )
            volumes, volume_mounts, env = store.pod_spec(restore.ref)
            k8s_workspace.add_env(trainer_cr, env)
            runtime_patches = k8s_workspace.merge_runtime_patches(
                runtime_patches,
                k8s_workspace.replicated_jobs(runtime),
                volumes,
                volume_mounts,
            )

        # Convert runtime patches dicts to native model objects.
        runtime_patch_models = None
        if runtime_patches:
            runtime_patch_models = [
                models.TrainerV1alpha1RuntimePatch.from_dict(p) for p in runtime_patches
            ]

        trainjob_spec = models.TrainerV1alpha1TrainJobSpec(
            runtimeRef=models.TrainerV1alpha1RuntimeRef(name=runtime.name, kind=runtime.kind.value),
            trainer=trainer_cr if trainer_cr != models.TrainerV1alpha1Trainer() else None,
            runtimePatches=runtime_patch_models,
            activeDeadlineSeconds=active_deadline_seconds,
        )

        # Add initializer if users define it.
        if initializer and (initializer.dataset or initializer.model):
            trainjob_spec.initializer = models.TrainerV1alpha1Initializer(
                dataset=utils.get_dataset_initializer(initializer.dataset)
                if initializer.dataset
                else None,
                model=utils.get_model_initializer(initializer.model) if initializer.model else None,
            )

        return trainjob_spec


def _validate_workspace_job(
    trainer: types.CustomTrainer | types.CustomTrainerContainer | types.BuiltinTrainer | None,
    trainer_overrides: dict[str, Any],
    annotations: dict[str, str] | None,
) -> None:
    """Reject a Workspace job that cannot work before anything is uploaded."""
    if isinstance(trainer, types.CustomTrainerContainer) and not trainer_overrides.get("command"):
        raise ValueError(
            "Workspace option with CustomTrainerContainer requires the TrainerCommand option: "
            "the SDK runs that command after restoring the workspace, since it cannot see "
            "the entrypoint of the image."
        )
    reserved = sorted(set(annotations or {}) & set(k8s_workspace.ANNOTATION_KEYS))
    if reserved:
        raise ValueError(f"Annotations {reserved} are set by the Workspace option")
