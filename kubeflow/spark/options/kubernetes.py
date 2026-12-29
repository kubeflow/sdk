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

"""Options for advanced Spark configuration (KEP-107 lines 180-192).

The options pattern provides extensibility for advanced Kubernetes configurations
without polluting the main API. Future option types can be added without breaking changes.

This follows the same callable pattern as kubeflow.trainer.options for SDK consistency.
"""

from dataclasses import dataclass

from kubeflow_spark_api import models

from kubeflow.spark.backends.base import RuntimeBackend

SparkResource = models.SparkV1alpha1SparkConnect | models.SparkV1beta2SparkApplication


@dataclass
class Labels:
    """Add Kubernetes labels to Spark resources (.metadata.labels).

    Labels are key-value pairs attached to Kubernetes resources for organization,
    selection, and grouping.

    Supported backends:
        - Kubernetes

    Args:
        labels: Dictionary of label key-value pairs.

    Example::

        options = [
            Labels(
                {
                    "app": "spark",
                    "team": "data-eng",
                }
            ),
        ]
        spark = client.connect(..., options=options)
    """

    labels: dict[str, str]

    def __call__(self, resource: SparkResource, backend: RuntimeBackend) -> None:
        """Apply labels to the Spark resource.

        Args:
            resource: Spark resource to modify.
            backend: Backend instance for validation.

        Raises:
            ValueError: If backend does not support labels.
        """
        from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise ValueError(
                f"Labels option is not compatible with {type(backend).__name__}. "
                f"Supported backends: KubernetesBackend"
            )

        if resource.metadata.labels is None:
            resource.metadata.labels = {}
        resource.metadata.labels.update(self.labels)


@dataclass
class Annotations:
    """Add Kubernetes annotations to Spark resources (.metadata.annotations).

    Annotations store non-identifying metadata that can be used by tools,
    libraries, or for documentation purposes.

    Supported backends:
        - Kubernetes

    Args:
        annotations: Dictionary of annotation key-value pairs.

    Example::

        options = [
            Annotations(
                {
                    "description": "Daily ETL pipeline",
                    "owner": "data-team@company.com",
                }
            ),
        ]
        spark = client.connect(..., options=options)
    """

    annotations: dict[str, str]

    def __call__(self, resource: SparkResource, backend: RuntimeBackend) -> None:
        """Apply annotations to the Spark resource.

        Args:
            resource: Spark resource to modify.
            backend: Backend instance for validation.

        Raises:
            ValueError: If backend does not support annotations.
        """
        from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise ValueError(
                f"Annotations option is not compatible with {type(backend).__name__}. "
                f"Supported backends: KubernetesBackend"
            )

        if resource.metadata.annotations is None:
            resource.metadata.annotations = {}
        resource.metadata.annotations.update(self.annotations)


@dataclass
class NodeSelector:
    """Add node selector constraints to Spark pods.

    Node selectors constrain pod scheduling to nodes with matching labels.
    Applied to both driver and executor pods.

    Supported backends:
        - Kubernetes

    Args:
        selectors: Dictionary of node label key-value pairs.

    Example::

        options = [
            NodeSelector(
                {
                    "node-type": "spark",
                    "gpu": "true",
                }
            ),
        ]
        spark = client.connect(..., options=options)
    """

    selectors: dict[str, str]

    def __call__(self, resource: SparkResource, backend: RuntimeBackend) -> None:
        """Apply node selector constraints to the Spark resource.

        Args:
            resource: Spark resource to modify.
            backend: Backend instance for validation.

        Raises:
            ValueError: If backend does not support node selectors.

            TypeError: If the resource is not a supported Spark resource.
        """
        from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise ValueError(
                f"NodeSelector option is not compatible with {type(backend).__name__}. "
                f"Supported backends: KubernetesBackend"
            )

        # Apply to both server and executor
        if isinstance(resource, models.SparkV1alpha1SparkConnect):
            role_specs = [
                resource.spec.server,
                resource.spec.executor,
            ]

            for role_spec in role_specs:
                if role_spec.template is None:
                    role_spec.template = models.IoK8sApiCoreV1PodTemplateSpec()

                if role_spec.template.spec is None:
                    role_spec.template.spec = models.IoK8sApiCoreV1PodSpec(containers=[])

                if role_spec.template.spec.node_selector is None:
                    role_spec.template.spec.node_selector = {}

                role_spec.template.spec.node_selector.update(self.selectors)

        elif isinstance(resource, models.SparkV1beta2SparkApplication):
            role_specs = [
                resource.spec.driver,
                resource.spec.executor,
            ]

            for role_spec in role_specs:
                if role_spec.node_selector is None:
                    role_spec.node_selector = {}

                role_spec.node_selector.update(self.selectors)
        else:
            raise TypeError(f"Unsupported Spark resource type: {type(resource).__name__}")


@dataclass
class Toleration:
    """Add toleration to Spark pods for node taints.

    Tolerations allow pods to schedule onto nodes with matching taints.
    Applied to both driver and executor pods.

    Supported backends:
        - Kubernetes

    Args:
        key: Taint key to tolerate.
        operator: Operator (Equal or Exists).
        value: Taint value (if operator is Equal).
        effect: Taint effect (NoSchedule, PreferNoSchedule, or NoExecute).

    Example::

        options = [
            Toleration(
                key="spark-workload",
                operator="Equal",
                value="true",
                effect="NoSchedule",
            ),
        ]
        spark = client.connect(..., options=options)
    """

    key: str
    operator: str = "Equal"
    value: str = ""
    effect: str = "NoSchedule"

    def __call__(self, resource: SparkResource, backend: RuntimeBackend) -> None:
        """Apply toleration to the Spark resource.

        Args:
            resource: Spark resource to modify.
            backend: Backend instance for validation.

        Raises:
            ValueError: If backend does not support tolerations.

            TypeError: If the resource is not a supported Spark resource.
        """
        from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise ValueError(
                f"Toleration option is not compatible with {type(backend).__name__}. "
                f"Supported backends: KubernetesBackend"
            )

        # Create toleration model
        toleration = models.IoK8sApiCoreV1Toleration(
            key=self.key,
            operator=self.operator,
            effect=self.effect,
            value=self.value if self.value else None,
        )

        # Apply to both server and executor
        if isinstance(resource, models.SparkV1alpha1SparkConnect):
            role_specs = [
                resource.spec.server,
                resource.spec.executor,
            ]

            for role_spec in role_specs:
                if role_spec.template is None:
                    role_spec.template = models.IoK8sApiCoreV1PodTemplateSpec()

                if role_spec.template.spec is None:
                    role_spec.template.spec = models.IoK8sApiCoreV1PodSpec(containers=[])

                if role_spec.template.spec.tolerations is None:
                    role_spec.template.spec.tolerations = []

                role_spec.template.spec.tolerations.append(toleration)

        elif isinstance(resource, models.SparkV1beta2SparkApplication):
            role_specs = [
                resource.spec.driver,
                resource.spec.executor,
            ]

            for role_spec in role_specs:
                if role_spec.tolerations is None:
                    role_spec.tolerations = []

                role_spec.tolerations.append(toleration)
        else:
            raise TypeError(f"Unsupported Spark resource type: {type(resource).__name__}")


@dataclass
class DynamicAllocation:
    """Enable dynamic allocation of Spark executors (.spec.dynamicAllocation).

    With dynamic allocation, Spark scales the number of executors up and down
    with the workload instead of running a fixed executor count.

    Supported backends:
        - Kubernetes

    Args:
        max_executors: Upper bound for the number of executors. Must be at least 1.
        min_executors: Lower bound for the number of executors. Spark uses 0 when
            unset.
        initial_executors: Initial number of executors to request. Must be between
            ``min_executors`` and ``max_executors``.
        shuffle_tracking_enabled: Track shuffle files on executors so that
            dynamic allocation works without an external shuffle service. When
            unset, the Spark Operator enables it.
        shuffle_tracking_timeout: Timeout in milliseconds after which executors
            holding shuffle data can be removed when shuffle tracking is enabled.
            When unset, such executors are kept as long as their shuffle data is
            in use.

    Raises:
        TypeError: If a count or the timeout is not an integer.
        ValueError: If the values are out of range or inconsistent.

    Example::

        options = [
            DynamicAllocation(
                max_executors=20,
                min_executors=1,
                initial_executors=2,
            ),
        ]
        spark = client.connect(..., options=options)
    """

    max_executors: int
    min_executors: int | None = None
    initial_executors: int | None = None
    shuffle_tracking_enabled: bool | None = None
    shuffle_tracking_timeout: int | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "max_executors",
            "min_executors",
            "initial_executors",
            "shuffle_tracking_timeout",
        ):
            value = getattr(self, field_name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(f"{field_name} must be an integer, got {type(value).__name__}")

        if self.max_executors < 1:
            raise ValueError(f"max_executors must be at least 1, got {self.max_executors}")
        if self.min_executors is not None:
            if self.min_executors < 0:
                raise ValueError(f"min_executors must be non-negative, got {self.min_executors}")
            if self.min_executors > self.max_executors:
                raise ValueError(
                    f"min_executors ({self.min_executors}) cannot be greater than "
                    f"max_executors ({self.max_executors})"
                )
        if self.initial_executors is not None:
            if self.initial_executors < (self.min_executors or 0):
                raise ValueError(
                    f"initial_executors ({self.initial_executors}) cannot be less than "
                    f"min_executors ({self.min_executors or 0})"
                )
            if self.initial_executors > self.max_executors:
                raise ValueError(
                    f"initial_executors ({self.initial_executors}) cannot be greater than "
                    f"max_executors ({self.max_executors})"
                )
        if self.shuffle_tracking_timeout is not None and self.shuffle_tracking_timeout < 0:
            raise ValueError(
                f"shuffle_tracking_timeout must be non-negative, got {self.shuffle_tracking_timeout}"
            )

    def __call__(self, resource: SparkResource, backend: RuntimeBackend) -> None:
        """Apply dynamic allocation to the Spark resource.

        Args:
            resource: Spark resource to modify.
            backend: Backend instance for validation.

        Raises:
            ValueError: If backend does not support dynamic allocation, or if the
                executor instances exceed ``max_executors``.

            TypeError: If the resource is not a supported Spark resource.
        """
        from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise ValueError(
                f"DynamicAllocation option is not compatible with {type(backend).__name__}. "
                f"Supported backends: KubernetesBackend"
            )

        if not isinstance(
            resource, (models.SparkV1alpha1SparkConnect, models.SparkV1beta2SparkApplication)
        ):
            raise TypeError(f"Unsupported Spark resource type: {type(resource).__name__}")

        executor = resource.spec.executor
        instances = executor.instances if executor is not None else None
        if instances is not None and instances > self.max_executors:
            raise ValueError(
                f"Executor instances ({instances}) cannot be greater than max_executors "
                f"({self.max_executors}): Spark starts with at least that many executors "
                "and fails at startup. Lower num_executors or Executor.num_instances, "
                "or raise max_executors."
            )

        fields = {
            "enabled": True,
            "initial_executors": self.initial_executors,
            "min_executors": self.min_executors,
            "max_executors": self.max_executors,
            "shuffle_tracking_enabled": self.shuffle_tracking_enabled,
            "shuffle_tracking_timeout": self.shuffle_tracking_timeout,
        }

        if isinstance(resource, models.SparkV1alpha1SparkConnect):
            resource.spec.dynamic_allocation = models.SparkV1alpha1DynamicAllocation(**fields)
        else:
            resource.spec.dynamic_allocation = models.SparkV1beta2DynamicAllocation(**fields)


@dataclass
class Name:
    """Set a custom name for the Spark resource.

    This option sets the Kubernetes resource name.

    If not provided, a name is automatically generated:
    - Spark Connect sessions: `spark-connect-{uuid}`
    - Spark batch jobs: `spark-job-{uuid}`

    The session name must follow DNS-1123 subdomain rules:
    - Lowercase alphanumeric characters, '-', or '.'
    - Start and end with alphanumeric character
    - Maximum 253 characters

    Supported backends:
        - Kubernetes

    Args:
        name: Custom name for the session. Must be a valid Kubernetes resource name.

    Example::

        from kubeflow.spark import SparkClient
        from kubeflow.spark.options import Name

        client = SparkClient()

        # With explicit name
        spark = client.connect(options=[Name("my-custom-session")])

        # Auto-generated name
        spark = client.connect()  # Creates "spark-connect-a1b2c3d4"
    """

    name: str

    def __call__(self, resource: SparkResource, backend: RuntimeBackend) -> None:
        """Apply custom name to the Spark resource metadata.

        Args:
            resource: Spark resource to modify.
            backend: Backend instance for validation.

        Raises:
            ValueError: If backend does not support custom names.
        """
        from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise ValueError(
                f"Name option is not compatible with {type(backend).__name__}. "
                f"Supported backends: KubernetesBackend"
            )

        resource.metadata.name = self.name


@dataclass
class Dependencies:
    """Add JARs and Maven packages to Spark resources (.spec.deps).

    Declares runtime dependencies for the Spark Connect server or Spark application
    through the ``deps`` field of the custom resource. The Spark Operator passes them to
    Spark as ``--jars``, ``--packages``, ``--exclude-packages`` and ``--repositories``.

    Use this option when the Spark image does not already include a library you need,
    for example a JDBC driver, a Delta Lake or Iceberg package.

    Supported backends:
        - Kubernetes

    Args:
        jars: JAR URIs to add to the driver and executor classpaths, e.g.
            ``"local:///opt/spark/jars/my-plugin.jar"`` or an ``https://`` URL.
        packages: Maven coordinates in ``"groupId:artifactId:version"`` form.
        exclude_packages: Maven coordinates in ``"groupId:artifactId"`` form to exclude
            while resolving ``packages``.
        repositories: Additional remote Maven repositories to search for ``packages``,
            e.g. an internal mirror for clusters without access to Maven Central.

    Example::

        from kubeflow.spark import Dependencies, SparkClient

        client = SparkClient()

        # Fetch a JDBC driver from Maven Central at startup
        spark = client.connect(
            options=[
                Dependencies(packages=["org.postgresql:postgresql:42.7.4"]),
            ],
        )

        # Resolve packages from an internal mirror and add a local JAR
        spark = client.connect(
            options=[
                Dependencies(
                    jars=["local:///opt/spark/jars/my-plugin.jar"],
                    packages=["io.delta:delta-spark_2.13:4.0.0"],
                    repositories=["https://maven.internal.example.com/releases"],
                ),
            ],
        )
    """

    jars: list[str] | None = None
    packages: list[str] | None = None
    exclude_packages: list[str] | None = None
    repositories: list[str] | None = None

    def __post_init__(self) -> None:
        for field_name in ("jars", "packages", "exclude_packages", "repositories"):
            values = getattr(self, field_name)
            if values is None:
                continue
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise TypeError(f"{field_name} must be a list of strings, got {values!r}")
            if any(not v.strip() for v in values):
                raise ValueError(f"{field_name} cannot contain empty entries, got {values!r}")

        # Spark checks coordinates only when the driver starts (SparkSubmitUtils), so check
        # them here: packages need groupId:artifactId:version, and exclusions groupId:artifactId.
        for coordinate in self.packages or []:
            _validate_maven_coordinate("packages", coordinate, "groupId:artifactId:version")
        for coordinate in self.exclude_packages or []:
            _validate_maven_coordinate("exclude_packages", coordinate, "groupId:artifactId")

    def __call__(self, resource: SparkResource, backend: RuntimeBackend) -> None:
        """Apply dependencies to the Spark resource.

        Args:
            resource: Spark resource to modify.
            backend: Backend instance for validation.

        Raises:
            ValueError: If backend does not support dependencies.

            TypeError: If the resource is not a supported Spark resource.
        """
        from kubeflow.spark.backends.kubernetes.backend import KubernetesBackend

        if not isinstance(backend, KubernetesBackend):
            raise ValueError(
                f"Dependencies option is not compatible with {type(backend).__name__}. "
                f"Supported backends: KubernetesBackend"
            )

        if isinstance(resource, models.SparkV1alpha1SparkConnect):
            deps_model = models.SparkV1alpha1Dependencies
        elif isinstance(resource, models.SparkV1beta2SparkApplication):
            deps_model = models.SparkV1beta2Dependencies
        else:
            raise TypeError(f"Unsupported Spark resource type: {type(resource).__name__}")

        resource.spec.deps = deps_model(
            jars=self.jars,
            packages=self.packages,
            exclude_packages=self.exclude_packages,
            repositories=self.repositories,
        )


def _validate_maven_coordinate(field_name: str, coordinate: str, form: str) -> None:
    """Raise ValueError unless every comma-separated coordinate has the parts of form.

    Like Spark, "/" is accepted in place of ":". A part with surrounding
    whitespace is rejected: Spark passes it to Ivy untrimmed, so it would only
    fail when the driver starts.
    """
    expected_parts = form.count(":") + 1
    for item in coordinate.split(","):
        parts = item.replace("/", ":").split(":")
        if len(parts) != expected_parts or any(
            not part.strip() or part != part.strip() for part in parts
        ):
            raise ValueError(
                f"Invalid Maven coordinate {item!r} in {field_name}: expected the form '{form}'"
            )
