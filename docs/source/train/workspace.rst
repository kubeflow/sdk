Shipping Your Workspace
=======================

A training function often needs more than its own source: a module of your project, a
config file, a small vocabulary. The ``Workspace`` option snapshots a local directory and
ships it with the TrainJob, so the training function can import your modules and read your
files on every node, without building an image.

.. note::

   ``Workspace`` is an alpha feature, designed in
   `KEP-48 <https://github.com/kubeflow/sdk/tree/main/proposals/48-workspace-snapshot>`_.
   It is supported by the Kubernetes, Container and LocalProcess backends.

Quick Start
-----------

Given a project like this one:

.. code-block:: text

   my-project/
   ├── helpers.py
   ├── configs/
   │   └── params.yaml
   └── notebook.ipynb

pass ``Workspace`` to ``train()``:

.. code-block:: python

   from kubeflow.trainer import CustomTrainer, TrainerClient
   from kubeflow.trainer.options import Workspace

   def train_fn():
       import yaml

       from helpers import scaled_lr  # from my-project/, not from the image

       with open("configs/params.yaml") as f:
           params = yaml.safe_load(f)
       print("lr:", scaled_lr(params["lr"], 2))

   client = TrainerClient()
   job_name = client.train(
       runtime="torch-distributed",
       trainer=CustomTrainer(func=train_fn, num_nodes=2),
       options=[Workspace(path="my-project")],
   )

Before the training command starts, every node verifies the snapshot, extracts it to
``/workspace/code``, makes it the working directory and puts it first on ``PYTHONPATH``.
The node logs record which snapshot ran:

.. code-block:: text

   kubeflow-workspace: sha256=31f1c53800e5... files=2 -> /workspace/code

What Is Shipped
---------------

``Workspace(path=".")`` ships the directory as a deterministic ``tar.gz`` archive,
identified by its sha256. The path is resolved when the option is created.

- Files ignored by the ``.gitignore`` files of the directory are left out, as are ``.git/``,
  ``__pycache__/``, ``*.pyc`` and ``.ipynb_checkpoints/``.
- A ``.kfignore`` file, with the same syntax, leaves out files you track in git but do not
  need for training, such as data or checkpoints.
- ``exclude=["data/", "*.ckpt"]`` adds patterns for one call, and ``include=["*.py",
  "configs/"]`` keeps only the matching files.
- Well-known secret files (``.env``, ``.env.*``, ``*.pem``, ``*.key``, ``id_rsa*``,
  ``.netrc``, ``.aws/``, ``.ssh/``, ``.kube/``) are never shipped unless named exactly in
  ``include``.
- Symlinks are shipped as the files they point to. A symlink that leaves the directory is
  an error.

You can check what would be shipped without a cluster:

.. code-block:: python

   from kubeflow.trainer.workspace import packager

   snapshot = packager.pack("my-project")
   print(snapshot.sha256, snapshot.size_bytes, snapshot.files)

Where It Is Stored
------------------

By default the snapshot is stored in an immutable ConfigMap named
``<job-name>-workspace-<suffix>`` in the namespace of the TrainJob, a new one for every
submission. It needs no other service and no credentials in the
Pods. The ConfigMap is created before the TrainJob and is then owned by it, so Kubernetes
deletes it together with the TrainJob.

A ConfigMap holds at most 1 MiB, so the compressed snapshot is limited to 900 KiB. That
covers code and configuration, which compress well, but not datasets or model weights: use
the :doc:`initializers <initializers>` or a volume for those. ``max_size_bytes`` sets a
lower limit as a guardrail.

The user submitting the job needs these permissions on ConfigMaps in the namespace:
``create``, ``get``, ``patch`` and ``delete``.

.. warning::

   A ConfigMap is not a Secret. Anyone who can read ConfigMaps in the namespace can read
   the snapshot, and ConfigMaps are not encrypted at rest by default. Keep credentials in
   Kubernetes Secrets and pass them through ``CustomTrainer(env=...)``.

Where It Is Restored
--------------------

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Runtime
     - Restored to
     - Mounted on
   * - Torch, PlainML
     - ``/workspace/code``
     - ``node``
   * - MPI (e.g. DeepSpeed)
     - ``/home/mpiuser/workspace``, writable by the MPI user
     - ``launcher`` and ``node``

To choose another directory, set ``KUBEFLOW_WORKSPACE_DIR`` in the trainer env, for example
``CustomTrainer(func=train_fn, env={"KUBEFLOW_WORKSPACE_DIR": "/scratch/code"})``. The SDK
writes that directory into the restore script, because MPI ranks started over SSH do not
inherit the container env.

The restore is atomic and happens once per directory: a restarted container, or several
processes of one Pod, reuse the restored directory as it is. The snapshot is the initial
state of the job; files the job changes afterwards, such as checkpoints, are kept. If the directory
already holds other files, the snapshot is restored next to it, into ``<dir>-<sha12>``,
and the log line names the directory used.

The generated training script is written next to the restored directory, not into it, so
it never overwrites one of your modules.

Local Backends
--------------

The same call works on the :doc:`local backends <../getting-started/local-development>`,
so you can debug locally and then move to a cluster without changing anything but the
client:

.. code-block:: python

   from kubeflow.trainer import ContainerBackendConfig, LocalProcessBackendConfig

   client = TrainerClient(backend_config=LocalProcessBackendConfig())  # or ContainerBackendConfig()
   job = client.train(
       runtime="torch-distributed",
       trainer=CustomTrainer(func=train_fn, packages_to_install=["torch"]),
       options=[Workspace()],
   )

The snapshot is the same, with the same sha256 and the same selection rules. It is only
restored differently, because no store is needed on the machine that runs the job:

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Backend
     - Restored to
     - Archive kept at
   * - Container
     - ``/workspace/code`` in every container, from the job's working directory
       ``~/.kubeflow/trainer/containers/<job>/code`` mounted at ``/workspace``
     - ``/workspace/.snapshot/workspace.tar.gz``
   * - LocalProcess
     - ``code/`` in the job's temporary directory
     - In memory, with the job

The training function runs from that directory, with it first on ``PYTHONPATH`` and
``KUBEFLOW_WORKSPACE_DIR`` and ``KUBEFLOW_WORKSPACE_SHA256`` set, as on Kubernetes. The
directory is entered after ``packages_to_install`` are installed, so your modules cannot
shadow ``pip``. ``store`` is ignored, and ``max_size_bytes`` only applies when you set it.
The SDK warns when a snapshot would not fit the default ConfigMap store.

``client.get_job(job).workspace`` reports the snapshot with ``store="local"``, and
``client.get_job_workspace()`` restores it as on Kubernetes.

Custom Containers
-----------------

With ``CustomTrainerContainer``, the SDK cannot see the entrypoint of your image, so
``Workspace`` also needs the ``TrainerCommand`` option. The SDK restores the workspace and
then runs your command with ``exec``, unchanged:

.. code-block:: python

   from kubeflow.trainer import CustomTrainerContainer
   from kubeflow.trainer.options import TrainerCommand, Workspace

   client.train(
       trainer=CustomTrainerContainer(image="ghcr.io/my-org/trainer:1.0"),
       options=[
           Workspace(path="my-project"),
           TrainerCommand(["python", "train.py", "--epochs", "3"]),
       ],
   )

Tracking What Ran
-----------------

The TrainJob records its snapshot in three annotations:
``trainer.kubeflow.org/workspace-sha256``, ``trainer.kubeflow.org/workspace-store`` and
``trainer.kubeflow.org/workspace-ref``.

.. code-block:: python

   job = client.get_job(job_name)
   print(job.workspace)
   # WorkspaceRef(store='configmap', sha256='31f1c538...', location='a1b2c3d4e5f-workspace-x7k2p')

   # Download exactly what ran, verified against the recorded sha256.
   snapshot = client.get_job_workspace(job_name, "restored/")
   print(snapshot.files)

``get_job_workspace()`` only extracts into a new or empty directory.

Without the SDK:

.. code-block:: bash

   kubectl get trainjob <job-name> \
     -o jsonpath='{.metadata.annotations.trainer\.kubeflow\.org/workspace-sha256}'

Cleanup
-------

Deleting the TrainJob deletes its snapshot. ``client.delete_job()`` also deletes the
ConfigMap named by the TrainJob's ``workspace-ref`` annotation, in case the TrainJob could not
be made its owner. It never deletes other ConfigMaps with the same job name label, which may
belong to a newer TrainJob with the same name.

If the SDK is interrupted between storing the snapshot and creating the TrainJob, or the
outcome of the creation cannot be known, the ConfigMap is left behind, labelled
``app.kubernetes.io/managed-by=kubeflow-sdk`` and
``trainer.kubeflow.org/trainjob-name=<job-name>``. The SDK never sends the creation request
more than 5 minutes after storing the snapshot, so a ConfigMap that is older than 15
minutes, has no owner and is named by no TrainJob is a leftover. This sweep deletes them:

.. code-block:: python

   from datetime import datetime, timedelta, timezone

   from kubernetes import client, config

   config.load_kube_config()
   core_api, custom_api = client.CoreV1Api(), client.CustomObjectsApi()
   namespace = "default"

   in_use = {
       (job["metadata"].get("annotations") or {}).get("trainer.kubeflow.org/workspace-ref")
       for job in custom_api.list_namespaced_custom_object(
           "trainer.kubeflow.org", "v1alpha1", namespace, "trainjobs"
       )["items"]
   }
   cutoff = datetime.now(timezone.utc) - timedelta(minutes=15)
   for config_map in core_api.list_namespaced_config_map(
       namespace,
       label_selector="app.kubernetes.io/managed-by=kubeflow-sdk,trainer.kubeflow.org/trainjob-name",
   ).items:
       metadata = config_map.metadata
       if (
           not metadata.owner_references
           and metadata.name not in in_use
           and metadata.creation_timestamp < cutoff
       ):
           core_api.delete_namespaced_config_map(metadata.name, namespace)

Reserved Names
--------------

The SDK adds the snapshot volume to its own runtime patch, together with your
``RuntimePatch``. The volume name ``kubeflow-workspace``, the mount path
``/workspace/.snapshot``, the env variable ``KUBEFLOW_WORKSPACE_SHA256`` and the three
annotations above are reserved; using them yourself together with ``Workspace`` raises a
``ValueError`` before anything is stored.

Failures
--------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Problem
     - What happens
   * - Path missing, unsafe symlink, snapshot too large
     - ``ValueError``, ``UnsafePathError`` or ``WorkspaceTooLargeError`` before any API call
   * - Invalid job (trainer type, reserved names, restore directory)
     - ``ValueError`` before the snapshot is stored
   * - No permission on ConfigMaps
     - ``WorkspaceError`` naming the missing permission
   * - The TrainJob is rejected
     - The snapshot is deleted, and the error is raised
   * - The outcome of the creation is unknown (timeout, server or connection error)
     - The TrainJob is read back. If it exists with this snapshot, ``train()`` succeeds;
       otherwise the error is raised, naming the snapshot if it is kept for the sweep
   * - Snapshot changed or corrupted in the cluster
     - The node exits with the expected and actual sha256 before running any code
