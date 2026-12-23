# KEP-48: Snapshot Users' Workspace into TrainJobs

| | |
| --- | --- |
| **Authors** | [MJdevs2710](https://github.com/MJdevs2710) |
| **Created** | 2026-12-23 |
| **Status** | Provisional |
| **Relevant Issues** | https://github.com/kubeflow/sdk/issues/48, https://github.com/kubeflow/sdk/issues/47 |

## Table of Contents

- [Summary](#summary)
- [Motivation](#motivation)
  - [How code reaches a TrainJob today](#how-code-reaches-a-trainjob-today)
  - [Before and after](#before-and-after)
  - [Goals](#goals)
  - [Non-Goals](#non-goals)
- [Positions from #48](#positions-from-48)
- [Proposal](#proposal)
  - [User Stories](#user-stories)
- [Design Details](#design-details)
  - [User-facing API](#user-facing-api)
  - [Package layout](#package-layout)
  - [The packager](#the-packager)
  - [The `WorkspaceStore` interface](#the-workspacestore-interface)
  - [`ConfigMapStore`](#configmapstore)
  - [In-pod bootstrap](#in-pod-bootstrap)
  - [TrainJob wiring](#trainjob-wiring)
  - [MPI runtimes](#mpi-runtimes)
  - [`CustomTrainerContainer`](#customtrainercontainer)
  - [Local backends](#local-backends)
  - [Size limits](#size-limits)
  - [Security considerations](#security-considerations)
  - [Observability](#observability)
  - [Failure modes](#failure-modes)
  - [Compatibility](#compatibility)
- [Open Questions for Reviewers](#open-questions-for-reviewers)
- [Test Plan](#test-plan)
- [Phases and Graduation Criteria](#phases-and-graduation-criteria)
- [Risks and Mitigations](#risks-and-mitigations)
- [Drawbacks](#drawbacks)
- [Alternatives](#alternatives)
- [Implementation History](#implementation-history)

## Summary

`TrainerClient.train(CustomTrainer(func=...))` ships exactly one thing to the cluster: the source text of
one Python function. Everything that function needs (sibling modules, config files, small assets) has to be
inlined into it or baked into a container image.

This KEP proposes a **workspace snapshot**. The SDK packs the user's project directory into a deterministic,
content-addressed archive. It stores the archive through a pluggable `WorkspaceStore`, and every training
node unpacks it before the user's function runs. The user-facing change is one option:

```python
from kubeflow.trainer.options import Workspace

client.train(
    trainer=CustomTrainer(func=train_fn, num_nodes=2),
    options=[Workspace(path=".", exclude=["data/", "*.ckpt"])],
)
```

The snapshot's sha256 is recorded on the TrainJob, and `TrainerClient.get_job_workspace()` downloads exactly
what ran. The default store is a namespace-scoped, immutable ConfigMap owned by the TrainJob. Phases 1 and 2
change only the SDK. They use the existing `spec.runtimePatches` and `spec.trainer` APIs, need no new
infrastructure, and put no credentials in training pods. The same option works on the Kubernetes, Container
and LocalProcess backends. OCI artifacts (via `oras-py`) and object storage are follow-up implementations of
the same store interface, and this KEP asks reviewers which one should come first.

## Motivation

### How code reaches a TrainJob today

For `CustomTrainer`, [`get_command_using_train_func`][sdk-cmd] calls `inspect.getsource(train_func)`,
appends a call such as `train_fn(**func_args)`, and embeds the result in a bash heredoc
([`EXEC_FUNC_SCRIPT`][sdk-exec]). The heredoc becomes `spec.trainer.command`. The code carries a long-standing
note at [`utils.py:369`][sdk-todo]:

```python
# TODO (andreyvelich): Find a better way to run users' scripts.
```

This works for a self-contained function and fails for almost every real project:

- `from my_project.model import Net` raises `ModuleNotFoundError` on the training nodes, because only the
  function body travels.
- `open("configs/base.yaml")` fails, because no file from the user's directory exists in the pod.
- Splitting code into modules, the first thing a growing project does, forces the user to switch to
  `CustomTrainerContainer` ([#127][pr-127]). That means a `docker build` and `docker push` for every code
  change, which is exactly the inner loop the SDK exists to remove.

The same limit applies locally. The LocalProcess backend writes the function into a fresh
[`tempfile.mkdtemp`][sdk-local-tmp] directory and runs it from there. The Container backend writes it to
`/tmp/train.py` inside the container ([`container/backend.py:394-400`][sdk-container-heredoc]). Neither one sees
the user's sibling modules.

The demand is long-standing:

- The feature is on the sdk [ROADMAP](../../ROADMAP.md) for both 2025 and 2026. The Kubeflow MCP server roadmap
  also lists it ([Phase 5][mcp-roadmap]).
- It was demonstrated at KubeCon 2024 ([recording][kubecon]), where Python files were pushed to S3 and
  loaded through init containers.
- [#47][issue-47] / [#49][pr-49] asked to run a script file instead of a function.
  [eoinfennessy pointed out][eoin-49] that the script "should come from the user's workspace instead of being
  baked into the training runtime image" and linked it to #48. #127 then closed #47 with
  `CustomTrainerContainer`, which still requires an image rebuild, so the workspace half of the problem is
  still open.

### Before and after

A typical project:

```text
my-project/
├── train.py              # defines train_fn
├── my_project/
│   ├── __init__.py
│   ├── model.py          # class Net(torch.nn.Module)
│   └── data.py
├── configs/base.yaml
├── data/                 # 4 GB, must not be shipped
└── .kfignore             # data/  *.ckpt  wandb/
```

**Before.** The user either inlines everything into one function, or builds an image:

```python
def train_fn():
    import torch

    # Copied from my_project/model.py, and kept in sync by hand.
    class Net(torch.nn.Module): ...

    # Copied from configs/base.yaml.
    cfg = {"lr": 3e-4, "batch_size": 64, "epochs": 10}
    ...


client.train(trainer=CustomTrainer(func=train_fn, num_nodes=2))
# If train_fn does `from my_project.model import Net` instead:
#   ModuleNotFoundError: No module named 'my_project'
```

**After.** The function imports the project and reads its files:

```python
# train.py
def train_fn(config: str = "configs/base.yaml"):
    import yaml
    from my_project.model import Net
    from my_project.data import loaders

    cfg = yaml.safe_load(open(config))
    ...
```

```python
from kubeflow.trainer import TrainerClient, CustomTrainer
from kubeflow.trainer.options import Workspace
from train import train_fn

client = TrainerClient()
job = client.train(
    trainer=CustomTrainer(func=train_fn, num_nodes=2, packages_to_install=["pyyaml"]),
    options=[Workspace(path=".")],  # .gitignore and .kfignore are honoured
)

client.get_job(job).workspace
# WorkspaceRef(store='configmap', sha256='9f2c41…', location='a1b2c3d4e5f-workspace-x7k2q', extra={})

client.get_job_workspace(job, path="./restored")  # exactly the files that ran
```

### Goals

1. Make the user's project directory available, unchanged, on every node of a `CustomTrainer` TrainJob, with
   its root on `PYTHONPATH` and as the working directory.
2. Give every snapshot a stable identity (sha256). Record it on the TrainJob, and let users download the exact
   snapshot of any job later.
3. Require no new infrastructure, no Trainer API change and no credentials in training pods for the default
   path.
4. Keep the storage mechanism pluggable, so that OCI registries, object stores or Git can be added without
   changing the user-facing API.
5. Behave the same way on the Kubernetes, Container and LocalProcess backends.
6. Fail early and clearly, before any cluster object is created, when a workspace is too large or unsafe.

### Non-Goals

1. **Shipping datasets, model weights or checkpoints.** Those belong to the dataset and model initializers and
   to volumes. The packager refuses large workspaces and points users to `.kfignore`.
2. **Live synchronisation.** A snapshot is taken once, at `train()` time. Editing local files afterwards does
   not affect a running job. This is what makes a snapshot reproducible.
3. **Replacing container images for dependencies.** `packages_to_install` and runtime images stay the way to
   get Python packages. A workspace carries the user's own code, not site-packages.
4. **`BuiltinTrainer` support.** Builtin trainers run pre-packaged entrypoints. Passing `Workspace` with a
   `BuiltinTrainer` raises `ValueError` in Phase 1.
5. **A Trainer API change in Phases 1–2.** A server-side `spec.workspace` or an initializer-based design is
   discussed in [Alternatives](#alternatives) and left for Phase 3 if the community wants it.

## Positions from #48

#48 has collected design input from several contributors since December 2024. This KEP tries to satisfy all
of it rather than pick one camp.

| Who | Position (with link) | How this KEP addresses it |
| --- | --- | --- |
| andreyvelich | [Issue description][issue-48]: snapshot the workspace into the TrainJob, using a TrainJob ID generated *before* submission ([training-operator#2324 discussion][to-2324]). The KubeCon demo pushed code to S3 and loaded it with init containers. Other options: distributed cache, `kubectl cp`. | The SDK already generates the TrainJob name client-side ([`backend.py:330-333`][sdk-name]). The snapshot is stored under that name *before* the TrainJob exists. The S3 + init flow from the demo becomes an `S3Store` in Phase 2. |
| shravan-achar, andreyvelich | [Asked whether a KEP is needed][c-shravan-kep]; [answer: yes, "since we might require API changes"][c-andrey-kep]. | This KEP. Phases 1–2 need no API change because `spec.runtimePatches` (Trainer v2.2+) already carries volumes and volume mounts. Phase 3 discusses a server-side design. |
| eoinfennessy | [Use Git repositories][c-eoin-git]: the user gives repo + branch + file; a "workspace initializer" pod, or an init container, pulls it. [On #49][eoin-49]: the script should come from the workspace, not the image. | Git is one more *source* behind the same interface ([Alternatives](#alternative-c-git-as-the-source)). The initializer route is the Phase 3 path ([trainer#3701][tr-3701]). Running a script from the workspace (#47) is a Phase 2 entrypoint. |
| andreyvelich | [Git also works; shravan-achar has prototypes that archive the workspace, push it to blob storage and download it before training][c-andrey-git]. | The archive → store → download-before-start pipeline is exactly the model here. The store is the pluggable part. |
| astefanutti | [A "sidecar" pod that uploads the archive into each TrainJob pod via exec; an init container blocks until the upload is done][c-astefanutti-sidecar]. Goal: no external dependency, no extra RBAC/security. | The default store keeps that goal with fewer moving parts. It uses only a namespace-scoped core object that the user creates with their own credentials and that the kubelet mounts. There is no exec, no long-lived pod, and no controller-created ServiceAccount/Role. The exec design is compared in [Alternatives](#alternative-f-sidecar-pod-with-exec-upload). |
| andreyvelich | [With `kubectl cp` "we can't track the snapshot IDs", and users want to "download the files they use"; a sidecar per node may not scale][c-andrey-track]. | Content-addressed sha256 recorded as a TrainJob annotation; `get_job_workspace()`; one object per job, read by kubelets, with no per-node process. |
| shravan-achar | [External dependencies may be unavoidable: projects live in Git, S3 or locally. Think of **two interfaces**: the TrainJob side sets up a project before training; the SDK side takes files from the user and configures the TrainJob][c-shravan-two]. | That split is the `WorkspaceStore` contract. `upload()` is the SDK side; `pod_spec()` + bootstrap is the TrainJob side. In Phases 1–2 the TrainJob side is expressed through `runtimePatches`. It can be promoted to a Trainer API later without changing the SDK surface. |
| shravan-achar | [Prototype: a small FastAPI service with a local DB that issues pre-signed URLs for upload and download. Direct upload to the pod is fine if this is too much to maintain][c-shravan-proto]. | `S3Store` (Phase 2) uses pre-signed GET URLs, so pods hold no credentials. The SDK signs with the user's own credentials, so no service is required. A service-backed store fits the same interface. See [Open Question 4](#open-questions-for-reviewers). |
| astefanutti | [Like `ray job submit --working-dir`; a "data plane" API needs its own tenancy and security, while control-plane mechanisms have them built in][c-astefanutti-ray]. | The UX mirrors Ray's `working_dir` (a path plus excludes, packaged and content-addressed). The default store is a control-plane object guarded by namespace RBAC. |
| andreyvelich | [Explore rsync, rclone, reflect-sync][c-andrey-rsync]; `/help`. | These solve *transport*. They don't give an identity or a re-downloadable artifact, and continuous sync is a non-goal. rclone is a candidate backend for an object-store implementation. |
| andreyvelich (cc astefanutti, vsoch, tarilabs) | [Explore oras-py for snapshotting the filesystem (oras-py#228)][c-andrey-oras]. | `OCIStore` is the first Phase 2 store. The packager's sha256 is computed over the compressed archive bytes, so it **is** the OCI layer digest when the same archive is pushed as a `tar+gzip` layer. One identity works across stores. |
| tarilabs | [oras/oras-py can already push a directory or files as an OCI artifact; #228 helps build OCI artifacts in pure Python without a container engine][c-tarilabs]. | That confirms the OCI path needs no Docker/Podman on the user's machine. See [Open Question 2](#open-questions-for-reviewers). |
| Jqy1006 | [Proposed a narrow MVP and asked about scope: KEP first or prototype, SDK-only or Trainer-side][c-jqy]. | KEP first. The MVP is SDK-only and ConfigMap-backed, and Trainer-side work is deferred. Collaboration is welcome (see [Open Question 4](#open-questions-for-reviewers)). |

## Proposal

The SDK gains a `Workspace` option and a small, backend-independent library, `kubeflow.trainer.workspace`,
with three parts:

1. **Packager.** Turns a directory into a deterministic `tar.gz` with ignore rules, path-safety checks and a
   size limit. Its sha256 is the snapshot's identity.
2. **Store.** Puts the archive somewhere every node can read it, and describes how a pod reaches it (volumes,
   mounts, env). The default `ConfigMapStore` uses an immutable ConfigMap owned by the TrainJob.
3. **Bootstrap.** A short, self-contained shell + stdlib-Python prefix. It verifies the sha256, extracts the
   archive atomically, sets the working directory and `PYTHONPATH`, and then hands over to the existing
   command.

The Kubernetes backend wires these together inside `train()`, at the same seam the SDK already uses to
prepend `pip install` to the trainer command ([`utils.py:392-406`][sdk-prefix]). The local backends reuse the
packager and the extractor without a store.

```mermaid
sequenceDiagram
    autonumber
    actor U as User (notebook)
    participant B as TrainerClient / KubernetesBackend
    participant P as packager
    participant S as ConfigMapStore
    participant A as kube-apiserver
    participant T as Trainer controller
    participant N as TrainJob pods (node)

    U->>B: train(CustomTrainer(func), options=[Workspace(".")])
    B->>B: apply options, name = "a1b2c3d4e5f" (client-side)
    B->>P: pack(path, include, exclude, max_size_bytes)
    P-->>B: WorkspaceSnapshot(sha256, size_bytes, files, archive)
    B->>S: upload(snapshot, job_name, namespace)
    S->>A: create ConfigMap a1b2c3d4e5f-workspace-x7k2q (immutable)
    S-->>B: WorkspaceRef(configmap, sha256, location)
    B->>B: merge store.pod_spec(ref) into the SDK RuntimePatch,<br/>prepend bootstrap to the command, add annotations
    B->>A: create TrainJob a1b2c3d4e5f
    alt rejected (4xx)
        B->>S: delete(ref)
        B-->>U: raise the original error
    else outcome unknown (timeout, 5xx)
        B->>A: get TrainJob a1b2c3d4e5f
        Note over B,A: ours if its workspace-ref names our ConfigMap (then adopt as below).<br/>Another ref: delete our ConfigMap and raise.<br/>Not found or unreadable: keep the ConfigMap for the sweep and raise.
    else created
        A-->>B: TrainJob (uid)
        B->>S: attach_owner(ref, owner_uid)
        S->>A: patch ConfigMap ownerReferences
        B-->>U: "a1b2c3d4e5f"
        T->>A: create JobSet with the patched volume and mounts
        N->>N: bootstrap: verify sha256, extract, cd, PYTHONPATH
        N->>N: run train_fn
    end
```

### User Stories

**Story 1: Multi-file project from a notebook.** As a data scientist, my notebook sits next to
`my_project/` and `configs/`. I want to call `train()` with a function that imports my modules and reads my
configs, without building an image.

**Story 2: Knowing what ran.** As an ML engineer comparing two runs a week later, I want to know which code
produced a checkpoint and get it back exactly, even though my local files have changed since.
`client.get_job(name).workspace.sha256` identifies it. `client.get_job_workspace(name, path)` restores it.

**Story 3: Locked-down multi-tenant cluster.** As a platform engineer, I cannot hand out object-store or
registry credentials to every notebook, and users cannot exec into pods. I want the feature to work with the
namespace RBAC that Kubeflow Profiles already grant. I also want to find every SDK-created object by label.

**Story 4: Local first, then the cluster.** As a developer, I debug with `LocalProcessBackend`, then
`ContainerBackend`, then the cluster. The same `Workspace` option must produce the same snapshot (same
sha256) and the same import behaviour on all three.

**Story 5: MPI / DeepSpeed.** As a user of an MPI runtime, my helper modules must be importable on every
rank of every node, not only on the launcher.

## Design Details

### User-facing API

`Workspace` is a **common option**, like [`Name`][sdk-name-opt]. It works on every backend:

```python
# kubeflow/trainer/options/common.py
@dataclass
class Workspace:
    """Snapshot a local directory into the TrainJob.

    Supported backends: Kubernetes, Container, LocalProcess.
    Supported trainers: CustomTrainer, CustomTrainerContainer (with TrainerCommand).
    """

    path: str | os.PathLike = "."
    include: list[str] | None = None  # glob patterns; default: everything not ignored
    exclude: list[str] | None = None  # added to .gitignore + .kfignore rules
    store: WorkspaceStore | None = None  # default: ConfigMapStore() on Kubernetes; unused locally
    max_size_bytes: int | None = None  # default: the store's limit
```

One client method is added. Each backend implements it, and the client delegates to the backend in the
usual way:

```python
class TrainerClient:
    def get_job_workspace(self, name: str, path: str | os.PathLike) -> WorkspaceSnapshot:
        """Download the snapshot used by a TrainJob, verify its sha256 and extract it into `path`."""
```

`types.TrainJob` gains an optional `workspace: WorkspaceRef | None = None`. It is populated from the TrainJob
annotations ([Observability](#observability)), so `get_job()` and `list_jobs()` show it with no extra API
calls.

The option-vs-field decision is [Open Question 3](#open-questions-for-reviewers).

### Package layout

The new package mirrors `kubeflow/trainer/backends/*`. It doesn't import any backend, so it can be tested
in isolation and could later be reused by other clients that embed user functions:

```text
kubeflow/trainer/workspace/
├── __init__.py          # exports the public types, stores and errors
├── types.py             # WorkspaceSnapshot, WorkspaceRef, WorkspaceError,
│                        #   WorkspaceTooLargeError, UnsafePathError
├── packager.py          # pack(...) -> WorkspaceSnapshot; unpack(archive, dest, expected_sha256)
├── bootstrap.py         # render(ref, mount_path, workdir) -> str
└── stores/
    ├── base.py          # WorkspaceStore (abc)
    └── configmap.py     # ConfigMapStore
```

```python
@dataclass
class WorkspaceSnapshot:
    sha256: str  # hex digest of `archive`
    size_bytes: int  # len(archive)
    files: list[str]  # sorted POSIX paths relative to the root
    archive: bytes  # the tar.gz itself


@dataclass
class WorkspaceRef:
    store: str  # "configmap", later "oci", "s3", ...
    sha256: str
    location: str  # store-specific, e.g. the ConfigMap name or an OCI reference
    extra: dict[str, str] = field(default_factory=dict)
```

### The packager

`pack(path, include=None, exclude=None, max_size_bytes=None) -> WorkspaceSnapshot`

**File selection.** The packager walks the resolved root and applies these rules in order:

1. Built-in excludes: `.git/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, plus well-known secret files:
   `.env`, `.env.*`, `*.pem`, `*.key`, `id_rsa*`, `.netrc`, `.aws/`, `.ssh/`, `.kube/`. A secret-pattern
   file is included only if the user names it explicitly in `include` (its exact relative path or file
   name; wildcards don't count), and then a warning is logged.
2. `.gitignore` files (a deeper file wins over a shallower one), then `.kfignore` (same syntax, for things
   that are tracked in Git but shouldn't be shipped, like `notebooks/` or `assets/`), then `exclude`.
3. If `include` is set, only files that match it are kept. `include` never overrides the rules in step 2.

The rules use gitignore syntax, including nested `.gitignore` files and `!` negation. As in Git, a file
inside an excluded directory can't be re-included.

**Determinism.** The same tree must give the same bytes, so the same sha256:

- Entries are sorted by POSIX relative path. Only regular files are stored. There are no directory
  entries, and extraction creates parent directories.
- `mtime=0`, `uid=gid=0`, `uname=gname=""`, and the mode is normalised to `0o755` if any execute bit is set,
  otherwise `0o644`.
- PAX tar format, UTF-8 names. The gzip header has `mtime=0` and no file name, at a fixed compression level.

The sha256 is computed over the **compressed** bytes, because that is what is stored, transferred and
verified in the pod. It is also the OCI blob digest if the archive is pushed as a layer. Byte-identical
output is guaranteed for the same tree with the same Python/zlib. We do not promise identical bytes across
zlib implementations, and the KEP doesn't need that property: the sha identifies an artifact, it is not a
cross-machine content hash.

**Path safety.** The archive contains only regular files:

- A symlink to a file *inside* the root is stored as the regular file it points to, and a symlink to a
  directory inside the root is walked. A symlink that resolves *outside* the root raises
  `UnsafePathError` with the link's path, and so does a symlink cycle. Dangling links are skipped with a
  warning.
- The selection rules apply to a link's resolved target as well as to the link's own path. A link such as
  `config.txt -> .env` is therefore skipped like `.env` itself, unless the target is explicitly included.
  Without this, a link would let excluded or secret bytes into the snapshot under an innocent name.
- Any path that would contain `..` or be absolute after normalisation raises `UnsafePathError`.
- Devices, FIFOs and sockets are skipped with a debug log.

**Size.** The compressed size is checked against `max_size_bytes` (default: the store's limit) before any
API call. `WorkspaceTooLargeError` reports the size, the limit, the five largest files, and the fixes: add
them to `.kfignore` or `exclude`, or use a store without this limit. `pack()` also enforces the limits that
the restore applies (expanded size and member count, see [Security](#security-considerations)). A tiny
archive of highly compressible files therefore fails at submission, not later in the pod: whatever packs
also restores.

`pack()` is public, so users can inspect a snapshot (`snapshot.files`, `snapshot.size_bytes`) before they
submit anything.

`unpack(archive, dest, expected_sha256)` verifies the digest first. It then extracts with the same member
checks as the in-pod bootstrap (the two share one implementation): regular files only, no absolute paths, no `..`, and every
resolved path must stay under `dest`. It is used by the local backends and by `get_job_workspace()`.

### The `WorkspaceStore` interface

```python
class WorkspaceStore(abc.ABC):
    name: ClassVar[str]  # recorded in the workspace-store annotation
    max_size_bytes: ClassVar[int | None]  # default Workspace.max_size_bytes; None = unbounded

    @abc.abstractmethod
    def upload(self, snapshot: WorkspaceSnapshot, *, job_name: str, namespace: str) -> WorkspaceRef:
        """Persist the archive. Called before the TrainJob is created."""

    @abc.abstractmethod
    def pod_spec(
        self, ref: WorkspaceRef, *, mount_path: str = "/workspace/.snapshot"
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """(volumes, volume_mounts, env) a training pod needs to read the archive, as Kubernetes dicts."""

    @abc.abstractmethod
    def attach_owner(
        self, ref: WorkspaceRef, *, owner_uid: str, owner_name: str, namespace: str
    ) -> None:
        """Tie the stored object's lifetime to the TrainJob. Never raises: failures are logged."""

    @abc.abstractmethod
    def download(self, ref: WorkspaceRef, *, namespace: str) -> bytes: ...

    @abc.abstractmethod
    def delete(self, ref: WorkspaceRef, *, namespace: str) -> None: ...
```

This is the "two interfaces" split from [#48][c-shravan-two]. `upload`/`download`/`delete` are the SDK side.
`pod_spec` plus the bootstrap is the pod side. A store only describes how a pod *reaches* the archive. The
bootstrap that verifies and extracts it is shared, so every store gets the same integrity and path-safety
guarantees.

Stores planned after Phase 1, all behind the same interface:

| Store | `upload` | Pod side | Credentials in pod |
| --- | --- | --- | --- |
| `ConfigMapStore` (alpha) | create an immutable ConfigMap | `configMap` volume | none |
| `OCIStore` (beta, `oras-py` optional extra) | push one `tar+gzip` layer; digest = sha256 | init step pulls by digest | registry pull secret, or none for public registries |
| `S3Store` (beta) | `PUT` with the user's credentials | pre-signed `GET` URL in env, fetched by the bootstrap | none (URL is time-limited and read-only) |

### `ConfigMapStore`

**Object.** One ConfigMap per TrainJob:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: a1b2c3d4e5f-workspace-x7k2q
  namespace: team-a
  labels:
    app.kubernetes.io/managed-by: kubeflow-sdk
    trainer.kubeflow.org/trainjob-name: a1b2c3d4e5f
  annotations:
    trainer.kubeflow.org/workspace-sha256: 9f2c41…
  ownerReferences:                 # added by attach_owner() once the TrainJob exists
    - apiVersion: trainer.kubeflow.org/v1alpha1
      kind: TrainJob
      name: a1b2c3d4e5f
      uid: 6b1e…
      controller: false            # blockOwnerDeletion is deliberately left unset
immutable: true
binaryData:
  workspace.tar.gz: H4sIAAAAAAAC/+y9…
```

- **`immutable: true`.** The content can't change after submission, so what ran is what
  `get_job_workspace()` returns. Kubelets also stop watching immutable ConfigMaps, which lowers API server
  load. Metadata, including `ownerReferences`, stays patchable.
- **`blockOwnerDeletion` unset.** Setting it to `true` requires `update` on `trainjobs/finalizers` in clusters
  that enable the `OwnerReferencesPermissionEnforcement` admission plugin. Notebook users usually don't have
  that permission, and we don't need foreground-deletion semantics.

**Lifecycle.** The ConfigMap is created *before* the TrainJob, then adopted:

1. `upload()` creates the ConfigMap as `<job name>-workspace-<suffix>`, with a random 5-character suffix
   chosen per submission. The job name is known in advance because the SDK generates it client-side
   ([`backend.py:330-333`][sdk-name]). This is the "unique TrainJob ID before submission" from the
   [original discussion][to-2324]. The suffix makes the ConfigMap belong to exactly one submission: it is
   never shared or reused, and the TrainJob's `workspace-ref` annotation names it. That annotation is how a
   submission recognises its own TrainJob.
2. The backend creates the TrainJob. Pods never start against a missing volume, so there is no
   `FailedMount` noise and no dependence on kubelet retries.
3. `attach_owner()` patches the `ownerReference` with the new TrainJob's UID. From then on, deleting the
   TrainJob garbage-collects the snapshot.

Each step has a defined failure behaviour:

- If **TrainJob creation is rejected** (a 4xx such as 409, 422 or 403), the backend deletes its ConfigMap
  (best effort) and re-raises the original error.
- If **the outcome is unknown** (a timeout, a 5xx or a dropped connection), the request may still commit.
  The backend reads the TrainJob by name:
  - If its `workspace-ref` names *this* submission's ConfigMap, the job is ours, so the backend adopts the
    ConfigMap (step 3) and returns.
  - If it names another ConfigMap, a different submission won the name, so the backend deletes its own
    ConfigMap and raises.
  - If it isn't found, or the read fails, the outcome is still unknown. The ConfigMap is **kept**, the
    original error is raised naming it, and the sweep below removes it if no TrainJob ever claims it.
- **Any other failure after `upload()` and before the create request is sent** deletes the ConfigMap. Every
  check that can fail without the cluster (option validation, reserved names, runtime type, the extraction
  directory) runs *before* `upload()`, so these failures don't create anything.
- **Bounded submission time.** If more than 5 minutes pass between `upload()` returning and the TrainJob
  create being sent (measured with a monotonic clock), the backend doesn't send it: it deletes the ConfigMap
  and raises. An unowned ConfigMap therefore belongs to a live submission for a bounded time only, and the
  sweep can rely on that.
- If the **ownerReference patch fails**, the job is already running. `attach_owner()` therefore never
  raises: it logs a warning with a `kubectl delete configmap` hint, and `train()` returns normally.
  `delete_job()` reads the TrainJob first and deletes the ConfigMap named in its `workspace-ref`
  annotation, so the snapshot is still cleaned up. It never deletes by job-name label. A newer submission
  that reuses the name has its own ConfigMap, and that one must survive.
- If **the SDK process dies between steps 1 and 3**, or the outcome stayed unknown, the ConfigMap is
  orphaned but labelled. A sweep, documented and provided as an SDK helper, deletes a ConfigMap only when
  all of these hold:
  - it is labelled `app.kubernetes.io/managed-by=kubeflow-sdk`;
  - it has no ownerReference;
  - no TrainJob's `workspace-ref` names it;
  - its server-side `creationTimestamp` is older than 15 minutes.

  The 15 minutes exceed the 5-minute submission bound, plus the API server's default 60-second request
  timeout, plus margin. A submission that can still create its TrainJob is therefore never swept.
- **409 AlreadyExists** on the ConfigMap itself means the random name collided. `upload()` raises
  `WorkspaceError`, and nothing is reused.
- **403 Forbidden**: `WorkspaceError` names the missing verb and resource, for example
  `cannot create configmaps in namespace "team-a"`, and suggests another store.

**RBAC.** The caller needs `create`, `get`, `patch` and `delete` on `configmaps` in their namespace. The
built-in `edit` ClusterRole grants this, and so does the `kubeflow-edit` role that Kubeflow Profiles bind to
notebook users in standard installs. Neither
the Trainer controller nor the training pods need new permissions.

### In-pod bootstrap

`bootstrap.render(ref, mount_path, workdir)` returns a bash snippet that is **prepended** to the trainer
command, in the same way as the `pip install` script. It is concatenated *after* `str.format` fills in the
function code ([`utils.py:403-405`][sdk-format]), so it needs no brace escaping. Rendered, it looks like this
(abridged):

```bash
export KUBEFLOW_WORKSPACE_DIR="${KUBEFLOW_WORKSPACE_DIR:-/workspace/code}"
if command -v python3 >/dev/null 2>&1; then KF_PY=python3; else KF_PY=python; fi
IFS= read -r KUBEFLOW_WORKSPACE_DIR < <("$KF_PY" -I -c '<restore program>' \
  "/workspace/.snapshot/workspace.tar.gz" "$KUBEFLOW_WORKSPACE_DIR" "9f2c41…" "x7k2q")
[ -n "$KUBEFLOW_WORKSPACE_DIR" ] || exit 1
export KUBEFLOW_WORKSPACE_DIR
cd "$KUBEFLOW_WORKSPACE_DIR" || exit 1
export PYTHONPATH="$KUBEFLOW_WORKSPACE_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

The restore program is a stdlib-only Python program. It takes the archive path, the requested directory
`dst`, the expected sha256 and the submission id. The submission id is the per-submission suffix,
`WorkspaceRef.extra["submission"]`. The program prints exactly one line on stdout, the directory it used,
and only on success. All diagnostics go to stderr. `render()` accepts only paths matching
`^/[A-Za-z0-9._/-]*$` and submission ids matching `[a-z0-9]{1,16}`, so the returned line can't contain
whitespace or a newline. The snippet still reads it with `IFS= read -r`. It does the following:

1. Verify that the archive's sha256 equals the expected one. Otherwise exit 1, printing the expected and
   actual digests to stderr.
2. Hold an exclusive lock on `<dst>.kubeflow-lock`, so ranks in one pod pick and prepare the directory one at
   a time. The lock and the marker `<dst>.kubeflow-sha256` live *next to* the directory, never inside it, so
   a project file can never collide with them. The marker records `<sha256> <submission>`.
3. Pick the directory, applying the same rules to the submission-scoped fallback `<dst>-<submission>`
   under its own lock:
   - **The marker equals the expected sha256 and submission:** this submission already restored it
     (another rank got there first, or the container restarted). Use it as-is. A *different* submission
     never reuses the tree, even with the same digest, so jobs sharing a volume can't inherit each other's
     changes.
   - **The directory is missing or empty:** extract into `tempfile.mkdtemp(dir=dirname(dst))`, validating
     every member: regular files only, no absolute paths, no `..`, everything under the temporary root, and
     the expansion and member-count caps. Rename the result into place, then write the marker.
   - **`dst` holds something else**, for example another submission's tree on a shared volume: leave it
     untouched and use `<dst>-<submission>`. If that directory exists without a matching marker, it is an
     interrupted restore of this submission: move it aside, restore it again, and remove the old copy.
   - The program never renames onto a non-empty directory.
4. Print `kubeflow-workspace: sha256=<sha256> files=<n> -> <dir>` to stderr, and the directory to stdout.

A restored tree is never modified afterwards. Its contents are the job's *initial* state, and from then on
the tree belongs to the job: files it writes or changes, such as checkpoints in the working directory,
persist across container restarts. Repairing the tree on reuse was considered and rejected. A later rank
would silently revert a file that an earlier rank had already started using. The sha256 identifies the code
a job *started* from, which is what `get_job_workspace()` returns.

Key properties:

- **Self-contained.** The sha256, the source path and the target directory are rendered in as literals.
  The bootstrap doesn't depend on pod environment variables, which matters for MPI ([below](#mpi-runtimes))
  and because runtime patches cannot set env on the `node` container
  ([`trainjob_types.go:531-534`][tr-containerpatch]). The target is resolved **at submission time**:
  `KUBEFLOW_WORKSPACE_DIR` from `CustomTrainer(env=...)` if the user set it (for images whose `/workspace`
  isn't writable), otherwise the runtime's default. That value is rendered as the literal, so the override
  also reaches MPI ranks, which never see the container environment.
- **Stdlib only.** It needs `bash` and a Python 3.8+ interpreter (`python3`, falling back to `python`),
  which every `CustomTrainer` runtime already requires ([`DEFAULT_COMMAND`][sdk-default-cmd]), and nothing
  else: no `pip`, `curl` or `tar` binaries. The interpreter runs in isolated mode (`-I`), so nothing in the
  working directory or on `PYTHONPATH` can shadow the modules it uses. The program contains no single
  quotes, so it embeds safely in `-c '…'`. The snippet contains no `$(` either, which Kubernetes would try
  to expand in a container command. The chosen directory comes back through `read` and process
  substitution instead. Unit tests enforce all three.
- **Trust nothing.** The extractor re-validates every member even though the SDK built the archive. The
  ConfigMap could have been deleted and re-created by anyone with those permissions in the namespace, and
  verifying the sha256 first closes that gap as well.
- **Atomic and idempotent.** A fresh restore goes to a temporary sibling directory that is renamed into
  place. A lock serializes the choice of directory. A directory that holds something else is never
  overwritten, and a restored one is never modified. That makes the restore safe when several processes in
  one pod race (MPI ranks), on container restarts, and on shared RWX volumes mounted at `/workspace`.
- **Entry script outside the tree.** When a workspace is attached, the generated entry script (today
  `"{func_file}"` in the working directory) is written to a sibling path such as `/workspace/.entrypoint/`.
  That way it can never overwrite a user module of the same name, for example a function defined in
  `train.py`. The workspace is found through `PYTHONPATH`, not through `sys.path[0]`.

```mermaid
flowchart TD
    A[container starts: bash -c] --> C{sha256 of archive == expected?}
    C -- no --> X[exit 1: snapshot corrupted or replaced]
    C -- yes --> L[lock dst]
    L --> B{marker next to dst == sha256 + submission?}
    B -- yes --> F[use dst as-is]
    B -- no --> T{dst missing or empty?}
    T -- yes --> D[extract to temp dir, validate, rename into place, write marker]
    D --> F
    T -- no --> L2[lock dst-submission]
    L2 --> B2{marker next to dst-submission == sha256 + submission?}
    B2 -- yes --> F2[use dst-submission as-is]
    B2 -- no --> D2[move any interrupted copy aside, extract, rename, write marker]
    D2 --> F2
    F --> G[cd + PYTHONPATH, then the existing command]
    F2 --> G
```

### TrainJob wiring

In `KubernetesBackend.train()` ([`backend.py:295-377`][sdk-train]), once the options are applied and the name
is chosen, and only if a `Workspace` option is present:

1. Everything that can fail without the cluster is validated first: trainer and runtime type, reserved
   volume name and mount path against a user `RuntimePatch`, and the resolved extraction directory. These
   errors therefore never leave a ConfigMap behind. Then `snapshot = pack(...)` and
   `ref = store.upload(snapshot, job_name=..., namespace=...)`.
2. `volumes, mounts, env = store.pod_spec(ref)` is **merged into the SDK-managed runtime patch**. This is
   required: `spec.runtimePatches` is a list-map keyed by `manager` ([`trainjob_types.go:119-125`][tr-patches]),
   and the SDK's [`RuntimePatch`][sdk-runtimepatch] option always uses
   `manager: trainer.kubeflow.org/kubeflow-sdk`. If the user also passes `RuntimePatch`, the workspace volume
   and mounts are added to *that* entry. A second entry with the same key would be rejected. The volume name
   `kubeflow-workspace` and the mount path are reserved, and a conflict raises `ValueError`. The patch
   targets the `node` ReplicatedJob, plus `launcher` for MPI runtimes.
3. `env` is appended to `spec.trainer.env`, the only supported way to set env on the `node` container. For
   ConfigMaps it holds only an informational `KUBEFLOW_WORKSPACE_SHA256`; the bootstrap doesn't read it.
4. The rendered bootstrap is prepended to the generated command for `CustomTrainer`. This covers the
   PlainML, Torch and MPI command templates ([`constants.py:144-169`][sdk-templates]).
5. Annotations are added to the TrainJob:

   ```yaml
   metadata:
     annotations:
       trainer.kubeflow.org/workspace-sha256: 9f2c41…
       trainer.kubeflow.org/workspace-store: configmap
       trainer.kubeflow.org/workspace-ref: a1b2c3d4e5f-workspace-x7k2q
   ```

6. The TrainJob is created, then `attach_owner()` runs (see [lifecycle](#configmapstore)).

The resulting patch for a Torch runtime:

```yaml
spec:
  runtimePatches:
    - manager: trainer.kubeflow.org/kubeflow-sdk
      trainingRuntimeSpec:
        template:
          spec:
            replicatedJobs:
              - name: node
                template:
                  spec:
                    template:
                      spec:
                        volumes:
                          - name: kubeflow-workspace
                            configMap:
                              name: a1b2c3d4e5f-workspace-x7k2q
                              defaultMode: 0444
                        containers:
                          - name: node
                            volumeMounts:
                              - name: kubeflow-workspace
                                mountPath: /workspace/.snapshot
                                readOnly: true
```

With no `Workspace` option, the generated TrainJob is byte-identical to today's. A unit test asserts this.

### MPI runtimes

MPI needs extra care, and it is the reason the bootstrap is self-contained. In the MPI runtimes (for example
[`deepspeed_distributed.yaml`][tr-deepspeed]), worker `node` pods run `sshd` as uid 1000. The launcher runs
[`MPI_COMMAND`][sdk-mpi] (`mpirun --hostfile … bash -c "<script>"`), and mpirun starts the script **once per
rank, over SSH**. As a result:

- The ConfigMap is mounted on both the `launcher` and `node` ReplicatedJobs. The launcher is a rank when
  `runLauncherAsNode: true`.
- The bootstrap runs in every rank. Ranks on the same pod race, which the lock and the atomic rename handle.
  SSH sessions don't inherit the container environment, which the rendered literals handle. This includes a
  user override of `KUBEFLOW_WORKSPACE_DIR`, which the SDK reads from `CustomTrainer.env` at submission.
- Training runs as uid 1000, so `/workspace` may not be writable. For MPI the default extraction directory is
  `$DEFAULT_MPI_USER_HOME/workspace` (`/home/mpiuser/workspace`). This follows the existing relocation of
  `func_file` for MPI ([`utils.py:382-388`][sdk-mpi-home]).

### `CustomTrainerContainer`

A workspace is opt-in here: the user's image already has an entrypoint, and the SDK doesn't change it unless
asked. With `Workspace`, the user must also give the command through `TrainerCommand`. The runtime template
usually doesn't declare one, and the image `ENTRYPOINT` is invisible to the SDK. The SDK then wraps the command
without re-quoting it:

```python
["bash", "-c", bootstrap + 'exec "$@"', "kubeflow-workspace", *user_command]
```

`exec` replaces the shell, so the user's process keeps its exact argv and receives signals directly. Without
`TrainerCommand`, `Workspace` raises a `ValueError` that explains this.

### Local backends

The local backends need no store: the archive is already on the same machine. They reuse `pack()` and
`unpack()`, so the selection rules, the sha256 and the path checks are identical to the cluster path.

- **ContainerBackend.** The archive is unpacked (with sha256 verification) into `<workdir>/code`. The per-job
  workdir is already bind-mounted at `/workspace` ([`container/backend.py:419-436`][sdk-container-mount]), so
  the code appears at `/workspace/code`, the same path as on Kubernetes. The container's working directory
  becomes `/workspace/code` and `PYTHONPATH` includes it.
- **LocalProcessBackend.** The archive is unpacked into `<job temp dir>/code`, created next to the job's
  [`mkdtemp`][sdk-local-tmp] directory. `LocalJob(execution_dir=...)` points there, and `PYTHONPATH` is set
  for the subprocess. One prerequisite: today `LocalJob.run()` switches the *process-wide* working directory
  with `os.chdir()` on a background thread and restores it only when the job ends
  ([`job.py:70-130`][sdk-localjob]). While one job runs, `Workspace(path=".")` for the next submission would
  then resolve against the first job's temporary directory. Phase 1 changes `LocalJob` to pass
  `cwd=execution_dir` to `subprocess.Popen` instead, and `Workspace` resolves `path` to an absolute path
  when the option is created.
- `get_job_workspace()` returns the archive kept with the local job record.

Running the snapshot rather than the live directory is deliberate, even locally. Ignore rules are exercised
before the user goes to a cluster, editing files while a job runs doesn't change that job, and the sha256
matches what the Kubernetes backend would record.

### Size limits

The API server rejects a ConfigMap whose `data` plus `binaryData` exceeds 1 MiB, and etcd's default request
limit is about 1.5 MiB. `ConfigMapStore` therefore defaults `max_size_bytes` to **900 KiB of compressed
archive**, which leaves headroom for metadata. Python source and YAML typically compress several-fold, so this
covers code-and-config projects of a few MiB. It deliberately does not cover data, weights or checkpoints
(see [Non-Goals](#non-goals)).

The check runs in `pack()`, before any API call. A user can pass a smaller `max_size_bytes` as a guardrail.
Raising it above the store's limit is an error. Larger workspaces are what the OCI and S3 stores are for.
Splitting one archive across several ConfigMaps was considered and rejected
([Alternatives](#alternative-g-multiple-configmaps)).

### Security considerations

- **Path traversal and symlinks** are rejected when packing, and checked again when extracting, both in the
  SDK (`unpack`) and in the pod (bootstrap). An archive can therefore never write outside its target
  directory, even if the stored object was tampered with.
- **Integrity.** The pod verifies the sha256 before extracting. The ConfigMap is immutable. The sha is also on
  the TrainJob, so a replaced ConfigMap makes the pod fail loudly instead of running other code.
- **No credentials in pods, no new permissions.** The kubelet mounts the ConfigMap. Pods use no
  ServiceAccount token, run no exec, and need no ClusterRole. The only permission involved is the user's
  existing namespace-scoped access to ConfigMaps.
- **A ConfigMap is not a Secret.** Anyone who can read ConfigMaps in the namespace can read the snapshot, and
  ConfigMaps are not encrypted at rest by default. The default secret-file excludes, the documentation and
  the inspectable `pack()` result address this. Users should keep credentials in Secrets and reference them
  through `env`.
- **Pod Security Standards.** The mount is read-only, and the bootstrap runs as the container's own user with
  no privilege escalation, so it works under the `restricted` profile.
- **Resource use.** Archives are bounded by `max_size_bytes`. The extractor also caps the total
  uncompressed size and the member count (defaults: the larger of 64× the archive size and 1 MiB, and 100 000 members), to protect
  against decompression bombs from a tampered object.

### Observability

- `client.get_job(name).workspace` returns the `WorkspaceRef` (store, sha256, location), read from the
  TrainJob annotations.
- `kubectl get trainjob <name> -o jsonpath='{.metadata.annotations.trainer\.kubeflow\.org/workspace-sha256}'`
  gives the same information without the SDK.
- Every node logs one line, `kubeflow-workspace: sha256=<sha256> files=<n> -> <dir>`, which
  `get_job_logs()` shows.
- SDK debug logs record the file count, compressed size, sha256, store and location at submission.
- `client.get_job_workspace(name, path)` restores the snapshot and verifies its sha256.

### Failure modes

| Failure | Detected in | Behaviour |
| --- | --- | --- |
| `path` missing or not a directory | `pack()` | `ValueError` before any API call |
| `..` path, symlink escaping the root, symlink cycle | `pack()` | `UnsafePathError` naming the path |
| Workspace too large | `pack()` | `WorkspaceTooLargeError` with size, limit, the 5 largest files and remedies |
| `Workspace` with `BuiltinTrainer`, or with `CustomTrainerContainer` but no `TrainerCommand` | option | `ValueError` |
| Volume name or mount path conflicts with a user `RuntimePatch` | `train()` | `ValueError` |
| 403 creating the ConfigMap | `upload()` | `WorkspaceError` naming the verb, resource and namespace |
| 409 on the ConfigMap (random-name collision) | `upload()` | `WorkspaceError`; nothing reused |
| TrainJob creation rejected (4xx) | `train()` | This submission's ConfigMap deleted, original error re-raised |
| TrainJob creation outcome unknown (timeout, 5xx) | `train()` | Read back. Ours (matching `workspace-ref`): adopt and return. Another submission's: delete ours and raise. Not found or unreadable: keep it for the sweep and raise |
| More than 5 minutes between upload and create | `train()` | Create not sent; ConfigMap deleted; error raised |
| ownerReference patch fails | `train()` | Warning; job proceeds; `delete_job()` deletes the ConfigMap named in the job's `workspace-ref` |
| SDK killed mid-submission | — | Orphan ConfigMap, labelled; swept after 15 minutes if no TrainJob names it |
| Symlink to an excluded or secret file | `pack()` | Skipped like its target |
| Archive that would exceed the restore's expansion or member caps | `pack()` | `WorkspaceTooLargeError` before any API call |
| ConfigMap deleted before pods start | kubelet | `FailedMount` events; visible through `get_job_events()` |
| sha256 mismatch in the pod | bootstrap | Exit 1 with expected and actual digests; the runtime's failure policy applies |
| Extraction directory not writable | bootstrap | Exit 1 naming the directory and `KUBEFLOW_WORKSPACE_DIR` |
| Container restart, or several ranks per pod | bootstrap | Serialized by the lock; the marker matches (same sha256 and submission); the tree is used as-is, never modified |
| Target holds another submission's tree (shared volume), even with the same digest | bootstrap | Uses `<dir>-<submission>` under its own lock and marker; the existing directory is untouched |

### Compatibility

- The change is purely additive. Without `Workspace`, commands and specs are unchanged.
- It requires a Trainer control plane that serves `spec.runtimePatches` with pod volumes and container
  `volumeMounts`. That is Trainer v2.2 and later, and the SDK already depends on `kubeflow-trainer-api>=2.4.0`.
- The annotation keys and the `kubeflow-workspace` volume name become part of the SDK's contract at alpha.
  They are listed in the docs and kept stable from then on.

## Open Questions for Reviewers

1. **Where should this KEP live: `sdk/proposals` or `trainer/proposals`?** Phases 1–2 are SDK-only, so this
   draft lives in sdk. If reviewers expect Phase 3 to add a Trainer API (`spec.workspace` or an initializer),
   the alternative is a short trainer KEP for that phase that links back here, rather than moving this one.
2. **ConfigMap or OCI first?** The latest steer in the thread was `oras-py` ([2026-02-11][c-andrey-oras]).
   This draft proposes ConfigMap for alpha and OCI as the first beta store, for these reasons:

   | | ConfigMap | OCI (`oras-py`) |
   | --- | --- | --- |
   | Setup | none; works on kind and any cluster | a registry plus push credentials in the SDK, and pull access from nodes |
   | Size | about 900 KiB compressed | effectively unbounded |
   | New dependency | none | `oras` (optional extra) |
   | Identity | sha256 annotation | sha256 **is** the layer digest |
   | Tenancy | namespace RBAC | registry ACLs, separate from Kubernetes |

   The store interface makes the order cheap to change. If reviewers prefer OCI first, Phase 1 ships
   `OCIStore` with the same API and ConfigMap follows.
3. **A common option or a `CustomTrainer` field?** This draft proposes `options=[Workspace(...)]`, because it
   matches the existing options pattern (`Name` already works on every backend). It also keeps trainer types
   free of where-the-bytes-go concerns, and it applies to `CustomTrainerContainer` as well. The alternative,
   `CustomTrainer(workspace=Workspace(...))`, is more discoverable for the single most common case. See
   [Alternative A](#alternative-a-a-customtrainer-field).
4. **Prior work and co-authorship.** @shravan-achar has a prototype (a FastAPI service with pre-signed URLs)
   and research on this problem. Would you like to co-author this KEP, or should your design be captured as
   the `S3Store` / service-backed store? @Jqy1006 offered to help in March. Contributions to the Phase 1
   PRs are welcome.
5. **Per-submission or per-content ConfigMaps?** Alpha uses one ConfigMap per submission
   (`<name>-workspace-<suffix>`) for a simple lifecycle. `OptimizerClient` trials often share identical code, so a content-addressed name
   (`kf-workspace-<sha12>`) with one ownerReference per TrainJob would deduplicate them. Kubernetes GC removes
   an object only when all of its owners are gone. Is that worth doing in beta?

## Test Plan

**Unit tests** follow the repository's `TestCase` dataclass + `pytest.mark.parametrize` style:

- *Packager.* The same tree gives the same sha256 across runs and across mtime, owner and permission changes.
  It also covers ignore-rule precedence (built-ins, `.gitignore`, `.kfignore`, `exclude`, `include`),
  secret-pattern excludes and the explicit-include warning, symlinks inside the root (dereferenced) and
  outside (rejected), links to excluded or secret targets (skipped), cycles, `..` paths, special files, the
  size limit with its error message, and highly compressible inputs that exceed the restore caps.
- *Unpack and bootstrap.* The rendered bootstrap is **executed** in a subprocess against temporary archives:
  the happy path, sha mismatch, a malicious archive (`../`, absolute path, symlink member, oversized), N
  concurrent processes racing on the same target, re-run with a matching marker (the tree is untouched,
  including files the job changed), a project file named like the marker, a target that holds a different
  snapshot, a target that holds another submission's tree with the *same* digest, several processes racing
  on the fallback, an interrupted fallback restore, and a non-writable target. Tests also check that stdout
  carries only the chosen directory, and that `render()` rejects paths or submission ids outside the
  allowed characters.
  Tests assert that the snippet contains no single quotes inside the program and no `$(`.
- *ConfigMapStore* against a mocked `CoreV1Api`: the object body (immutable, labels, annotation,
  `binaryData`), the `pod_spec()` output, the ownerReference patch, and the mapping of 403, 409 and 422 to
  errors.
- *Kubernetes backend.* The `train()` spec diff for PlainML, Torch and MPI runtimes: the command prefix,
  the runtime patch, a merge with a user `RuntimePatch`, reserved-name conflicts raised before any upload,
  the annotations, cleanup when TrainJob creation is rejected, all three read-back outcomes after an
  unknown outcome (ours, another submission's, not found), the submission time bound, two concurrent
  submissions with the same name in both orders (each keeps or removes only its own ConfigMap), the sweep's
  selection rules, a `KUBEFLOW_WORKSPACE_DIR` override rendered into the MPI bootstrap, a
  byte-identical spec without `Workspace`, `get_job().workspace` parsing, and a `delete_job()` that
  removes only the ConfigMap named in the job's `workspace-ref`, not a newer submission's ConfigMap with
  the same job name.
- *LocalProcess.* Two overlapping jobs with `Workspace(path=".")` each snapshot the caller's directory.

**E2E on kind**, alongside the existing `test/e2e` jobs:

- A `train_fn` that does `from helpers.math import f` and reads `configs/x.yaml`. It fails on `main` and
  passes with `Workspace`, on `torch-distributed` with 2 nodes.
- `get_job_workspace()` round-trip: the restored tree and sha256 equal the local `pack()`.
- Deleting the TrainJob garbage-collects the ConfigMap.
- An MPI runtime case, if the e2e environment already runs MPI runtimes. Otherwise this is a beta criterion.

**Cross-backend parity.** One fixture project runs on LocalProcess, Container and Kubernetes. The test asserts
the same sha256, the same file list and the same program output.

## Phases and Graduation Criteria

**Phase 1: alpha (SDK only).** Delivered as small, separately reviewable PRs:

1. This KEP.
2. `kubeflow.trainer.workspace`: types, packager, bootstrap, the store base and `ConfigMapStore`, with unit
   tests. A library only, not yet wired into `train()`.
3. The `Workspace` option, Kubernetes backend wiring, `get_job().workspace`, `get_job_workspace()`, e2e on
   kind and a docs page.
4. ContainerBackend and LocalProcessBackend support, plus an example notebook.

*Alpha → beta:* e2e green on kind for Torch (and MPI or DeepSpeed); parity tests green; docs published; feedback
from at least two users or adopters; no open path-safety issues; the OCI store design agreed.

**Phase 2: beta.**

- `OCIStore` (optional extra `kubeflow[workspace-oci]`, built on `oras-py`) and `S3Store` (pre-signed GET).
- **Reference entrypoints.** When `func` is defined in a module inside the workspace, generate
  `from train import train_fn; train_fn(**args)` instead of copying source with `inspect.getsource`. This
  removes the "imports must live inside the function" rule and resolves the TODO at
  [`utils.py:369`][sdk-todo].
- **Script entrypoints from the workspace** (the use case of #47 / #49), for example running
  `python train.py --epochs 3` from the snapshot.
- Optional per-content ConfigMaps (Open Question 5).

*Beta → stable:* two releases without breaking changes to the option, the annotations or the store interface,
and at least one non-ConfigMap store in use.

**Phase 3: stable, optionally server-side.** If the community wants the control plane to own workspace
setup (for example for GitOps or non-SDK clients), the pod side moves to a Trainer feature: a workspace
initializer on top of the initializer plugin proposed in [trainer#3701][tr-3701], or a `spec.workspace`
field, in a separate trainer KEP. The SDK keeps the same `Workspace` option and starts emitting the new API
instead of runtime patches. Recording the workspace sha256 in Model Registry lineage, and a `workspace`
parameter on the MCP server's training tool, build on the same `WorkspaceRef`.

## Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| The 1 MiB ConfigMap cap surprises users | The check runs before submission, the error lists the largest files, `.kfignore` is supported, and OCI/S3 stores follow in beta |
| Users can't create ConfigMaps in locked-down namespaces | A clear 403 message, and other stores via `Workspace(store=...)` |
| An image's `/workspace` isn't writable | MPI defaults under the MPI user's home; the `KUBEFLOW_WORKSPACE_DIR` override; if needed, the SDK can add an `emptyDir` at the extraction path through the same runtime patch, with no API change |
| Conflicts with other changes to command generation | The bootstrap is a prefix, the same seam as `pip install`, and doesn't touch the heredoc |
| Secrets end up in a snapshot | Default secret excludes, a warning on explicit include, an inspectable `pack()`, and the docs |
| Maintainers prefer a Trainer-side design | Phase 3 is explicitly that path. The SDK surface doesn't change when it lands |

## Drawbacks

- It adds a new SDK-created object type (ConfigMaps) to the user's namespace, with a small cleanup window
  if the SDK dies mid-submission.
- The default store's size limit means the feature has a ceiling until a second store ships.
- Two ways to get code into a job (`CustomTrainerContainer` images and workspaces) need clear docs on when to
  use which. Workspaces are for iterating on code; images are for dependencies and production.

## Alternatives

### Alternative A: a `CustomTrainer` field

```python
CustomTrainer(func=train_fn, workspace=Workspace(path="."))
```

This is more discoverable for the main use case and keeps everything about "what runs" in one object.
However, trainer types today describe *what* to run, not *how bytes reach the cluster*, and the store is a
backend concern. `CustomTrainerContainer` would need the same field. The options pattern already handles
cross-backend validation (`Name`) and Kubernetes-only behaviour (`RuntimePatch`). This is Open Question 3, and
switching later is cheap, because both forms would build the same `Workspace` object.

### Alternative B: a Trainer API field (`spec.workspace`)

A first-class field (for example `spec.workspace: {configMap | oci | s3 | git}`), with the controller injecting
the volume and an init container. This is clean for non-SDK clients and GitOps. The costs: a CRD change, a
controller release, a trainer KEP, and coupling SDK releases to controller upgrades. All of that adds latency
for a feature that the SDK can deliver today with `runtimePatches`. This KEP keeps the door open: Phase 3
can move the pod side server-side without changing the SDK API.

### Alternative C: Git as the source

As [suggested by eoinfennessy][c-eoin-git]: the user gives a repo, a ref and a file, and an initializer or
init container clones it. This works well for committed code and needs no size limit. But a data scientist
iterating in a notebook usually has *uncommitted* changes, and that inner loop is the one #48 targets. Cloning
also needs Git credentials in the pod for private repositories. A `GitSource` that resolves a ref to a commit
SHA fits as a later store or source and gets the same identity semantics.

### Alternative D: a server-side initializer ([trainer#3701][tr-3701])

The initializer plugin proposal moves dataset/model initializer wiring into a dedicated pipeline plugin. A
"workspace initializer" fits that model naturally, and it is the preferred Phase 3 route. It depends on
#3701 landing and still needs a place to fetch the bytes from, which is the store this KEP defines. Waiting
for it would block the user-facing feature on an unrelated refactor.

### Alternative E: a pre-signed-URL service

[shravan-achar's prototype][c-shravan-proto] uses a FastAPI service and a database to issue pre-signed upload and
download URLs. It gives central tracking and works for large workspaces. But it is a new component to deploy,
secure and operate, and it is a data-plane API that needs its own tenancy model, which
[astefanutti flagged][c-astefanutti-ray]. Its useful property, pods without credentials, is kept by `S3Store`
signing with the user's own credentials. A service-backed store can still implement the interface.

### Alternative F: sidecar pod with exec upload

[astefanutti's proposal][c-astefanutti-sidecar]: an init container blocks, and a TrainJob-owned pod streams
the archive into every training pod via exec. It needs no external storage, but:

- `pods/exec` is a powerful permission that multi-tenant platforms often deny. The design has the controller
  create a ServiceAccount, Role and RoleBinding per job, which is a Trainer change.
- A long-lived pod per job, plus one exec stream per training pod, scales linearly with nodes
  ([andreyvelich's concern][c-andrey-track]).
- Nothing durable remains to download after the job.

The ConfigMap store keeps the goals of this design (no external dependency, control-plane only, namespace
tenancy) without these costs.

### Alternative G: multiple ConfigMaps

Splitting a large archive across N ConfigMaps (joined through a projected volume) raises the ceiling to about
N MiB. It also multiplies etcd writes and watch traffic for content that doesn't belong in etcd. The right
way to scale is a store designed for blobs (OCI or S3), not more etcd objects.

### Alternative H: bake an image per change

`CustomTrainerContainer` with a per-change image works today. It needs a container engine, a registry and
minutes per iteration, and it puts code and dependencies in one artifact. That is the right answer for
production, and the wrong one for the notebook inner loop. In-cluster builders (Kaniko, Buildpacks) cut the
local tooling but not the latency or the registry dependency.

### Alternative I: sync tools (rsync, rclone, `kubectl cp`)

[Listed in #48][c-andrey-rsync] as research. They move files efficiently, but they need a reachable
endpoint in the pod (sshd, an rsync daemon or exec), they produce no artifact identity, and continuous sync
conflicts with reproducibility. rclone remains a candidate transport inside an object-store implementation.

## Implementation History

- 2024-11-28: Snapshotting the workspace before TrainJob creation was first discussed in
  [training-operator#2324][to-2324].
- 2024-12-10: [#48][issue-48] opened by andreyvelich.
- 2025-01-08: KEP requested ([comment][c-andrey-kep]).
- 2025-07 to 2025-08: Git, sidecar/exec and pre-signed-URL designs discussed in #48.
- 2025-10-31: `CustomTrainerContainer` merged ([#127][pr-127]), closing #47. The workspace half remains open.
- 2025-11-10: Issue frozen (`/lifecycle frozen`, kramaranya); 2025-11-19: `/help`.
- 2026-02-11: oras-py suggested; [oras-py#228][oras-228] merged the same day.
- 2026-12-23: First draft of this KEP.
- 2026-12-23: Core library (packager, bootstrap, `ConfigMapStore`, with unit tests) implemented on
  [MJdevs2710/sdk@feat/workspace-core](https://github.com/MJdevs2710/sdk/tree/feat/workspace-core). It is
  not yet wired into `train()` or any backend.

<!-- Code references are pinned to the commits this KEP was written against. -->
[sdk-cmd]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/kubernetes/utils.py#L341-L410
[sdk-todo]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/kubernetes/utils.py#L369
[sdk-mpi-home]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/kubernetes/utils.py#L382-L388
[sdk-prefix]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/kubernetes/utils.py#L392-L406
[sdk-format]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/kubernetes/utils.py#L403-L405
[sdk-exec]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/constants/constants.py#L133-L141
[sdk-default-cmd]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/constants/constants.py#L144-L148
[sdk-mpi]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/constants/constants.py#L154-L159
[sdk-templates]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/constants/constants.py#L144-L169
[sdk-train]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/kubernetes/backend.py#L295-L377
[sdk-name]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/kubernetes/backend.py#L330-L333
[sdk-name-opt]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/options/common.py#L24-L51
[sdk-runtimepatch]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/options/kubernetes.py#L279-L326
[sdk-container-heredoc]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/container/backend.py#L394-L400
[sdk-container-mount]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/container/backend.py#L419-L436
[sdk-localjob]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/localprocess/job.py#L70-L130
[sdk-local-tmp]: https://github.com/kubeflow/sdk/blob/170a93601b376cf6ba9d56492e069673de45b4f1/kubeflow/trainer/backends/localprocess/backend.py#L106-L108
[tr-patches]: https://github.com/kubeflow/trainer/blob/64f780eea3fea866effa4c1fecb3bf17e40a9008/pkg/apis/trainer/v1alpha1/trainjob_types.go#L119-L125
[tr-containerpatch]: https://github.com/kubeflow/trainer/blob/64f780eea3fea866effa4c1fecb3bf17e40a9008/pkg/apis/trainer/v1alpha1/trainjob_types.go#L531-L546
[tr-deepspeed]: https://github.com/kubeflow/trainer/blob/64f780eea3fea866effa4c1fecb3bf17e40a9008/manifests/base/runtimes/deepspeed_distributed.yaml
[tr-3701]: https://github.com/kubeflow/trainer/pull/3701
[issue-48]: https://github.com/kubeflow/sdk/issues/48
[issue-47]: https://github.com/kubeflow/sdk/issues/47
[pr-49]: https://github.com/kubeflow/sdk/pull/49
[pr-127]: https://github.com/kubeflow/sdk/pull/127
[eoin-49]: https://github.com/kubeflow/sdk/pull/49#issuecomment-3117146466
[to-2324]: https://github.com/kubeflow/training-operator/pull/2324#discussion_r1862719941
[kubecon]: https://youtu.be/Lgy4ir1AhYw?t=458
[mcp-roadmap]: https://github.com/kubeflow/mcp-server/blob/main/ROADMAP.md
[oras-228]: https://github.com/oras-project/oras-py/pull/228
[c-shravan-kep]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3113570798
[c-andrey-kep]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3113570819
[c-eoin-git]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3117102921
[c-andrey-git]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3118452149
[c-astefanutti-sidecar]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3164634312
[c-andrey-track]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3165036196
[c-shravan-two]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3168687977
[c-shravan-proto]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3168829844
[c-astefanutti-ray]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3178147824
[c-andrey-rsync]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3553054123
[c-andrey-oras]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3886042473
[c-tarilabs]: https://github.com/kubeflow/sdk/issues/48#issuecomment-3886083274
[c-jqy]: https://github.com/kubeflow/sdk/issues/48#issuecomment-4128360892
