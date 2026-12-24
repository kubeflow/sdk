Training Models
===============

Learn how to train ML models with Kubeflow SDK.

Overview
--------

The Kubeflow SDK makes it easy to run training jobs on Kubernetes. You can:

- **Use any framework** - PyTorch, TensorFlow, JAX, or custom code
- **Scale horizontally** - Distribute training across multiple nodes
- **Use GPUs** - Request GPU resources for your training jobs
- **Track progress** - Monitor logs and job status in real-time

How It Works
------------

1. You write a Python training function (or use a container)
2. The SDK packages your code and submits it to Kubernetes
3. Kubeflow Trainer runs your code on the cluster
4. You monitor progress and retrieve results

.. note::

   **Control Plane Version Discovery**

   When initializing ``TrainerClient``, the SDK discovers the installed Kubeflow
   Trainer control plane version via the ``kubeflow-trainer-public`` ConfigMap in
   the control plane namespace. The target namespace is resolved using the following
   order of precedence:

   1. The ``KUBEFLOW_SYSTEM_NAMESPACE`` environment variable.
   2. Defaults to **``kubeflow-system``**.

   When deploying Kubeflow Trainer in a custom namespace, configure
   ``KUBEFLOW_SYSTEM_NAMESPACE`` to point to your control plane namespace so version
   discovery can locate the ConfigMap.

Three Ways to Train
-------------------

Choose the approach that fits your workflow:

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Approach
     - Best For
     - Example
   * - **Custom Function**
     - Quick experiments, Jupyter notebooks
     - ``CustomTrainer(func=train_fn)``
   * - **Custom Container**
     - Production, reproducible builds
     - ``CustomTrainerContainer(image="my-image")``
   * - **Built-in Trainer**
     - LLM fine-tuning, standard workflows
     - ``BuiltinTrainer(...)``

Guides
------

.. grid:: 2
   :gutter: 3

   .. grid-item-card:: Custom Training Functions
      :link: custom-training
      :link-type: doc

      Package your Python code and run it on Kubernetes.

   .. grid-item-card:: Distributed Training
      :link: distributed
      :link-type: doc

      Scale training across multiple GPUs and nodes.

   .. grid-item-card:: Training Runtimes
      :link: runtimes
      :link-type: doc

      Understand pre-configured environments for PyTorch, TensorFlow, etc.

   .. grid-item-card:: Data and Model Initializers
      :link: initializers
      :link-type: doc

      Download datasets and pre-trained models before training starts.

   .. grid-item-card:: Training Options
      :link: options
      :link-type: doc

      Configure advanced settings like labels, annotations, and runtime patches.

Common Patterns
---------------

**Get logs while training:**

.. code-block:: python

   for line in client.get_job_logs(job_name, follow=True):
       print(line)

**Wait for completion with timeout:**

.. code-block:: python

   client.wait_for_job_status(job_name, timeout=3600)  # 1 hour max

**List all your training jobs:**

.. code-block:: python

   jobs = client.list_jobs()
   for job in jobs:
       print(f"{job.name}: {job.status}")

**Suspend and resume a job (Kubernetes backend):**

.. code-block:: python

   client.suspend_job(job_name)
   client.wait_for_job_status(job_name, status={"Suspended"})

   client.resume_job(job_name)

Suspending a job stops its Pods but keeps the job, so training starts again from the
beginning on resume unless your code loads a checkpoint. To submit a job that only starts
when you resume it, pass ``options=[Suspend()]`` to ``client.train()``.

**Delete a job:**

.. code-block:: python

   client.delete_job(job_name)
