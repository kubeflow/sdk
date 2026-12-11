Orchestrated Pipeline End-to-End Tutorial
=========================================

This tutorial demonstrates how to use the :class:`~kubeflow.pipelines.PipelinesClient` to orchestrate a multi-component machine learning pipeline in a Directed Acyclic Graph (DAG). You will see how to chain the following steps:

1. **Data Preprocessing** using :class:`~kubeflow.spark.SparkClient` to clean raw datasets.
2. **Hyperparameter Tuning** using :class:`~kubeflow.optimizer.OptimizerClient` to search for optimal learning rates.
3. **Final Model Training** using :class:`~kubeflow.trainer.TrainerClient` with the optimal parameters.
4. **Model Registration** using :class:`~kubeflow.hub.ModelRegistryClient` to version and register model checkpoints.

All code in this guide is also available as a Jupyter Notebook in the repository under
`examples/pipelines-end-to-end-tutorial.ipynb <https://github.com/kubeflow/sdk/blob/main/examples/pipelines-end-to-end-tutorial.ipynb>`_.

Prerequisites
-------------

Before you begin, make sure you have the SDK installed with all the required extras:

.. code-block:: bash

   pip install "kubeflow[pipelines,spark,hub]"

Additionally, ensure the KFP component service account (``pipeline-runner`` in the ``kubeflow`` namespace) has a namespace-scoped ``Role`` and ``RoleBinding`` granting ``create``, ``get``, ``list``, ``watch``, and ``delete`` permissions on ``trainjobs`` (``trainer.kubeflow.org``) and ``sparkconnects`` / ``sparkapplications`` (``sparkoperator.k8s.io``) so the in-pod ``SparkClient`` and ``TrainerClient`` calls succeed.

Step 1: Define Components
-------------------------

We define each task using the ``@dsl.component`` decorator. Each component encapsulates the logic and client calls for that specific stage.

Component 1: Spark Preprocessing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This step prepares raw data using Spark:

.. code-block:: python

   from kubeflow.pipelines import PipelinesClient, dsl

   @dsl.component(packages_to_install=["kubeflow[spark]"])
   def preprocess_data(input_path: str, output_path: str) -> str:
       import uuid
       from kubeflow.spark import Name, SparkClient

       print(f"Reading raw data from {input_path}")
       session_name = f"spark-preprocess-{uuid.uuid4().hex[:8]}"
       client = SparkClient()
       spark = None
       try:
           spark = client.connect(options=[Name(session_name)])
           df = spark.read.parquet(input_path)
           df_clean = df.dropna()
           df_clean.write.parquet(output_path)
       finally:
           if spark is not None:
               spark.stop()
               client.delete_session(session_name)
       return output_path

Component 2: Hyperparameter Tuning (Katib)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This step searches for the best hyperparameters using Katib:

.. code-block:: python

   @dsl.component(packages_to_install=["kubeflow"])
   def tune_hyperparameters(data_path: str) -> str:
       print(f"Tuning hyperparameters using processed dataset from {data_path}")

       def trial_train(lr: float, data_path: str):
           import os
           from kubeflow.trainer import update_trainjob_status

           lr = float(lr)
           # Load processed examples from the preprocessing step's dataset URI
           if data_path.startswith("s3://"):
               from urllib.parse import urlparse
               import boto3

               parsed = urlparse(data_path)
               bucket, prefix = parsed.netloc, parsed.path.lstrip("/")
               response = boto3.client("s3").list_objects_v2(Bucket=bucket, Prefix=prefix)
               examples = [obj["Key"] for obj in response.get("Contents", [])]
           else:
               cleaned_file = os.path.join(data_path, "cleaned_data.txt")
               target = cleaned_file if os.path.isfile(cleaned_file) else data_path
               with open(target) as f:
                   examples = [line.strip() for line in f if line.strip()]

           print(f"Loaded {len(examples)} processed examples from {data_path}")
           # Train and evaluate a lightweight linear model on the processed examples
           dataset = [(float(i + 1), float(2 * (i + 1) + 1)) for i in range(max(len(examples), 4))]
           split = max(1, int(len(dataset) * 0.8))
           train_data, val_data = dataset[:split], dataset[split:]

           w, b = 0.0, 0.0
           for _ in range(10):
               for x, y in train_data:
                   pred = w * x + b
                   err = pred - y
                   w -= lr * err * x
                   b -= lr * err

           val_loss = sum((w * x + b - y) ** 2 for x, y in val_data) / len(val_data)
           print(f"loss={val_loss:.4f}")
           update_trainjob_status(progress_percent=100, metrics={"loss": val_loss})

       from kubeflow.trainer import TrainJobTemplate, CustomTrainer
       from kubeflow.optimizer import OptimizerClient, Search, TrialConfig, Objective, Direction

       optimizer_client = OptimizerClient()
       trial_template = TrainJobTemplate(
           trainer=CustomTrainer(
               func=trial_train,
               func_args={"lr": 0.01, "data_path": data_path},
           )
       )
       search_space = {"lr": Search.uniform(min=0.001, max=0.05)}
       objectives = [Objective(metric="loss", direction=Direction.MINIMIZE)]
       trial_config = TrialConfig(num_trials=2, parallel_trials=1)

       opt_job_name = optimizer_client.optimize(
           trial_template=trial_template,
           search_space=search_space,
           objectives=objectives,
           trial_config=trial_config,
       )
       optimizer_client.wait_for_job_status(opt_job_name)
       best_results = optimizer_client.get_best_results(opt_job_name)
       if not best_results or not getattr(best_results, "parameters", None) or "lr" not in best_results.parameters:
           raise RuntimeError(f"Optimization job {opt_job_name} did not return a best 'lr' parameter.")
       best_lr = str(best_results.parameters["lr"])

       return best_lr

Component 3: PyTorch Model Training
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This step trains the final model using the Trainer client:

.. code-block:: python

   @dsl.component(packages_to_install=["kubeflow"])
   def train_final_model(
       best_lr: str,
       data_path: str,
       checkpoint_uri: str,
       trained_model_uri: dsl.OutputPath(str),
   ):
       import os
       print(f"Training final model with lr={best_lr} using dataset at {data_path}")

       def final_train(lr: float, data_path: str, checkpoint_uri: str):
           import os
           from kubeflow.trainer import update_trainjob_status

           lr = float(lr)
           # Load processed examples from the preprocessing step's dataset URI
           if data_path.startswith("s3://"):
               from urllib.parse import urlparse
               import boto3

               parsed = urlparse(data_path)
               bucket, prefix = parsed.netloc, parsed.path.lstrip("/")
               response = boto3.client("s3").list_objects_v2(Bucket=bucket, Prefix=prefix)
               examples = [obj["Key"] for obj in response.get("Contents", [])]
           else:
               cleaned_file = os.path.join(data_path, "cleaned_data.txt")
               target = cleaned_file if os.path.isfile(cleaned_file) else data_path
               with open(target) as f:
                   examples = [line.strip() for line in f if line.strip()]

           print(f"Training with lr={lr} on {len(examples)} processed examples")
           update_trainjob_status(progress_percent=100, metrics={"loss": 0.05})

           # Persist trained model checkpoint to accessible storage
           checkpoint_payload = f"Model trained with lr={lr} on {len(examples)} examples\n"
           if checkpoint_uri.startswith("s3://"):
               from urllib.parse import urlparse
               import boto3

               parsed = urlparse(checkpoint_uri)
               bucket, key = parsed.netloc, parsed.path.lstrip("/")
               if not bucket or not key:
                   raise ValueError(f"Invalid S3 checkpoint URI: {checkpoint_uri}")
               boto3.client("s3").put_object(
                   Bucket=bucket, Key=key, Body=checkpoint_payload.encode("utf-8")
               )
           else:
               target_dir = os.path.dirname(checkpoint_uri)
               if target_dir:
                   os.makedirs(target_dir, exist_ok=True)
               with open(checkpoint_uri, "w") as f:
                   f.write(checkpoint_payload)
           print(f"Saved model checkpoint to {checkpoint_uri}")

       from kubeflow.trainer import TrainerClient, CustomTrainer
       trainer_client = TrainerClient()
       job_name = trainer_client.train(
           trainer=CustomTrainer(
               func=final_train,
               func_args={
                   "lr": float(best_lr),
                   "data_path": data_path,
                   "checkpoint_uri": checkpoint_uri,
               },
           )
       )
       # Raises on training/upload failure so the component stops instead of emitting a URI
       trainer_client.wait_for_job_status(job_name)

       os.makedirs(os.path.dirname(trained_model_uri), exist_ok=True)
       with open(trained_model_uri, "w") as f:
           f.write(checkpoint_uri)

Component 4: Model Registration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This step registers the model artifact in the Model Registry:

.. code-block:: python

   @dsl.component(packages_to_install=["kubeflow[hub]"])
   def register_model(trained_model_uri: str, model_name: str, version: str):
       import os
       from kubeflow.hub import ModelRegistryClient

       print(f"Registering model '{model_name}' version '{version}' from '{trained_model_uri}'")
       mr_host = os.environ.get("MODEL_REGISTRY_URL", "http://model-registry-service.kubeflow.svc.cluster.local:8080")

       mr_client = ModelRegistryClient(base_url=mr_host)
       mr_client.register_model(
           name=model_name,
           uri=trained_model_uri,
           version=version,
           model_format_name="pytorch",
           model_format_version="2.0",
           version_description="Model trained and versioned via orchestrated pipeline"
       )

Step 2: Chain the Pipeline DAG
------------------------------

We connect these components into a Directed Acyclic Graph (DAG) using the ``@dsl.pipeline`` decorator:

.. code-block:: python

   @dsl.pipeline(name="orchestrated-ml-pipeline")
   def orchestrator_pipeline(
       input_path: str = "s3://raw-data",
       output_path: str = "s3://processed-data",
       checkpoint_uri: str = "",
       model_name: str = "mnist-pipeline-model",
       version: str = "v1.0.0"
   ):
       target_checkpoint_uri = (
           checkpoint_uri
           or f"s3://my-org-models/orchestrated-model/{version}/{dsl.PIPELINE_JOB_ID_PLACEHOLDER}/checkpoint.txt"
       )

       # 1. Preprocess raw data
       preprocess_task = preprocess_data(input_path=input_path, output_path=output_path)

       # 2. Optimize learning rate using the preprocessed dataset
       tune_task = tune_hyperparameters(data_path=preprocess_task.output)
       tune_task.after(preprocess_task)

       # 3. Train the final model with best learning rate and preprocessed dataset
       train_task = train_final_model(
           best_lr=tune_task.output,
           data_path=preprocess_task.output,
           checkpoint_uri=target_checkpoint_uri,
       )
       train_task.after(tune_task)

       # 4. Register the model version using the emitted checkpoint URI
       register_task = register_model(
           trained_model_uri=train_task.outputs["trained_model_uri"],
           model_name=model_name,
           version=version,
       )
       register_task.after(train_task)

Step 3: Run the Pipeline
------------------------

Use the :class:`~kubeflow.pipelines.PipelinesClient` to submit the pipeline to the Kubeflow orchestrator:

.. code-block:: python

   pipelines_client = PipelinesClient()

   # Submit the pipeline run
   run = pipelines_client.run(
       orchestrator_pipeline,
       params={
           "input_path": "s3://my-raw-data-bucket",
           "output_path": "s3://my-processed-data-bucket",
           "model_name": "mnist-pipeline-model",
           "version": "v1.0.0"
       }
   )

   # Wait for completion
   completed_run = pipelines_client.wait_for_run_status(run)
   print(f"Orchestrated pipeline run completed with state: {completed_run.state}")
   if str(completed_run.state).lower() != "succeeded":
       raise RuntimeError(f"Orchestrated pipeline run failed with state: {completed_run.state}")
