Interactive Sessions
=====================

Connect to Spark interactively from a notebook or script using Spark Connect.

Overview
--------

An interactive session gives you a standard PySpark ``SparkSession`` backed by a
Spark Connect server running on Kubernetes. The SDK provisions the server and
executors for you, but does not delete them automatically — call
``client.delete_session(name)`` when you are done, otherwise the ``SparkConnect``
resource keeps running after your script exits.

.. note::

   The Kubeflow Spark client uses ``pyspark-client``, a lightweight pure-Python
   client designed exclusively for remote Spark Connect sessions (connecting via
   ``sc://`` URIs). Local or master execution modes (which require a local JVM
   runtime and full PySpark package) are not supported.

Quick Example
-------------

.. code-block:: python

   from kubeflow.spark import SparkClient

   # Connect to a Spark cluster
   client = SparkClient()

   spark = client.connect(
       num_executors=5,
       resources_per_executor={
           "cpu": "2",
           "memory": "2Gi",
       },
   )

   # Create a distributed DataFrame
   df = spark.range(10)

   # Run a distributed computation
   df.show()

Key Concepts
------------

**Spark Driver**: The central coordinator that schedules tasks and manages the
execution of a Spark application.

**Executor**: Worker processes that execute Spark tasks and store data partitions.

**Spark Session**: The entry point for interacting with Spark using the DataFrame
and SQL APIs.

**Spark Operator**: A Kubernetes controller that manages the lifecycle of Spark
applications.

The Unified ``connect()`` API
------------------------------

``connect()`` automatically determines the mode based on the parameters you pass:

- **Create mode** - when ``base_url`` is not provided, creates a new Spark Connect
  session with the specified configuration
- **Connect mode** - when ``base_url`` is provided, connects to an existing Spark
  Connect server

.. code-block:: python

   # Create a new session
   spark = client.connect(
       num_executors=5,
       resources_per_executor={"cpu": "5", "memory": "10Gi"},
       spark_conf={"spark.sql.adaptive.enabled": "true"},
   )

   # Connect to an existing server
   spark = client.connect(base_url="sc://spark-connect.example.com:15002")

   # Connect to a server that requires a token
   spark = client.connect(
       base_url="sc://spark-connect.example.com:443",
       token="team-token",
   )

   # Minimal usage - default configuration
   spark = client.connect()

.. important::
   In **create mode**, if you're running outside the cluster — a laptop, a CI
   runner, anywhere without ``KUBERNETES_SERVICE_HOST`` set — the SDK
   automatically opens a ``kubectl port-forward`` to the new session's driver
   pod so ``connect()`` can reach it, and keeps that process alive for the
   life of the session. This means:

   - ``kubectl`` must be installed and already configured to reach your
     cluster (same context/credentials ``kubectl get pods`` would use).
   - The first call to ``connect()`` in create mode can take a few seconds
     longer than you might expect — it's waiting for the session to become
     ready, then for the port-forward and the gRPC server behind it to come up.
   - Running from inside the cluster (for example, a Kubeflow Notebook) skips
     this entirely and connects directly via the in-cluster Service.

   **Connect mode** (``base_url=...``) never does this — you're responsible for
   making sure the URL you pass is already reachable.

Common Patterns
----------------

**Configure executor resources:**

.. code-block:: python

   spark = client.connect(
       num_executors=3,
       resources_per_executor={
           "cpu": "4",
           "memory": "4Gi",
       },
   )

**Set Spark configuration properties:**

.. code-block:: python

   spark = client.connect(
       num_executors=3,
       resources_per_executor={"cpu": "4", "memory": "4Gi"},
       spark_conf={
           "spark.sql.adaptive.enabled": "true",
           "spark.sql.shuffle.partitions": "200",
           "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
       },
   )

``spark_conf`` maps directly to Spark configuration properties and is applied when
the session is created.

**Per-role driver/executor overrides:** ``connect()`` also accepts ``driver``
and ``executor`` objects for settings that apply specifically to the driver or
to executors (rather than to the session as a whole). These are for advanced
cases — most sessions only need ``num_executors``, ``resources_per_executor``,
and ``spark_conf`` above. See :doc:`api` for the current field list.

**Create a DataFrame from a range:**

.. code-block:: python

   df = spark.range(100)
   df.show()

**Perform transformations:**

.. code-block:: python

   df = spark.range(10)
   result = df.withColumn("value_squared", df.id * df.id)
   result.show()

**Run SQL queries:**

.. code-block:: python

   df = spark.range(10)
   df.createOrReplaceTempView("numbers")

   result = spark.sql("SELECT id, id * id AS square FROM numbers")
   result.show()

**Aggregate data:**

.. code-block:: python

   df = spark.range(100)

   result = df.groupBy().count()
   result.show()

Connecting to an Existing Spark Connect Server
------------------------------------------------

.. code-block:: python

   from kubeflow.spark import SparkClient

   client = SparkClient()

   spark = client.connect(base_url="sc://localhost:15002")

   spark.range(10).show()

This pattern is useful when Spark Connect is already running and managed
independently of your application.

For Kubernetes-native customization of sessions — labels, annotations, node
selection, tolerations, and custom session names — see :doc:`options`.

.. _adding-jars-to-a-running-session:

Adding JARs to a Running Session
---------------------------------

``Dependencies`` (see :doc:`options`) adds JARs when the Spark Connect server starts.
To add a JAR to a session that is already running — for example from a notebook,
without restarting the session — use ``addArtifacts()`` on the returned
``SparkSession``. This is the standard PySpark Spark Connect API, so it works in
both create mode and connect mode (``base_url=...``):

.. code-block:: python

   spark = client.connect(base_url="sc://localhost:15002")

   # The path is on the client (e.g. the notebook pod), not on the server.
   spark.addArtifacts("/home/jovyan/jars/my-udfs.jar")

   spark.udf.registerJavaFunction("my_udf", "com.example.MyUdf", "string")
   spark.sql("SELECT my_udf('hello')").show()

A JDBC driver can be added the same way:

.. code-block:: python

   spark.addArtifacts("/home/jovyan/jars/postgresql-42.7.4.jar")

   df = (
       spark.read.format("jdbc")
       .option("url", "jdbc:postgresql://db:5432/mydb")
       .option("driver", "org.postgresql.Driver")
       .option("dbtable", "public.orders")
       .load()
   )

Things to know:

- **Per session.** Artifacts are scoped to the Spark Connect session that added them.
  Other sessions on the same server, including other users of a shared server,
  do not see them.
- **JARs only, no Maven coordinates.** ``spark.jars.packages`` cannot be changed on a
  running server. Download the JAR and pass its path, or use ``Dependencies`` with
  ``packages`` when creating the session.
- **Python files.** Use ``spark.addArtifacts("helpers.py", pyfile=True)`` for Python
  modules and ``archive=True`` for archives.

Session Management
-------------------

Use the Spark SDK to inspect and manage Spark Connect sessions in the configured
Kubernetes namespace (defaults to ``default``).

**Session states:** ``session.state`` is a ``SparkConnectState``:

- ``Provisioning`` — the session was created and the operator has not reported a
  status yet.
- ``Ready`` — the server pod is ready and ``connect()`` can attach to it.
- ``NotReady`` — the server pod exists but is not ready, for example while it is
  starting or restarting.
- ``Failed`` — ``connect()`` raises ``RuntimeError`` when it sees this state.

If the operator reports a state this SDK version does not know, ``state`` is the
plain string ``"Unknown"``. Compare against the enum rather than calling ``.value``:

.. code-block:: python

   from kubeflow.spark import SparkConnectState

   if session.state == SparkConnectState.READY:
       ...

**List active sessions:**

.. code-block:: python

   sessions = client.list_sessions()

   for session in sessions:
       print(session.name)
       print(getattr(session.state, "value", session.state))

**Get session information:**

.. code-block:: python

   session = client.get_session("spark-connect-example")

   print(f"Name: {session.name}")
   print(f"State: {getattr(session.state, 'value', session.state)}")
   print(f"Namespace: {session.namespace}")

**View session logs:**

.. code-block:: python

   for line in client.get_session_logs("spark-connect-example"):
       print(line)

**Delete a session:**

.. code-block:: python

   client.delete_session("spark-connect-example")

When Things Go Wrong
----------------------

- **Connection timeout** - Verify that the Spark Connect server is running and
  reachable.
- **Session creation failure** - Check Spark Connect logs and available cluster
  resources.
- **Port-forward errors** - When connecting from outside the cluster, ensure the
  Spark Connect server is running and reachable. You can also connect directly to
  an existing Spark Connect endpoint using ``base_url``.
- **Spark application startup issues** - Inspect the Spark Connect server logs and
  verify the Spark Operator is running correctly.
