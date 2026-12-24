API Reference
=============

TrainerClient
-------------

.. autoclass:: kubeflow.trainer.TrainerClient
   :members:
   :show-inheritance:

Trainers
--------

.. autoclass:: kubeflow.trainer.CustomTrainer
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.CustomTrainerContainer
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.BuiltinTrainer
   :members:
   :show-inheritance:

Workspace
---------

.. autoclass:: kubeflow.trainer.options.Workspace
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.workspace.WorkspaceRef
   :members:

.. autoclass:: kubeflow.trainer.workspace.WorkspaceSnapshot
   :members:

Initializers
------------

.. autoclass:: kubeflow.trainer.Initializer
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.HuggingFaceDatasetInitializer
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.S3DatasetInitializer
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.DataCacheInitializer
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.HuggingFaceModelInitializer
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.S3ModelInitializer
   :members:
   :show-inheritance:

Backend Configurations
----------------------

.. autoclass:: kubeflow.trainer.KubernetesBackendConfig
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.LocalProcessBackendConfig
   :members:
   :show-inheritance:

.. autoclass:: kubeflow.trainer.ContainerBackendConfig
   :members:
   :show-inheritance:

Utilities
---------

.. autofunction:: kubeflow.trainer.backends.kubernetes.utils.update_trainjob_status
