# [0.6.0](https://github.com/kubeflow/sdk/releases/tag/0.6.0) (2026-12-23)

This is Kubeflow SDK 0.6.0 release.

```
pip install kubeflow==0.6.0
```

Highlights:

- `SparkClient()` supports dynamic allocation, extra JARs and Maven packages with the `Dependencies` option,
  and physical CPU requests and limits for Spark Connect.
- `PodSpecPatch` for TrainJobs supports `scheduler_name`, `resource_claims`, and
  `termination_grace_period_seconds`.
- The SDK uses the Kubeflow Trainer 2.4 and Spark Operator 2.6 APIs, Spark 4.2.1, and supports KFP 2.18.

## ⚠️ Breaking Changes

- `SparkClient().submit_job()` no longer sets the `spark-operator-spark` ServiceAccount on the driver. Use Spark
  Operator v2.6.0 or later, and set `controller.defaultServiceAccount` in its Helm chart to a ServiceAccount
  that can create executor pods ([#776](https://github.com/kubeflow/sdk/pull/776)).
- The `PodTemplateOverride` option is removed from `kubeflow.spark`
  ([#743](https://github.com/kubeflow/sdk/pull/743)).
- `LocalProcessBackend` passes `func_args` to the training function as keyword arguments, the same as the other
  Trainer backends. Functions that take a single dictionary must be updated
  ([#769](https://github.com/kubeflow/sdk/pull/769)).
- `SparkClient().connect(base_url=..., token=...)` sends the token as a bearer credential. PySpark then connects
  with TLS unless the host is `localhost` ([#928](https://github.com/kubeflow/sdk/pull/928)).

## 🚀 Features

- feat(spark): check control plane version ConfigMap (#221) ([#846](https://github.com/kubeflow/sdk/pull/846) by @Neha-Nimsatkar)
- feat: enforce shell script linting and formatting in CI ([#623](https://github.com/kubeflow/sdk/pull/623) by @Sridhar1030)
- feat(spark): add e2e test for s3a filesystem uri job submission (#595) ([#905](https://github.com/kubeflow/sdk/pull/905) by @Neha-Nimsatkar)
- feat(spark): support physical CPU requests and limits for Spark Connect ([#896](https://github.com/kubeflow/sdk/pull/896) by @DUKartik)
- feat(spark): add DynamicAllocation support for Spark resources ([#929](https://github.com/kubeflow/sdk/pull/929) by @tariq-hasan)
- feat(trainer): add scheduler_name and resource_claims to PodSpecPatch ([#997](https://github.com/kubeflow/sdk/pull/997) by @Rajratna-D)
- feat(spark): add Dependencies option for SparkClient ([#926](https://github.com/kubeflow/sdk/pull/926) by @tariq-hasan)
- feat(trainer): add termination_grace_period_seconds to PodSpecPatch option ([#995](https://github.com/kubeflow/sdk/pull/995) by @efazal)
- feat(spark)!: delegate SparkApplication driver service account to the Spark Operator ([#776](https://github.com/kubeflow/sdk/pull/776) by @adibmbrk)
- feat(spark): add failing Spark job example for batch job lifecycle ([#699](https://github.com/kubeflow/sdk/pull/699) by @mehulkumaryadav)
- feat(docs): Spark SDK docs for batch job submission and lifecycle APIs ([#730](https://github.com/kubeflow/sdk/pull/730) by @Goku2099)

## 🐛 Bug Fixes

- fix(trainer): default to torch-distributed runtime in LocalProcessBackend ([#937](https://github.com/kubeflow/sdk/pull/937) by @harshgupta257)
- fix(spark): send the connect() token with the Spark Connect URL ([#928](https://github.com/kubeflow/sdk/pull/928) by @singhharsh1708)
- fix(trainer): unpack train_func_parameters as kwargs in localprocess backend ([#769](https://github.com/kubeflow/sdk/pull/769) by @SahilKumar75)
- fix(hub): hide S3UploadParams credentials from repr and validation errors ([#1071](https://github.com/kubeflow/sdk/pull/1071) by @brightyorcerf)
- fix(docs): update the MLX fine-tuning notebook link ([#1048](https://github.com/kubeflow/sdk/pull/1048) by @fjvbn2003)
- fix(trainer): don't report Complete when a container status is Unknown ([#788](https://github.com/kubeflow/sdk/pull/788) by @brightyorcerf)
- fix(spark): resolve decimal memory units to MiB for Spark ([#897](https://github.com/kubeflow/sdk/pull/897) by @namanjain24-sudo)
- fix(trainer): clean up network on container setup failure ([#822](https://github.com/kubeflow/sdk/pull/822) by @dlanov)
- fix(spark): use .svc short form for Spark Connect URL ([#512](https://github.com/kubeflow/sdk/pull/512) by @adiprathapa)
- fix(trainer): add input validation for podspecpatch and containerpatch fields ([#759](https://github.com/kubeflow/sdk/pull/759) by @Neha-Nimsatkar)
- fix(spark): reject bool type as CPU in _validate_cpu_value ([#752](https://github.com/kubeflow/sdk/pull/752) by @Neha-Nimsatkar)
- fix(trainer): validate TorchTune loss and dataset source enums ([#742](https://github.com/kubeflow/sdk/pull/742) by @Yigtwxx)
- fix(spark): clean up session and port-forward on failure ([#779](https://github.com/kubeflow/sdk/pull/779) by @shreya-024)
- fix(spark): drop the stray argument passed to _backend_config in the advanced-options example ([#786](https://github.com/kubeflow/sdk/pull/786) by @Anai-Guo)
- fix(spark): remove redundant Spark Connect JAR download for Spark 4.x ([#756](https://github.com/kubeflow/sdk/pull/756) by @Akshat-Raj)
- fix(spark): remove pod template override option ([#743](https://github.com/kubeflow/sdk/pull/743) by @Ebraam-Ashraf)
- fix(spark): require host in Spark Connect URL validation ([#661](https://github.com/kubeflow/sdk/pull/661) by @EmreSto)
- fix(trainer): assert behavior in Kubernetes get_runtime_packages test ([#567](https://github.com/kubeflow/sdk/pull/567) by @anxkhn)
- fix(spark): fix Sphinx autodoc warnings in Spark API ([#738](https://github.com/kubeflow/sdk/pull/738) by @Akshat-Raj)

## ⚙️ Miscellaneous Tasks

- chore(deps): bump the python-minor group across 1 directory with 11 updates ([#1157](https://github.com/kubeflow/sdk/pull/1157) by @dependabot[bot])
- chore(trainer): stub GitHub runtime discovery in container backend tests ([#1020](https://github.com/kubeflow/sdk/pull/1020) by @rishitamimmithi)
- chore: migrate Pydantic class-based Config to ConfigDict ([#496](https://github.com/kubeflow/sdk/pull/496) by @haroon0x)
- chore(ci): bump the actions group across 1 directory with 3 updates ([#942](https://github.com/kubeflow/sdk/pull/942) by @dependabot[bot])
- chore(deps): support kfp 2.18.x in pipelines extra ([#1128](https://github.com/kubeflow/sdk/pull/1128) by @pratik-naik003)
- chore(docs): update contributing guidelines around PR reviews ([#1017](https://github.com/kubeflow/sdk/pull/1017) by @Fiona-Waters)
- chore(spark): use standalone failing job in batch_failed_job notebook ([#947](https://github.com/kubeflow/sdk/pull/947) by @tariq-hasan)
- chore(deps): Bump Kubeflow Trainer API to 2.4.0 ([#1012](https://github.com/kubeflow/sdk/pull/1012) by @tariq-hasan)
- chore(spark): align defaults with Spark 4.2.1 ([#910](https://github.com/kubeflow/sdk/pull/910) by @Shardul369-coder)
- chore(ci): add CodeRabbit configuration ([#958](https://github.com/kubeflow/sdk/pull/958) by @andreyvelich)
- chore(spark): align Spark E2E harness with upstream Helm chart defaults ([#930](https://github.com/kubeflow/sdk/pull/930) by @tariq-hasan)
- chore(ci): migrate E2E tests to cncf-ubuntu-16-64-x86 runner ([#839](https://github.com/kubeflow/sdk/pull/839) by @tariq-hasan)
- chore(spark): drop unused spark_version parameter from build_spark_connect_cr ([#785](https://github.com/kubeflow/sdk/pull/785) by @Akshat-Raj)
- chore(spark): convert Spark examples to Jupyter notebooks ([#796](https://github.com/kubeflow/sdk/pull/796) by @Neha-Nimsatkar)
- chore(test): consolidate shared test utilities ([#701](https://github.com/kubeflow/sdk/pull/701) by @ChandelAnushka)
- chore(docs): update e2e README with new batch job examples ([#760](https://github.com/kubeflow/sdk/pull/760) by @Goku2099)
- chore: standardize copyright boilerplate and enforce with CI ([#765](https://github.com/kubeflow/sdk/pull/765) by @Prachi01Yadav)
- chore(spark): replace pyspark-connect with pyspark-client (#781) ([#795](https://github.com/kubeflow/sdk/pull/795) by @Neha-Nimsatkar)
- chore: Add shekharrajak to reviewers list ([#807](https://github.com/kubeflow/sdk/pull/807) by @Shekharrajak)
- chore: unify Python function validation between TrainerClient and SparkClient ([#654](https://github.com/kubeflow/sdk/pull/654) by @mehulkumaryadav)
- chore: Nominate Fiona-Waters and tariq-hasan as Kubeflow SDK reviewers ([#775](https://github.com/kubeflow/sdk/pull/775) by @andreyvelich)
- chore(spark): update Spark examples README for batch jobs ([#739](https://github.com/kubeflow/sdk/pull/739) by @junnhwan)

## New Contributors

- @rishitamimmithi made their first contribution in [#1020](https://github.com/kubeflow/sdk/pull/1020)
- @harshgupta257 made their first contribution in [#937](https://github.com/kubeflow/sdk/pull/937)
- @singhharsh1708 made their first contribution in [#928](https://github.com/kubeflow/sdk/pull/928)
- @haroon0x made their first contribution in [#496](https://github.com/kubeflow/sdk/pull/496)
- @pratik-naik003 made their first contribution in [#1128](https://github.com/kubeflow/sdk/pull/1128)
- @fjvbn2003 made their first contribution in [#1048](https://github.com/kubeflow/sdk/pull/1048)
- @brightyorcerf made their first contribution in [#788](https://github.com/kubeflow/sdk/pull/788)
- @namanjain24-sudo made their first contribution in [#897](https://github.com/kubeflow/sdk/pull/897)
- @DUKartik made their first contribution in [#896](https://github.com/kubeflow/sdk/pull/896)
- @Rajratna-D made their first contribution in [#997](https://github.com/kubeflow/sdk/pull/997)
- @Shardul369-coder made their first contribution in [#910](https://github.com/kubeflow/sdk/pull/910)
- @dlanov made their first contribution in [#822](https://github.com/kubeflow/sdk/pull/822)
- @adiprathapa made their first contribution in [#512](https://github.com/kubeflow/sdk/pull/512)
- @Yigtwxx made their first contribution in [#742](https://github.com/kubeflow/sdk/pull/742)
- @adibmbrk made their first contribution in [#776](https://github.com/kubeflow/sdk/pull/776)
- @shreya-024 made their first contribution in [#779](https://github.com/kubeflow/sdk/pull/779)
- @ChandelAnushka made their first contribution in [#701](https://github.com/kubeflow/sdk/pull/701)
- @Anai-Guo made their first contribution in [#786](https://github.com/kubeflow/sdk/pull/786)
- @Prachi01Yadav made their first contribution in [#765](https://github.com/kubeflow/sdk/pull/765)
- @Neha-Nimsatkar made their first contribution in [#795](https://github.com/kubeflow/sdk/pull/795)
- @mehulkumaryadav made their first contribution in [#654](https://github.com/kubeflow/sdk/pull/654)
- @Ebraam-Ashraf made their first contribution in [#743](https://github.com/kubeflow/sdk/pull/743)
- @EmreSto made their first contribution in [#661](https://github.com/kubeflow/sdk/pull/661)
- @junnhwan made their first contribution in [#739](https://github.com/kubeflow/sdk/pull/739)
- @Akshat-Raj made their first contribution in [#738](https://github.com/kubeflow/sdk/pull/738)
