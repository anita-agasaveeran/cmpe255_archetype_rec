"""The ArchetypeRec training pipeline on Amazon SageMaker.

    prepare  ->  train (GPU)  ->  evaluate  ->  [gate]  ->  register

The gate is the point of the thing. ``evaluate`` writes test nDCG@20 for every model to
a property file, and the pipeline only registers the model when LightGCN beats item-kNN.
A run that trains successfully but learns nothing therefore does not reach the registry.

The gate deliberately compares LightGCN against item-kNN and not against every model:
EASE scores higher than LightGCN (0.354 vs 0.330) and always will, because it is a
closed-form item-item model. LightGCN is served for what EASE cannot do -- give every
player a vector, which is what archetypes, remixes and new-visitor recommendations need.
Gating on "beats everything" would fail every run for a reason that is not a defect.

Create or update the pipeline:

    python -m cloud.pipeline --role arn:aws:iam::<account>:role/<SageMakerRole> \\
        --bucket <bucket> --config configs/dev.yaml

Add --start to run it immediately, and --cpu to train on ml.m5.xlarge instead of a GPU.
"""
from __future__ import annotations

import argparse

import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.pytorch.processing import PyTorchProcessor
from sagemaker.pytorch import PyTorch
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThan
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

PIPELINE_NAME = "archetyperec"
FRAMEWORK_VERSION = "2.3"
PY_VERSION = "py311"


def build(role: str, bucket: str, region: str | None = None, cpu_only: bool = False) -> Pipeline:
    session = PipelineSession(default_bucket=bucket)
    region = region or session.boto_region_name
    prefix = f"s3://{bucket}/{PIPELINE_NAME}"

    # Parameters, so a run can be made cheap without editing the definition. The defaults
    # are the dev config on one GPU: a full-data run costs about fifty cents.
    config = ParameterString("ConfigFile", default_value="configs/dev.yaml")
    train_instance = ParameterString(
        "TrainInstanceType", default_value="ml.m5.xlarge" if cpu_only else "ml.g4dn.xlarge")
    cpu_instance = ParameterString("ProcessingInstanceType", default_value="ml.m5.xlarge")
    cpu_count = ParameterInteger("ProcessingInstanceCount", default_value=1)
    min_margin = ParameterString("MinMargin", default_value="0.0")

    image = sagemaker.image_uris.retrieve(
        "pytorch", region, version=FRAMEWORK_VERSION, py_version=PY_VERSION,
        instance_type="ml.m5.xlarge", image_scope="training")

    # A framework processor, not ScriptProcessor: only this one takes source_dir, and the
    # steps import the archetyperec package from the repo root they are unpacked into.
    processor = PyTorchProcessor(
        image_uri=image, framework_version=FRAMEWORK_VERSION, py_version=PY_VERSION,
        role=role, sagemaker_session=session, instance_type=cpu_instance,
        instance_count=cpu_count, base_job_name=f"{PIPELINE_NAME}-proc")

    # 1. Download and clean. Cached in S3, so later runs can skip it by pointing
    #    --processed at an existing prefix.
    prepare = ProcessingStep(
        name="Prepare",
        step_args=processor.run(
            code="cloud/steps/prepare.py",
            source_dir=".",
            arguments=["--config", config],
            outputs=[ProcessingOutput(output_name="processed", source="/opt/ml/processing/processed",
                                      destination=f"{prefix}/processed")],
        ),
    )

    # 2. Train. This is the only step that wants a GPU.
    estimator = PyTorch(
        entry_point="cloud/steps/train.py",
        source_dir=".",
        role=role,
        framework_version=FRAMEWORK_VERSION,
        py_version=PY_VERSION,
        instance_type=train_instance,
        instance_count=1,
        sagemaker_session=session,
        base_job_name=f"{PIPELINE_NAME}-train",
        # TensorBoard logs land beside the artifacts rather than inside the model tarball.
        tensorboard_output_config=sagemaker.debugger.TensorBoardOutputConfig(
            s3_output_path=f"{prefix}/tensorboard"),
        hyperparameters={"config": config},
    )
    train = TrainingStep(
        name="Train",
        step_args=estimator.fit({
            "processed": TrainingInput(
                s3_data=prepare.properties.ProcessingOutputConfig.Outputs["processed"].S3Output.S3Uri)
        }),
    )

    # 3. Evaluate every model on the same split and write the report the gate reads.
    report = PropertyFile(name="Evaluation", output_name="evaluation", path="evaluation.json")
    evaluate = ProcessingStep(
        name="Evaluate",
        step_args=processor.run(
            code="cloud/steps/evaluate.py",
            source_dir=".",
            arguments=["--config", config],
            inputs=[
                ProcessingInput(
                    source=prepare.properties.ProcessingOutputConfig.Outputs["processed"].S3Output.S3Uri,
                    destination="/opt/ml/processing/processed"),
                ProcessingInput(source=train.properties.ModelArtifacts.S3ModelArtifacts,
                                destination="/opt/ml/processing/model"),
            ],
            outputs=[
                ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation",
                                 destination=f"{prefix}/evaluation"),
                ProcessingOutput(output_name="results", source="/opt/ml/processing/results",
                                 destination=f"{prefix}/results"),
            ],
        ),
        property_files=[report],
    )

    # 4. Register, but only past the gate.
    register = ModelStep(
        name="Register",
        step_args=sagemaker.model.Model(
            image_uri=image, model_data=train.properties.ModelArtifacts.S3ModelArtifacts,
            role=role, sagemaker_session=session,
        ).register(
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=PIPELINE_NAME,
            approval_status="PendingManualApproval",
        ),
    )

    gate = ConditionStep(
        name="LightGcnBeatsItemKnn",
        conditions=[
            ConditionGreaterThan(
                left=JsonGet(step_name=evaluate.name, property_file=report, json_path="margin"),
                right=min_margin,
            )
        ],
        if_steps=[register],
        else_steps=[],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[config, train_instance, cpu_instance, cpu_count, min_margin],
        steps=[prepare, train, evaluate, gate],
        sagemaker_session=session,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--role", required=True, help="execution role ARN")
    ap.add_argument("--bucket", required=True, help="S3 bucket for data, artifacts and logs")
    ap.add_argument("--region", default=None)
    ap.add_argument("--config", default="configs/dev.yaml")
    ap.add_argument("--cpu", action="store_true", help="train on ml.m5.xlarge instead of a GPU")
    ap.add_argument("--processing-instance", default=None,
                    help="override ProcessingInstanceType for this run, e.g. ml.t3.xlarge")
    ap.add_argument("--train-instance", default=None,
                    help="override TrainInstanceType for this run")
    ap.add_argument("--start", action="store_true", help="start a run after upserting")
    args = ap.parse_args()

    pipeline = build(args.role, args.bucket, args.region, cpu_only=args.cpu)
    pipeline.upsert(role_arn=args.role)
    print(f"[pipeline] upserted {PIPELINE_NAME}")

    if args.start:
        # Instance types are pipeline parameters, so a run can be aimed at whatever the
        # account actually has quota for without redefining the pipeline.
        params = {"ConfigFile": args.config}
        if args.processing_instance:
            params["ProcessingInstanceType"] = args.processing_instance
        if args.train_instance:
            params["TrainInstanceType"] = args.train_instance
        execution = pipeline.start(parameters=params)
        print(f"[pipeline] started {execution.arn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
