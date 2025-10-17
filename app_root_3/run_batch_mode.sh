#!/bin/bash
# Run FastAPI in Batch mode (submits jobs to AWS Batch instead of running locally)

# Activate the correct virtual environment
# source ../.venv_new/bin/activate

export USE_BATCH_MODE=1
export S3_MIRROR_ENABLED=1
export S3_BUCKET=civicscan-dev-data
export S3_PREFIX=jobs
export AWS_REGION=us-west-2
export BATCH_JOB_QUEUE=civicscan-gpu-queue-clean
export BATCH_JOB_DEFINITION=civicscan-gpu-split:27
export BATCH_CPU_JOB_QUEUE=civicscan-cpu-queue
export BATCH_CPU_JOB_DEFINITION=civicscan-cpu-split:4
export BATCH_STEP_FUNCTION_ARN=arn:aws:states:us-west-2:618584891789:stateMachine:civicscan-split-pipeline
# export GPU_PHASE_RANGE=phase0-phase3a
# export CPU_PHASE_RANGE=phase3b-phase10
export GPU_PHASE_RANGE=phase0-phase8
export CPU_PHASE_RANGE=phase9-phase10

# CUDA memory allocation configuration - reduces fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export DISABLE_DEBUG_OUTPUTS=false  # Set to true to disable intermediate debug outputs

echo "🚀 Starting FastAPI in BATCH MODE"
echo "   GPU Queue: $BATCH_JOB_QUEUE (definition: $BATCH_JOB_DEFINITION)"
echo "   CPU Queue: $BATCH_CPU_JOB_QUEUE (definition: $BATCH_CPU_JOB_DEFINITION)"
echo "   Step Function: $BATCH_STEP_FUNCTION_ARN"
echo ""
echo "📡 API will be available at http://localhost:8080"
echo "   Docs: http://localhost:8080/docs"
echo ""

# cd "$(dirname "$0")"
uvicorn app:app --reload --port 8080 --app-dir .
